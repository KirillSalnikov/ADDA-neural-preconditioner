"""Fit a trust-region surrogate with gradients, curvature and mixed terms.

Each four-corner experiment varies both heads. Cross-validation leaves
entire particle masks out, including every direction and material setting.
"""

from dataclasses import dataclass

import numpy as np
import torch

DIM = 12
SIGNS = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
OPTIONS = tuple(dict(cols=k, ridge=r) for k in (9, 16, 24) for r in (0.005, 0.016, 0.06))


def perturbations(seed, index, origin, pairs):
    a = np.asarray(origin, dtype=np.float64)
    if (
        a.shape != (2 * DIM,)
        or not np.isfinite(a).all()
        or abs(a).max() > 2.400001
        or not 1 <= pairs <= DIM
    ):
        raise ValueError("invalid joint origin or sample count")
    rng = np.random.default_rng([seed, index, 792])
    directions = []
    for j in range(2):
        Q, R = np.linalg.qr(rng.standard_normal((DIM, pairs)), mode="reduced")
        # Alternate amplitudes to identify the two marginal quadratic terms.
        sigma = np.array([(0.21, 0.35, 0.41, 0.29)[(i + index + 2 * j) % 4] for i in range(pairs)])
        p = Q.T * (np.sign(np.diag(R)) * np.sqrt(DIM) * sigma)[:, None]
        room = 2.9 - np.abs(a[DIM * j : DIM * (j + 1)])
        directions.append(np.clip(p, -room, room))
    corners = SIGNS[None, :, :, None] * np.stack(directions, axis=1)[:, None]
    return np.vstack([a, a + corners.reshape(-1, 2 * DIM)])


def robust_fit(X, y, alpha, clip, steps=6):
    """Huber IRLS. Regularize the mean error."""
    if (
        len(y) == 0
        or alpha <= 0
        or clip <= 0
        or not (np.isfinite(X).all() and np.isfinite(y).all())
    ):
        raise ValueError("missing or nonfinite fit data")
    reg = np.eye(X.shape[1]) * (len(y) * alpha)
    w = np.ones_like(y)
    for _ in range(steps):
        A = X.T * w
        beta = np.linalg.solve(A @ X + reg, A @ y)
        w = np.minimum(1.0, clip / np.maximum(np.abs(y - X @ beta), 1.0e-10))
    return beta


def quadratic(v):
    i, j = np.triu_indices(DIM)
    return v[:, i] * v[:, j] * np.where(i == j, 0.5, 1.0)


def split(rows, count=5):
    """The same particle, including all its n/DPL settings, is held together."""
    masks = sorted({r.mask for r in rows})
    if len(masks) < count:
        raise ValueError("too few independent lattices")
    order = np.random.default_rng(95299).permutation(len(masks))
    part = {m: int(k % count) for k, m in zip(order, masks)}
    for k in range(count):
        yield [r for r in rows if part[r.mask] != k], [r for r in rows if part[r.mask] == k]


@dataclass
class Batch:
    mask: tuple
    x: np.ndarray
    anchor: np.ndarray
    directions: np.ndarray
    odd: np.ndarray
    even: np.ndarray
    mixed: np.ndarray


def rectangle(points, values):
    """Separate the two odd terms, the even sum and the cross term."""
    a = np.asarray(points, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if (
        a.ndim != 2
        or a.shape[1] != 2 * DIM
        or len(a) < 5
        or len(a) % 4 != 1
        or y.shape != (len(a),)
        or not np.isfinite(a).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid cost grid")
    dev = (a[1:] - a[0]).reshape(-1, 4, 2, DIM)
    v = (dev * SIGNS[None, :, :, None]).mean(axis=1)
    if (
        not np.allclose(v[:, None] * SIGNS[None, :, :, None], dev, rtol=0.0, atol=2.0e-12)
        or np.min(np.linalg.norm(v, axis=-1)) < 1.0e-6
    ):
        raise ValueError("incomplete or degenerate rectangle")
    z = y[1:].reshape(-1, 4) - y[0]
    return v, z @ SIGNS * 0.25, z.mean(1), z @ SIGNS.prod(1) * 0.25


def curvature(data, ridge=0.025):
    u, v = np.concatenate([q.directions for q in data]).transpose(1, 0, 2)
    mixed = np.einsum("ni,nj->nij", u, v).reshape(len(u), -1)
    diag = np.hstack([quadratic(u), quadratic(v)])
    ab = robust_fit(mixed, np.concatenate([q.mixed for q in data]), ridge, 0.018, steps=4)
    coeff = robust_fit(diag, np.concatenate([q.even for q in data]), ridge, 0.025, steps=4)
    H = np.zeros((2 * DIM, 2 * DIM))
    i, j = np.triu_indices(DIM)
    for k, b in enumerate(np.split(coeff, 2)):
        s = H[k * DIM : (k + 1) * DIM, k * DIM : (k + 1) * DIM]
        s[i, j] = s[j, i] = b
    H[:DIM, DIM:] = ab.reshape(DIM, DIM)
    H[DIM:, :DIM] = H[:DIM, DIM:].T
    return H


def gradients(data, cols, ridge):
    if not data or cols < 1 or cols > len(data[0].x):
        raise ValueError("unsupported context")
    x = np.concatenate([np.repeat(r.x[None, :cols], len(r.directions), 0) for r in data])
    v = np.concatenate([r.directions for r in data])
    y = np.concatenate([r.odd for r in data])
    bank = []
    for j in range(2):
        X = np.einsum("ni,nj->nij", v[:, j], x).reshape(len(x), -1)
        bank.append(robust_fit(X, y[:, j], ridge, 0.016, steps=4).reshape(DIM, cols))
    return np.vstack(bank)


def score(y, p):
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    if not (y.shape == p.shape and len(p) > 0 and np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("no valid directional data")
    mask = abs(y) > 1.0e-10
    q = np.clip(y, -0.16, 0.16)
    return dict(
        n=len(y),
        non_tied=int(mask.sum()),
        accuracy=float((np.sign(y[mask]) == np.sign(p[mask])).mean()) if mask.any() else 0.5,
        correlation=float(np.corrcoef(q, p)[0, 1]) if q.std() * p.std() > 1.0e-14 else 0.0,
        alignment=float(np.mean(np.sign(p) * q)),
    )


def cross_validate(rows, options, folds=5):
    """The directions of a given geometry are never split between folds."""
    truth = []
    mixed = []
    pred = [[] for _ in options]
    predicted = []
    for train, test in split(rows, folds):
        v = np.concatenate([q.directions for q in test])
        truth.extend(q.odd for q in test)
        mixed.extend(q.mixed for q in test)
        H = curvature(train)
        predicted.append(np.einsum("ni,ij,nj->n", v[:, 0], H[:DIM, DIM:], v[:, 1]))
        for output, settings in zip(pred, options):
            beta = gradients(train, **settings)
            for q in test:
                g = (beta @ q.x[: beta.shape[1]]).reshape(2, DIM)
                output.append(np.einsum("pij,ij->pi", q.directions, g))
    y = np.concatenate(truth)
    records = []
    for output, settings in zip(pred, options):
        p = np.concatenate(output)
        records.append(
            dict(
                settings=settings,
                combined=score(y, p),
                matrix=score(y[:, 0], p[:, 0]),
                surface=score(y[:, 1], p[:, 1]),
            )
        )
    best = sorted(
        records,
        key=lambda r: r["combined"]["accuracy"] + 0.25 * r["combined"]["correlation"],
        reverse=True,
    )
    return best, score(np.concatenate(mixed), np.concatenate(predicted))


def psd(raw, mixed=1.0, cap=0.13):
    if (
        raw.shape != (2 * DIM, 2 * DIM)
        or not np.allclose(raw, raw.T, rtol=0.0, atol=1.0e-13)
        or not np.isfinite(raw).all()
        or not 0.0 <= mixed <= 1.0
        or cap <= 0.0
    ):
        raise ValueError("invalid Hessian or coupling weight")
    H = raw.copy()
    H[DIM:, :DIM] *= mixed
    H[:DIM, DIM:] *= mixed
    s, Q = np.linalg.eigh(H)
    return (Q * np.clip(s, 0.0, cap)) @ Q.T


def boundary_point(gradient, vectors, eigen, radius):
    """Batched version of npw.features.point, with implicit derivatives.

    The KKT multiplier is solved by bisection. A differentiable Newton step
    recovers d(lambda)/d(gradient) without differentiating a control flow
    decision. Exact inference still uses the original policy.
    """
    if (
        gradient.ndim != 2
        or gradient.shape[1] != DIM
        or vectors.shape != (*gradient.shape, DIM)
        or eigen.shape != gradient.shape
        or (eigen <= 0).any()
        or not 0.0 < radius <= 3.0
    ):
        raise ValueError("invalid interface calibration")
    z = -torch.einsum("nji,nj->ni", vectors, gradient)
    with torch.no_grad():
        outside = torch.linalg.vector_norm(z / eigen, dim=1, keepdim=True) > radius
        lo = z.new_zeros((len(z), 1))
        hi = torch.linalg.vector_norm(z, dim=1, keepdim=True) / radius
        for _ in range(32):
            mid = (lo + hi) * 0.5
            above = (z / (eigen + mid)).square().sum(1, keepdim=True) > radius**2
            lo = torch.where(above, mid, lo)
            hi = torch.where(above, hi, mid)
        root = torch.where(outside, hi, 0.0)
    # Only use implicit differentiation where the constraint is active.
    denom = eigen + root
    t = (z / denom).square()
    shift = (t.sum(1, keepdim=True) - radius**2) / (2 * (t / denom).sum(1, keepdim=True)).clamp_min(
        1.0e-16
    )
    multiplier = root + torch.where(outside, shift, 0.0)
    return torch.einsum("nij,nj->ni", vectors, z / (eigen + multiplier)).clamp(-2.3, 2.3)
