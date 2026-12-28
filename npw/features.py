"""Signed axis symmetries, invariant descriptors and normal/tangent basis functions."""

import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.ndimage import convolve1d

EPS = 0.12
SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
MASKS = {"global": 1, "material": 9, "context": 16}
AXIS_NAMES = ("x", "y", "z")


def signed_permutations():
    """The 48 signed permutation matrices R (the rotations and mirrors that map the cubic lattice onto itself):
    (R x)_a = s_a x_pi(a), R[a, pi(a)] = s_a. The identity comes first. Returns [(R as a 3x3 int array, name)],
    the name the image of (x, y, z), e.g. '(-y,+x,+z)' for R x = (-x_y, x_x, x_z)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            mat = np.zeros((3, 3), dtype=np.int64)
            for a in range(3):
                mat[a, perm[a]] = signs[a]
            name = (
                "("
                + ",".join(("+" if signs[a] > 0 else "-") + AXIS_NAMES[perm[a]] for a in range(3))
                + ")"
            )
            out.append((mat, name))
    return out


def kernel_subgroup(syms, fft_grid):
    """The symmetries whose axis permutation the FFT grid allows (equal sizes along the permuted axes): only for
    them is the kernel's change, a function on the periodic FFT grid, mapped onto the same grid. A subgroup."""
    out = []
    for s in syms:
        perm_axes = [int(np.argmax(np.abs(s["R"][a]))) for a in range(3)]
        if all(fft_grid[a] == fft_grid[perm_axes[a]] for a in range(3)):
            out.append(s)
    return out


@lru_cache(maxsize=256)
def _component_map(perm, sign, channels):
    # For B=R^T A R, B[i,j] gets sign[a]*sign[b]*A[a,b] where perm[a]=i.
    inverse = tuple(perm.index(i) for i in range(3))
    pick, scale = [], []
    for block, entries in enumerate((tuple((i, j) for i in range(3) for j in range(3)), SYM)):
        for i, j in entries:
            a, b = inverse[i], inverse[j]
            source = entries.index((a, b) if not block else tuple(sorted((a, b))))
            begin = 2 * (9 * block + source)
            pick.extend((begin, begin + 1))
            scale.extend([float(sign[a] * sign[b])] * 2)
    if channels == 31:
        pick.append(30)
        scale.append(1.0)
    return inverse, pick, scale


def descriptors(p):
    """Only material, selected analytical policy and lattice descriptors."""
    w, eta, b = p.rule
    a = float(np.clip(p.m.real - 3.0, -1.6, 1.1))
    u = float(np.clip((15.0 / p.dpl - 0.70) * 3.2, -0.8, 1.2))
    t = float(np.clip(math.log(p.ka / 3.2), -1.3, 1.3))
    h = 0.65 if w == "hann" else -0.65
    fill = (p.n / math.prod(p.box) - 0.68) * 2.0
    spread = math.log(max(p.box) / min(p.box)) - 0.32
    return np.asarray(
        [
            1.0,
            a,
            u,
            a * u,
            a * a - 0.64,
            u * u - 0.44,
            h,
            math.log(max(eta, 0.01) / 0.10) * 0.6,
            b + 0.3,
            t,
            fill,
            spread,
            a * t,
            u * t,
            h * a,
            h * u,
        ],
        dtype=np.float64,
    )


def get_hyper(model, x):
    k = MASKS[model["features"]]
    g = np.asarray(model["coef"]) @ x[:k]
    h = model["blocks"][int(x[1] >= 0.0)]
    Q = np.asarray(h["vectors"])
    val = np.asarray(h["value"])
    return g, Q, val


def point(model, x):
    """Minimise the fitted quadratic over a Euclidean trust region."""
    g, Q, val = get_hyper(model, x)
    if not (
        np.isfinite(g).all() and np.isfinite(Q).all() and np.isfinite(val).all() and (val > 0).all()
    ):
        raise ValueError("invalid fit")
    v = -(Q.T @ g)
    r = model["radius"]
    if not 0.0 < r <= 3.0:
        raise ValueError("unapproved trust radius")
    out = v / val
    if np.linalg.norm(out) > r:
        lo, hi = 0.0, np.linalg.norm(v) / r
        for _ in range(28):
            mid = (lo + hi) * 0.5
            if np.linalg.norm(v / (val + mid)) > r:
                lo = mid
            else:
                hi = mid
        out = v / (val + hi)
    return np.clip(Q @ out, -2.3, 2.3)


def features(p):
    """Signed-axis invariant and independent of dipole ordering."""
    basic = descriptors(p)
    xyz = np.asarray(p.positions, dtype=np.int64)
    rel = xyz - xyz.min(0)
    dims = np.max(rel, axis=0) + 1
    occ = np.zeros(tuple(dims), np.uint8)
    occ[tuple(rel.T)] = 1
    neighbours = np.zeros_like(occ)
    for k in range(3):
        q = occ.swapaxes(0, k)
        s = neighbours.swapaxes(0, k)
        s[1:] += q[:-1]
        s[:-1] += q[1:]
    holes = 6 - neighbours[occ != 0]
    surface = float((holes >= 1).mean())
    area = np.clip((float(holes.sum()) / len(xyz) ** (2.0 / 3) - 6.0) * 0.6, -0.4, 2.0)
    edges = float((holes >= 2).mean())
    padding = np.asarray(p.fft_grid, dtype=np.float64) / (2.0 * np.asarray(p.box))
    if (padding < 1.0).any() or (padding > 6.0).any():
        raise ValueError(f"unusual FFT shape {p.fft_grid}")
    tail = (
        area,
        4.0 * edges - 0.65,
        3.0 * surface - 0.96,
        (math.prod(padding) - 1) * 2.0,
        (padding.max() - 1) * 4.0,
        area * basic[1],
        basic[10] * basic[1],
        area * basic[2],
    )
    return np.clip(np.concatenate([basic, tail]), -2.0, 2.0)


def coefficients(positions):
    xyz = np.asarray(positions, dtype=np.int64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError("occupied lattice required")
    x = xyz - xyz.min(axis=0) + 2
    shape = tuple(x.max(axis=0) + 3)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[tuple(x.T)] = 1
    if mask.sum() != len(x):
        raise ValueError("repeated site")
    rho = mask.astype(np.float64)
    for axis in range(3):
        rho = convolve1d(rho, [0.25, 0.5, 0.25], axis=axis, mode="constant", cval=0.0)
    h = np.empty((len(x), 3), dtype=np.float64)
    surface = np.zeros(len(x), dtype=bool)
    for j in range(3):
        step = np.eye(3, dtype=np.int64)[j]
        left = tuple((x - step).T)
        right = tuple((x + step).T)
        h[:, j] = 0.5 * (rho[right] - rho[left])
        surface |= (mask[left] == 0) | (mask[right] == 0)
    h2 = np.einsum("ni,ni->n", h, h)
    denom = h2 + EPS**2
    strength = h2 / denom
    normal = np.stack([h[:, j] * h[:, k] / denom for j, k in SYM], axis=-1)
    eye = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    whole = strength[:, None] * eye
    # The third basis is zero on the six-neighbour boundary and in a flat
    # interior. It remains nonzero within one cell of the boundary.
    return np.stack(
        (
            normal * surface[:, None],
            (whole - normal) * surface[:, None],
            whole * (~surface)[:, None],
        ),
        axis=1,
    )
