# Solver-guided training

[Overview](../README.md) · [Architecture](../docs/method.md) · [Test data](../results/README.md) · [По-русски](../docs/ru.md)

This directory reproduces **the last two stages** of the selected model on CPU. The 3D U-Net is frozen. A 3,420-parameter controller adjusts the complex matrix maps. A second head adjusts the coefficients of the surface basis. The target is how many PCOCG iterations ADDA needs to reach the final tolerance on two physical polarizations.

## Reproduce the fitted parameters

Run from the repository root in the environment from the [installation instructions](../README.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m training.fit --out run/replay
```

The command rebuilds geometric descriptors, checks disjoint masks, performs grouped cross-validation, fits the response in each round and runs 250 AdamW steps per round. It writes `round_1.npz`, `round_2.npz` and `replay.json` to a new directory. Omit `--out` for an in-memory check. The shipped model is never overwritten. The printed solve counts refer to the archived measurements. The replay itself does not spend hours rerunning them.

On the reference machine the maximum absolute difference from the released controller and surface coefficients was zero. The test allows $10^{-7}$ for changes in linear algebra libraries. To diagnose a mismatch, compare the number of selected features and the coupling below before comparing individual weights.

| Round | Masks | ADDA processes | Features selected | Mixed-term multiplier | Updated parameters |
|---|---:|---:|---:|---:|---|
| 1 | 192 | 4,992 | 16 | 0.565055 | Controller and surface coefficients |
| 2 | 192 | 4,992 | 24 | 0.358707 | Surface coefficients only |

These are 358 distinct training masks across the two rounds. Twenty-six occur in both rounds. Each round is disjoint from the development and evaluation panels. The second round contributes 166 additional masks.

## Repeat a training measurement with the real solver

```bash
make
make fixed
python3 -m training.probe --round 1 --index 98 --out run/probe
```

This command performs **26 fresh ADDA solves**, 52 polarizations in total, on one pentagonal prism. An index is zero-based within its round and ranges from 0 to 191. The command reconstructs the archived perturbations, reuses only the U-Net maps for that one particle and executes the original randomized order. It retains the solver logs, input hashes and measured versus archived counts for every perturbation. New output directories prevent accidental replacement of earlier measurements. Large, high-index cases can take much longer.

| File | Contents |
|---|---|
| [cases.json](cases.json) | Shape, parameters, grid, index and DPL in original measurement order. |
| [responses.npz](responses.npz) | `counts_1` and `counts_2`, each of shape `[192,26,2]` for Y and X. Matching `residuals_*` and the 24-entry `origin_*` at each particle. |
| [start.npz](start.npz) | Controller weights and surface coefficient matrix at the beginning of round 1. The U-Net and fixed response bases live in [weights](../weights/). |
| [design.py](design.py) | Perturbations, robust regression, grouped cross-validation and differentiable trust-region solver. |
| [records.py](records.py) | Validate all response arrays and case definitions with NumPy. |
| [fit.py](fit.py) | Two selected optimization schedules and final parameter comparison. |
| [probe.py](probe.py) | Native ADDA checks of one complete training design. |
| [selection.csv](selection.csv) | Development iteration totals for the analytical kernel, initial U-Net, both chosen stages and the next-ranked candidate. |

All NPZ archives contain numerical arrays and load with `allow_pickle=False`. The archive stores the baseline at position 0, the unperturbed model at position 1 and six groups of four signed perturbations at positions 2–25. The two seeds are 828864 and 913695. Each particle has separate deterministic draws derived from its zero-based index.

## Why four combinations per direction?

Write $K$ for the sum of Y and X iteration counts and $K_0$ for the paired analytical NPW result. The measured cost is

$$
u=\operatorname{clip}\bigl(\log(K/K_0),-0.95,0.75\bigr),\qquad
\ell=u+0.35\max(0,u).
$$

A positive cost signals a slowdown. All 9,984 processes in the two archived rounds passed the true residual threshold of $10^{-5}$. The loader rejects incomplete or failed records.

Let $m$ and $s$ denote two 12-dimensional control vectors for matrices and surface terms. At one particle, probe $(m+\sigma a,s+\tau b)$ for all four pairs of signs $\sigma,\tau\in\{-1,1\}$. The vectors $a,b$ are two perturbation directions. Let $\Delta_{\sigma\tau}$ be the difference of the probed and central costs. Averaging the four values with weights $1,\sigma,\tau,\sigma\tau$ separates total curvature, two directional gradients and their interaction. This measures how the two heads work together.

The fit estimates a descriptor-dependent gradient and a common symmetric curvature matrix by robust ridge regression. All directions of a given geometry stay together in the five-fold split. We test 9, 16 or 24 features and three ridge strengths. The sign accuracy plus a quarter of the correlation selects the gradient model. The observed mixed-term correlation controls the coupling. Eigenvalues are clipped to $[0,0.13]$ to give a positive semidefinite local model.

AdamW updates the heads through this fitted quadratic. A bounded-step penalty discourages extrapolation. For surface coefficients the trust-region multiplier is solved by bisection and differentiated through its active constraint. The final choice always uses completed ADDA trajectories from separate development geometries.

## How the release was selected

The early search evaluated 121 candidates on 20 development particles. A subset of 57 was evaluated on 12 additional masks. A failed solve excluded a candidate. For each of the 32 development particles let $r_i=K_{0,i}/K_i$. The score was

$$
\exp\left[\frac1{32}\sum_i\left(\log r_i+0.35\min(0,\log r_i)\right)\right].
$$

| Candidate | Total iterations | Score |
|---|---:|---:|
| Analytical NPW | 33,500 | 1.0000 |
| Initial gated U-Net | 27,298 | 1.1448 |
| Round 1 | 24,184 | 1.2926 |
| Runner-up | 24,085 | 1.2928 |
| **Round 2, selected** | **24,096** | **1.2961** |

The runner-up spent 11 fewer iterations in total. The selected model achieved the better per-particle score and reduced the count on all 32 masks. These are development results. [Held-out timings](../results/README.md) use separate geometries and include losses. `make check` recalculates the scores for the recorded candidates.

## Where the starting point came from

The selected lineage keeps the earlier 970,382-parameter gated U-Net. An initial matrix response fit used 2,160 native runs on 120 masks. The interface fit used 2,016 native runs on 144 masks including shared controls. A conditional controller was trained from the first 256 trajectory tasks on 221 masks, with 1,792 GPU solver calls. The surface contribution entered at a factor of 0.8. The two rounds above then used complete native ADDA runs.

This compact release omits the original backbone pretraining corpus, the early optimization campaigns, unrelated checkpoints and intermediate fields. Starting from the included numerical state reproduces the selected final updates. The archive does not support rebuilding the backbone from random initialization.
