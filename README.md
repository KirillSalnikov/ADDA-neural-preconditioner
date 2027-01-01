![ADDA · NPW + U-Net. A neural preconditioner for the discrete dipole approximation. The hexagonal prism shows all 3,520 dipoles at grid size 16.](docs/assets/cover.png)

# ADDA · NPW + U-Net

[**Руководство на русском**](docs/ru.md)　·　[Quick start](#quick-start)　·　[Method](docs/method.md)　·　[Measurements](results/README.md)　·　[Training](training/README.md)　·　[Tests](#verification)

The bundled ADDA solver computes how homogeneous dielectric particles scatter a plane wave. Its analytical preconditioner, **NPW** (*non-periodic windowed medium*), uses a uniform auxiliary medium to approximate an inverse of the scattering matrix. A **3D U-Net** adds local corrections that depend on the material and the particle boundary. The network runs during setup. ADDA reuses the corrections for all Krylov iterations and both incident polarizations.

**21.0% less total time** across 17 held-out particles, with 13 wins and four slowdowns. Both physical polarizations reached a recomputed relative residual of $10^{-5}$ or below. Each time includes preparing and writing the local corrections with the model already loaded.

| Native CPU benchmark | Total iterations | Sum of median times |
|---|---:|---:|
| Analytical NPW | 14,073 | 140.64 s |
| NPW + initial U-Net | 11,958 | 126.89 s |
| **NPW + selected U-Net and controllers** | **10,499** | **111.05 s** |

The ratio of total times is **1.266×**. Giving each particle equal weight yields a **1.163× geometric mean**. The four slower cases have refractive indices 1.5 or 2.0. All 11 cases with $n\ge3$ improved on this panel. See the [per-case measurements, timing boundaries and robustness checks](results/README.md).

**What changed since the initial U-Net?** The same encoder and decoder generate spatial maps. A small controller adjusts the amplitude and phase of the matrix corrections. A second head distinguishes normal and tangential directions at the surface. We trained these adjustments on completed ADDA solves and [selected the model on 32 separate particles](training/README.md#how-the-release-was-selected). The analytical kernel, physical system and solver settings stay identical in paired runs.

## Quick start

Tested on Ubuntu 24.04, x86-64, Python 3.12 and PyTorch 2.10. The CPU build needs no GPU. Start in a directory where the new checkout can be created.

```bash
sudo apt install git build-essential gfortran libfftw3-dev python3-venv
git clone --branch npw-unet --single-branch https://github.com/KirillSalnikov/ADDA-neural-preconditioner.git ADDA-npw-unet
cd ADDA-npw-unet
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
make
make test
make example
```

`make example` compares a hexagonal prism at $g=24$, $n=3$ and 15 dipoles per wavelength (DPL). The output shows Y and X iteration counts, the larger of the two true residuals, elapsed time for each arm, the speed ratio and the one-time load cost. The output folder is printed first. On the reference host the fixed-plan check took **570 → 379 iterations**. Timings and exact Krylov counts can vary with CPU and FFT planning.

To inspect the stored measurements without compiling the solver, install NumPy in Python 3.11+ and run `make check` from the checkout.

## Run your own particle

```bash
python3 -m npw compare --shape prism --params 6 1 --grid 24 --n 3 --dpl 15
python3 -m npw solve --shape ellipsoid --params 0.85 0.76 --grid 22 --n 4 --dpl 25 --fields
python3 -m npw batch --cases results/main.json --mode auto
```

| Command | Use it to |
|---|---|
| `compare` | Run both arms with identical solver options and report a speedup only when both succeed. |
| `solve` | Run one arm. `--mode analytical` forces NPW, `--mode neural` forces the network and `--mode auto` uses a pre-solve CPU cost estimate. |
| `batch` | Read a [JSON array of particles](results/main.json). The model loads at most once. Each particle starts a new ADDA process. |
| `benchmark` | Warm up, alternate the order of the two arms and checkpoint each complete pair. Use `--repeats 2` or a larger even number. |
| `export` | Write `correction.npwb` and print a standalone command for the bundled ADDA binary. Run it from a fresh directory. |

The default output is a unique directory in `run/`. Pass `--out PATH` to choose a new directory. Existing runs are protected. Look in `summary.json` and the per-arm `out/log` files. The flag `--fields` also writes `IntField-Y` and `IntField-X`. The [example input](results/example.json) is a starting point for a batch. For all flags use `python3 -m npw compare --help`.

<details>
<summary><strong>Resume an interrupted benchmark</strong></summary>

Run the same command with `--resume` and the original `--out` path. For example, after interrupting the `run/local` benchmark in [Verification](#verification), run

```bash
python3 -m npw benchmark --cases results/main.json --repeats 2 --out run/local --resume
```

The driver checks the original settings, binaries, model files, CPU/GPU model and package versions. It verifies the recorded hashes of the complete pairs, warms up again and continues in the original order. An interrupted pair moves to `resume_001/interrupted/` and both arms run again. A recorded failure cannot be discarded by resuming. Use a new folder for changed settings or a completed benchmark. This works for runs created with checkpoint support.

The `starts` field in `summary.json` records each session and how many pairs it reused. Use an uninterrupted run under stable load when comparing small timing differences.

</details>

<details>
<summary><strong>Call from Python and inspect the internal field</strong></summary>

```python
from pathlib import Path
from npw import Case
from npw.experiment import Options, Session
from tools.check_operator import fields

particle = Case("sphere", (), grid=16, n=3, dpl=30)
folder = Path("run/sphere_fields")
with Session(Options(fields=True)) as model:
    result = model.run(particle, folder, mode="compare")

if not result["ok"]:
    raise RuntimeError(f"Check the logs in {folder}")
for method in ("npw", "neural"):
    for pol in ("Y", "X"):
        xyz, field, qext = fields(folder / method, pol)
        print(method, pol, xyz.shape, field.shape, qext)
```

The two arrays have shape `(2176, 3)` for this sphere. One row holds one dipole's coordinates or the three complex field components. `qext` is the dimensionless extinction efficiency. Reuse the same session with new output directories to amortize the model load.

</details>

<details>
<summary><strong>Shape parameters and physical units</strong></summary>

| `--shape` | Arguments after `--params` |
|---|---|
| `sphere` | Omit `--params`. |
| `box` | $L_y/L_x,\ L_z/L_x$. Omit for a cube. |
| `ellipsoid` | Two axis ratios $L_y/L_x,\ L_z/L_x$. |
| `prism` | Integer number of sides and height divided by width along $x$. |
| `cylinder` | Height divided by diameter. |
| `capsule` | Cylindrical section length divided by diameter. |
| `plate` | Thickness divided by diameter, in (0, 1]. |
| `bisphere` | Centre distance divided by sphere diameter. |

Pass separate space-delimited numbers. `--grid` is the number of cells across the x bounding box. `--n` is the real relative refractive index. `--dpl` counts dipoles per wavelength in the host medium. At fixed shape, keeping $g/\mathrm{DPL}$ constant preserves the nominal width in wavelengths during refinement. [More on physical scaling and convergence](docs/method.md).

</details>

<details>
<summary><strong>Acceleration options and limits</strong></summary>

* `make fast` creates local CPU graphs and a small LibTorch bridge. Add `--fast` to reduce Python startup overhead. In the tested PyTorch 2.10 build the optional trace step emits a TorchScript deprecation warning under pytest. Both precision modes are compared with the regular implementation at build time. The default PyTorch path needs only `make`.
* `--bf16` runs the CPU convolutions in mixed precision. The matrices and native solver remain complex128. Performance depends on CPU support.
* `--device cuda` moves the network convolutions to a CUDA-enabled PyTorch build. They use IEEE FP32 with cuDNN TF32 disabled during the call. ADDA in this release still runs on the CPU. Use `compare` or `--mode neural`, without `--fast` or `--bf16`.
* `--high-index` changes the shared damping only for $n=4$ at DPL 15 or 30. Both arms receive the same adjustment.
* `--limit` sets the per-polarization iteration ceiling, default 15,000. `--timeout` limits each ADDA process, default 86,400 s. A process failure is never counted as a speedup.
* The automatic choice was fitted on 72 CPU calibration particles. Its range check is $1.5\le n\le4$, $15\le\mathrm{DPL}\le30$ and $16\le g\le128$. Predictions beyond the fit's shapes or grid sizes carry an `extrapolated` flag. Range checks do not certify a gain at large sizes. Outside this window the automatic mode chooses analytical NPW.

The supported path uses a single real material, point interactions, LDR polarizability, a zero initial field and axial plane waves. It is a research solver. Validate the observable and discretization for your particle.

</details>

## What if I start a new process every time?

On the same 17 cases, starting fresh for each particle, direct ADDA with NPW took **148.89 s**. Automatic selection with `--bf16` took **132.62 s**. Adding `--fast` brought this to **121.25 s**, including Python startup, with 11 wins. Both automatic modes chose the network on 14 cases. Very short solves can still be faster with direct ADDA.

```bash
make fast
python3 -m npw solve --mode auto --bf16 --fast --shape prism --params 6 1 --grid 24 --n 3 --dpl 15
```

## Where the time goes

![Measured speed and iteration ratios by real refractive index and grid size for a hexagonal prism at DPL 30. Ratios above one favour the learned correction.](docs/assets/prism30.svg)

A reduction in iterations can be too small to pay for setup. These descriptive sweeps reuse six prism masks. They are separate from the held-out comparison. [DPL 15](docs/assets/prism15.svg) · [17 individual particles](docs/assets/cases.svg) · [Component tests](docs/assets/components.svg) · [Trial data](results/README.md)

**Explore a cell.** Run `make report` and open `run/heatmap.html` in a browser. Switch between DPL 15 and 30, elapsed time and iterations. At DPL 30 a separate row shows the six larger prisms at $n=3$. Select a cell for the individual runs, both residuals, the relative difference in extinction efficiency and a command to repeat the comparison. Expand the runs to see the original Y and X values. The report works offline in English and Russian. Only Python and NumPy are required.

**How much time does it save on a large particle?** At $n=3$ and DPL 30, the hexagonal prism at $g=96$ took 51.1 minutes with NPW and 34.4 minutes with the correction. At $g=128$ the system has 5,448,192 complex unknowns. The median time for both polarizations fell from **235.6 to 180.0 minutes** (1.309×), including 9.24 seconds to prepare and save the correction. The network saved time in both run orders at both sizes. [Log-scale plot](docs/assets/scaling.svg) · [Individual runs and limitations](results/README.md#grid-size-and-elapsed-time)

## How the network enters ADDA

![A 3D encoder and decoder produce 31 channels. Two heads produce local D and S blocks. ADDA uses one analytical FFT application per preconditioner call.](docs/assets/architecture.svg)

For each residual $r$, the preconditioner returns

$$
z=(I+D)^{\mathsf T} M_{\mathrm{NPW}}(I+D)\,r+Sr.
$$

Each dipole receives a full complex $3\times3$ block of $D$ and a complex symmetric block of $S$. The ordinary transpose preserves complex symmetry. The existing `-iter bicg` path uses preconditioned COCG. No neural forward pass is needed per iteration. [Equations, symbols and file format](docs/method.md) · [Network source](npw/network.py) · [Native multiplication](vendor/adda/src/npw_local.inc)

## Verification

```bash
make check
make release-test
make figures
python3 -m training.fit
python3 -m tools.check_operator --cases results/example.json --out run/reference
python3 -m npw benchmark --cases results/main.json --repeats 2 --out run/local
```

* `make check` validates the archive, pairs, order, residuals, mask identities and published statistics.
* `make test` exercises the normal CPU path and actual ADDA processes. `make release-test` also builds the fixed FFT plan and the low-startup bridge, compares all eight shapes with an independent operator, checks malformed inputs and reruns the two final training updates. It checks every occupied coordinate in order and all FFT grid sizes against ADDA's own geometry export for 457 combinations of shape, parameters and grid size.
* The tests compare the published timing ratios with the raw trials. They check a real iteration reduction on the example and verify that failed solves never enter a speedup. They impose no wall-time threshold on another machine. To test the optional CUDA convolutions, install a CUDA build of PyTorch and run `python3 -m pytest -q -m cuda` after `make`.
* `make figures` regenerates the GitHub artwork and a six-page print copy at `run/figures.pdf`. To leave the tracked images untouched, run `python3 -m tools.figures --out run/plots --pdf run/figures.pdf`.
* [The training guide](training/README.md) explains how to replay 9,984 measured solver calls and how to repeat individual experiments. The earlier U-Net pretraining corpus is outside the scope of this branch.

<details>
<summary><strong>Test coverage on the reference machine</strong></summary>

The full CPU suite passed 124 tests. Two additional CUDA tests on an RTX 3090 Ti verified agreement with CPU tensors and a complete ADDA solve for both polarizations. Coverage.py measured 92% combined statement and branch coverage of the Python packages `npw`, `training` and `tools` in the CPU suite. The native C/C++ and Fortran code is exercised through integration tests and numerical comparisons. The percentage applies only to Python.

After `make release-test`, run these optional commands inside the virtual environment.

```bash
python3 -m pip install coverage
python3 -m coverage run --source=npw,training,tools --branch -m pytest -q -m 'not cuda'
python3 -m coverage report -m
```

</details>

This independent branch contains one trained architecture, its numerical weights, the solver source and the evidence needed to evaluate it. [ADDA provenance, modifications and license](vendor/README.md).
