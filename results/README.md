# Native ADDA benchmark

[Overview](../README.md) · [Method](../docs/method.md) · [Training split](../training/README.md) · [По-русски](../docs/ru.md)

**What is compared?** Both arms solve the same physical system in the same sequential ADDA binary. The baseline uses the project's calibrated analytical NPW kernel. The second arm adds learned local matrices around that kernel. This isolates the incremental benefit of the neural correction. Earlier comparisons with an unpreconditioned solver have a different denominator.

## Main result

![Measured seconds and speed ratios for all 17 particles, sorted by refractive index. The first four cases took longer with the neural correction.](../docs/assets/cases.svg)

[17 case definitions](main.json) · [153 individual runs](main.csv) · [Small reproducible example](example.json)

The panel contains nine initial test particles and eight further held-out particles. Voxel masks are compared after translation, axis permutations and reflections. There are 17 distinct geometries. None was used to fit the final heads or choose the checkpoint. Each particle has three runs in each of three arms. The order cycles so every arm occupies each slot once. All 153 runs passed both polarization checks.

| Arm | Iterations | Sum of median times | Geometric mean speed vs NPW | Faster by time |
|---|---:|---:|---:|---:|
| Analytical NPW | 14,073 | 140.637 s | 1.000× | — |
| NPW + initial U-Net | 11,958 | 126.886 s | 1.048× | 11/17 |
| NPW + final model | 10,499 | 111.051 s | 1.163× | 13/17 |

Relative to analytical NPW the total iteration count fell by **25.4%**. The correction reduced iteration count for 16 particles and tied on one. Its extra cost made four small-index cases slower in elapsed time. The largest time ratio on this panel was **1.49×** for the cylinder at $g=26$, $n=4$, DPL 30. Relative to the initial U-Net the final model won 15 of 17 time comparisons and reduced the summed median time by **12.5%**.

### Why there are two speed ratios

For each case and arm we take the median over repeats of **ADDA wall time plus block preparation in that same repeat**. Preparation covers geometry, inference, symmetry projection, conversion and writing the correction file through `fsync`. The analytical setup, FFT planning, reading blocks and both physical solves are inside ADDA's wall clock. The model is resident. Python startup, initial weight loading, timing harness overhead and post-run checks are outside this metric.

Let $t_i$ and $u_i$ be those medians for analytical and corrected NPW on particle $i$.

* **1.266×** is $\sum_i t_i/\sum_i u_i$. It summarizes this workload if each particle is solved once. Time saved is $1-\sum_i u_i/\sum_i t_i=21.0\%$.
* **1.163×** is $\exp(\operatorname{mean}_i \log(t_i/u_i))$. It weights each particle equally. Resampling the 17 whole particles with replacement 10,000 times gives a descriptive 95% interval of **1.088–1.241×**. This describes sensitivity to the sampled particles, not timing variability on another machine.

Iteration totals use the median of $K_Y+K_X$ per case. With an even number of repeats the median can be half-integral. Each actual ADDA run has integer counts. We never infer a speedup from an unfinished solve.

### Repeat measurements

The [two-arm run from this branch](release.csv) uses the exact `benchmark` command below with two repeats. It ran the release code on the same 17 cases with CPU affinity set and no other intensive CPU workloads observed at the beginning or end. We checked all 68 ADDA logs. The 34 FP32 exports matched the original training implementation byte for byte. The result was **141.214 s → 111.145 s**, a ratio of sums of **1.271×**, geometric mean **1.160×** and **13/17 wins**. The production timings in the first table use three repeats and include the earlier model as a third arm.

```bash
python3 -m npw benchmark --cases results/main.json --repeats 2 --out run/paired_release
```

The [pinned repeat](pinned.csv) reruns all 153 jobs with the **same weights** and explicit CPU affinity. The Python process and ADDA children were restricted to logical CPUs 8–11. The concurrent training control ran on CPUs 0–5. The host also served unrelated multithreaded work. The cores were shared. Total time rose for both arms. NPW took **197.655 s** and the learned option took **158.490 s**, a 1.247× ratio and 13/17 wins. This is a separate sensitivity check. We leave the original timings intact.

The [fixed-plan repeat](fixed.csv) changes FFTW planning from `MEASURE` to `ESTIMATE`. For each of 17 cases and three arms, **all three repeats** matched the Y/X iteration counts and final residuals printed in the independent component experiment. The same exported matrices were used in both builds. With production planning the Y/X counts varied across repeats in 9 cases for NPW, 8 for the initial network and 9 for the final model. The two plans give different trajectories. We use the fixed build for numerical checks and the production build for the headline timing.

### Starting a fresh process for every particle

The [cold-start experiment](cold.csv) times process creation through exit. Each of the 17 inputs has three trials per arm in a balanced order. The baseline command calls the native ADDA binary directly. It avoids starting Python. The two neural-capable commands pay for the Python interpreter, imports, automatic choice, any model loading and export, ADDA and logging. The binaries and optional graphs were built beforehand. The operating system's file cache was left intact.

| Invocation | Sum of median times | Ratio of sums | Geometric mean | Time wins |
|---|---:|---:|---:|---:|
| Direct ADDA with NPW | 148.886 s | 1.000× | 1.000× | — |
| `solve --mode auto --bf16` | 132.619 s | 1.123× | 0.963× | 8/17 |
| `solve --mode auto --bf16 --fast` | 121.248 s | 1.228× | 1.076× | 11/17 |

Both automatic modes selected the network for 14 particles and analytical NPW for the other three. All 84 neural exports matched the BF16 fingerprints byte for byte. There were no retries. Restricting attention to these 84 launches, the median elapsed time outside ADDA fell from 1.047 s to 0.422 s. This difference includes inference, I/O and process overhead. The fast path loads locally prepared TorchScript graphs through LibTorch. It avoids importing the Python Torch package at run time.

Total elapsed time fell by **18.6%** for the fast path relative to the direct NPW command. The ordinary Python path saved total time but lost on more than half of the particles. In this series, too, the host had other work during part of the measurement. Run your own comparison with

```bash
make fast
python3 -m tools.cold --cases results/main.json --out run/cold
```

## Mixed precision and refractive index 4

| Panel | Precision of CPU convolutions | NPW time | Corrected time | Ratio of sums | Geometric mean | Time wins |
|---|---|---:|---:|---:|---:|---:|
| [Main, 17 cases](bf16.csv) | BF16 | 140.776 s | 111.073 s | 1.267× | 1.176× | 14/17 |
| [Index 4, standard damping](high_default.csv) | FP32 | 105.480 s | 86.768 s | 1.216× | 1.182× | 15/16 |
| [Index 4, alternate damping](high.csv) | FP32 | 102.622 s | 79.308 s | 1.294× | 1.265× | 15/16 |
| [Index 4, alternate damping](high_bf16.csv) | BF16 | 102.532 s | 79.351 s | 1.292× | 1.270× | 16/16 |

Each row uses four balanced repeats per arm. The [high-index panel](high.json) has eight other geometries, each evaluated at DPL 15 and 30. This gives 16 conditions on eight masks. The `--high-index` option changes the damping of **both arms** from 0.30 to 0.19 at DPL 15 and from 0.05 to 0.075 at DPL 30. In FP32 with this profile, the geometric mean speed was 1.396× at DPL 15 and 1.147× at DPL 30. The one loss was the bisphere at $g=17$, DPL 30, with 0.974×. All 16 iteration counts improved.

BF16 affects the CPU convolutions. Stored tensors and the native solver remain complex128. Changing convolution precision can change Krylov trajectories, so the small difference in total times is not evidence that BF16 is always faster.

## Prism heatmaps

The maps keep the hexagonal prism shape and aspect ratio fixed. Each column has a different grid size $g$. Each row has a different real refractive index $n$. The same six voxel geometries recur across the two sweeps. These measurements describe a family of particles. They do not add independent test masks to the main panel. When a case also appears in the main panel, the map uses its own two new paired trials. This is why a repeated input can have a different time here.

![Measured time and iteration ratios at DPL 30](../docs/assets/prism30.svg)

At DPL 30, **18 of 36 conditions** improved in time. Iteration counts improved for 26 and tied for seven. The network saved time at every $n=4$ grid size and lost time at every $n=1.5$ grid size. At $g=36$ and $n=4$ the median fell from 273.22 to 185.06 seconds including block setup. At $g=16$ and $n=4$ the speed ratio was 1.15×. Expensive particles dominate the ratio of sums, 1.371×. Giving each cell one vote yields 1.063×.

[DPL 30 inputs](prism30.json) · [144 runs](prism30.csv)

![Measured time and iteration ratios at DPL 15](../docs/assets/prism15.svg)

At DPL 15 the network reduced iteration counts in **36 of 36 conditions** and time in **31 of 36**. All five time losses were at $n=1.5$. The geometric mean speed was 1.264× and the ratio of summed times was 1.629×. The largest observed gain was 1.87× at $g=32, n=4$ with 11,178 versus 6,184 iterations. These runs used explicit affinity on a shared host with other multithreaded work. Inspect both repeats before interpreting a single time ratio.

[DPL 15 inputs](prism15.json) · [144 runs](prism15.csv)

Each cell uses two repeats per arm with reversed run order and the **standard** analytical calibration. Labels give ratios rounded to two decimals. The shared colour scale is logarithmic and saturates at 0.625× and 1.6×. Near 1×, timing jitter alone can change the ranking. At fixed $g$, DPL 15 doubles the nominal width in wavelengths compared with DPL 30. This changes the physical problem. For a resolution study, hold $g/\mathrm{DPL}$ constant.

### Extinction on both grids

For every repeat, the `qext_y` and `qext_x` columns contain the dimensionless extinction efficiencies from ADDA's `CrossSec-Y` and `CrossSec-X`. For the same particle, repeat and polarization, we compute

$$
\delta_Q=\frac{|Q_{\mathrm{ext,neural}}-Q_{\mathrm{ext,NPW}}|}{|Q_{\mathrm{ext,NPW}}|}.
$$

| DPL | Matched comparisons | Median $\delta_Q$ | Maximum $\delta_Q$ | Where the maximum occurs |
|---:|---:|---:|---:|---|
| 15 | 144 | 2.31 × 10⁻⁶ | 1.16 × 10⁻⁵ | $g=36$, $n=3.5$, X, repeat 2 |
| 30 | 144 | 6.01 × 10⁻⁷ | 5.88 × 10⁻⁶ | $g=32$, $n=3$, Y, both repeats |

These are paired differences on the same lattice. Neither result is an exact reference. The residual tolerance applies to the linear system and does not bound the error in an observable. See [numerical checks](#numerical-checks) for validation against tighter solves on separate cases.

Use the [offline report](../tools/explore.py) to inspect the two polarizations, true residuals, preparation, solver time and command for a cell. Expand **Individual runs** to see all eight extinction values in the selected cell. The first command uses the published data. The next two regenerate one entire grid on your machine, which can take hours.

```bash
make report
python3 -m npw benchmark --cases results/prism30.json --repeats 2 --out run/map30
python3 -m tools.explore --from-run run/map30 --out run/local30.html
```

## Grid size and elapsed time

![Native solver time versus grid size for a hexagonal prism at index 3 and DPL 30, with a logarithmic time axis and setup shown separately.](../docs/assets/scaling.svg)

[Larger case definitions](scaling.json) · [Larger-case measurements](scaling.csv) · [Original sweep](prism30.csv)

The first six points reuse the $n=3$ row of the DPL 30 heatmap. The continuation starts at $g=40$ with explicit CPU affinity. Both series ran on a shared workstation. The analytical and learned variants use the same material and FFT grid for each comparison. As $g$ grows at fixed DPL, both the number of dipoles and the size in wavelengths increase. This plot describes the measured cost of that family, without fitting a complexity law.

At $g=64$, 227,072 dipoles give 681,216 complex unknowns. The median Y+X count fell from 2,047 to 1,467.5. Preparing and saving the matrices took 1.029 seconds of the 340.530 seconds including ADDA. The baseline took 432.484 seconds. The ratio is 1.270×. The table shows medians of total times and a separate median setup column. Setup is already included in the neural total.

At $g=72$ the prism has 323,424 dipoles. Both repeats used 2,330 iterations with NPW and 1,793 with the network. The ratio of median times was 1.246× (667.707 s versus 536.045 s).

At $g=96$ there are **766,464 dipoles** and 2,299,392 complex unknowns. Each trial includes both polarizations. The two trials with the learned correction finished sooner in either run order.

| Repeat | First arm | Iterations NPW → neural | NPW | Neural including setup | Setup alone |
|---|---|---:|---:|---:|---:|
| 1 | NPW | 4,043 → 2,846 | 3,255.725 s | 2,072.597 s | 3.961 s |
| 2 | Neural | 4,038 → 2,862 | 2,874.623 s | 2,053.554 s | 3.828 s |

The ratio of median times is **1.486×** (3,065.174 s versus 2,063.076 s). The analytical timings differ by 381 s across runs, so the exact speedup depends on load. The median iteration count fell by 29.4%. A half-integer median is the average of two integer counts.

At $g=96$ the worst recomputed relative residual was 9.44 × 10⁻⁶. The largest [relative difference in extinction efficiency](#extinction-on-both-grids) was 6.46 × 10⁻⁶, on the X polarization in the second repeat. The `qext_y` and `qext_x` columns in [the trial data](scaling.csv) contain the original efficiencies for each run.

### Largest prism

At $g=128$ the prism contains **1,816,064 dipoles**. Each dipole contributes three complex unknowns, giving 5,448,192 in total. The padded FFT grid is $256\times300\times256$. Both arms used the same analytical kernel and zero initial field. The neural arm used the FP32 network on the CPU.

| Repeat | First arm | Iterations NPW → neural | NPW | Neural including setup | Setup alone | Speedup |
|---|---|---:|---:|---:|---:|---:|
| 1 | NPW | 7,598 → 5,409 | 13,924.803 s | 10,927.790 s | 9.241 s | 1.274× |
| 2 | Neural | 7,470 → 5,459 | 14,341.530 s | 10,670.929 s | 9.245 s | 1.344× |
| **Medians** | | **7,534 → 5,434** | **14,133.166 s** | **10,799.359 s** | **9.243 s** | **1.309×** |

Dividing the two median times gives **1.309×**. The correction saved 55 minutes 34 seconds per two-polarization solve (23.6%) and reduced the iteration count by 27.9%. Each arm passed all four residual checks. The largest recomputed relative residual was 9.86 × 10⁻⁶. The largest relative difference in extinction efficiency was 1.32 × 10⁻⁵, on Y in repeat 2. The residual tolerance applies to the linear system. The extinction comparison measures agreement between two solves on this lattice.

We ran the [initial release](https://github.com/KirillSalnikov/ADDA-neural-preconditioner/tree/a59ced624ea9e3b1d8f2c321f68b8000ece349a0) on logical CPUs 8–11. A shutdown interrupted the second pair. We kept the complete first pair, discarded both timings from the interrupted pair and repeated both arms in reverse order after a fresh warm-up. The ADDA binary, weights, [FP32 block file](blocks.csv) and solver settings matched across boots. Two complete pairs establish the direction of the effect in these runs. The exact ratio remains sensitive to other work on the host.

The 24 measured runs at $g=40$ through 128 add up to about 18 hours on the reference machine. To resume an interrupted benchmark, repeat the command with `--resume`. The driver validates and reuses complete pairs and reruns the unfinished pair.

```bash
python3 -m npw benchmark --cases results/scaling.json --repeats 2 --out run/larger
```

To explore these measurements, run `python3 -m tools.explore --from-run run/larger --out run/larger.html`. This shows only the six cases from your own run. The bundled report generated by `make report` shows the published scaling results in a separate row under the DPL 30 grid.

## Numerical checks

[33 field checks](fields.csv) · [Independent implementation](../tools/check_operator.py)

Each particle has a tighter reference solve with a relative tolerance of $10^{-9}$ on the **same discrete system**. The ordinary tolerance is $10^{-5}$. The historical control also runs the parent NPW binary, the new analytical branch, explicit zero corrections and the learned corrections. With fixed FFT plans the first three ordinary-tolerance controls produced identical internal field and cross-section files. The standalone verification command repeats the four branches available here, including explicit zeros.

| Largest error over either polarization | 17 main cases | 16 high-index conditions |
|---|---:|---:|
| Relative difference of one preconditioner application vs an independent implementation | 5.19 × 10⁻¹⁴ | 3.50 × 10⁻¹⁴ |
| Relative internal-field error of the learned solve | 2.25 × 10⁻⁵ | 2.40 × 10⁻⁵ |
| Relative extinction-efficiency error of the learned solve | 3.21 × 10⁻⁶ | 1.79 × 10⁻⁵ |

Values in the table are rounded upper bounds. The field error is $\lVert E-E_\mathrm{ref}\rVert_2/\lVert E_\mathrm{ref}\rVert_2$ on matching dipoles. Extinction uses $|Q_\mathrm{ext}-Q_{\mathrm{ext,ref}}|/\max(|Q_{\mathrm{ext,ref}}|,10^{-14})$. The operator check compares the native input/output pair of the first application with an independent calculation. These tests address the linear solve. Physical accuracy versus a continuum solution needs a separate grid study.

## Which components matter?

![Fixed-plan iterations in eight experiments. Removing spatial predictions loses most of the benefit. The full model uses 10,476 iterations.](../docs/assets/components.svg)

[136 component runs](ablation.csv)

All eight variants use the same 17 cases and `FFTW_ESTIMATE`. The full correction uses 10,476 iterations versus 13,956 for NPW. Zeroing all 31 learned spatial outputs while keeping the fitted controllers, geometric basis and gate prior gives 13,274 iterations. Retaining only the multiplicative block D gives 11,754. Retaining only the additive block S gives 13,973. These interventions show that the learned maps and the way their outputs are combined both matter. The changes from different interventions are not independent.

## Reproduce a measurement

```bash
make check
make release-test
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python3 -m npw benchmark --cases results/example.json --repeats 2 --out run/smoke
python3 -m npw benchmark --cases results/main.json --repeats 4 --out run/paired
python3 -m npw benchmark --cases results/high.json --repeats 4 --high-index --out run/high
python3 -m tools.check_operator --cases results/example.json --out run/strict
```

The new benchmark runs two arms in alternating order. The original three-arm series is preserved as numerical observations. Only the selected model ships here. For a numerical regression use `--fixed` after `make fixed`. For ordinary timing leave it off. A previous results directory is never overwritten.

| CSV field | Definition |
|---|---|
| `case` | Deterministic key for the input JSON object, ending with the rank count. |
| `repeat`, `order` | Zero-based repeat number and execution slot within the repeat. |
| `arm` | `npw`, `previous` or `neural`. |
| `it_y`, `it_x` | Final iteration numbers read from the two ADDA convergence traces. |
| `true_y`, `true_x` | Independently recomputed final residuals reported by ADDA. |
| `wall_s`, `prep_s` | Internal ADDA wall time and neural block preparation time in seconds. Analytical runs have zero external preparation. |
| `qext_y`, `qext_x` | Dimensionless extinction efficiencies from ADDA for each polarization, included in the prism sweeps and the scaling series. |

[Block fingerprints](blocks.csv) record SHA-256 digests of the exported local matrices in both precision modes. The export checks include [six additional cases](transfer.json) and [five larger prisms](large.json) through $g=128$. Timings are reported only for cases with corresponding trial records. A fingerprint alone says nothing about a completed solve. Different vector instructions and library versions can change the last bits.

The release code was compared with the research implementation in 164 configurations, including the 1,816,064-dipole prism at $g=128$. With FP32 and BF16 convolutions, and with both the Python and LibTorch backends, **all 656 generated files** were identical to the corresponding reference on the same host. The public index includes the evaluation subset. No executable models are downloaded.

### Host and controls

The benchmark host used an AMD Ryzen 9 7950X, Ubuntu 24.04, GCC 13.3, FFTW 3.3.10, Python 3.12.3, PyTorch 2.10.0, NumPy 2.4.2 and SciPy 1.17.0. ADDA is sequential, with three CPU threads for the network. The original timings ran while a separate GPU training control was active. The requested user-service CPU affinity was not enforced by the host cgroup. Treat the first series as OS-scheduled. Arms ran serially with balanced order.

Both sides use `-int poi -pol ldr -iter bicg -init_field zero -sym no -eps 5 -recalc_resid`, one rank and a ceiling of 15,000 iterations per polarization. The shared [calibration table](../weights/rules.json) covers six indices at four DPL values. Each entry was selected from 12 window and damping combinations on a separate prism, ellipsoid and box. A candidate is ranked by failure count then the geometric mean of iteration counts. Off-grid inputs use the nearest rule in units of 0.5 in refractive index and 5 in DPL.

Production FFTW planning can choose different floating-point reduction orders. As a result, trajectories and final counts may differ slightly even with the same block file. Never combine iteration counts from fixed-plan checks with production times in one speed ratio.
