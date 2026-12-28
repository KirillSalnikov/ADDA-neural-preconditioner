# Solver provenance

[adda/](adda/) is the source tree used by the native experiments. It identifies itself as **ADDA 1.5.0-alpha3**. The parent is the project's [analytical NPW implementation at 9064de3](https://github.com/KirillSalnikov/ADDA-neural-preconditioner/tree/9064de3067c5eaf5ebff9844584c6de6e71fcd19/experiments/hex_npw/native). The upstream project is [adda-team/adda](https://github.com/adda-team/adda). The extra preconditioner flags belong to this fork.

## Changes in this branch

The NPW + U-Net changes were made on 27–28 December 2026. All unlisted files match the parent tree.

| Source | Change |
|---|---|
| [param.c](adda/src/param.c), [vars.c](adda/src/vars.c), [vars.h](adda/src/vars.h) | Parse and validate `-npw_blocks` for a specified NPW kernel. |
| [ADDAmain.c](adda/src/ADDAmain.c), [precond.h](adda/src/precond.h) | Load the correction after building the analytical symbol. |
| [precond.c](adda/src/precond.c) | Apply the local transforms when scattering to the FFT grid and gathering from it. |
| [npw_blocks.inc](adda/src/npw_blocks.inc) | Check file size, material, grid, window, per-dipole coordinates, checksum and finite entries. Provide a first-application probe for testing. |
| [npw_local.inc](adda/src/npw_local.inc) | Implement the right and left matrix products, the additive term and an optional symmetric symbol product. |

The solver recurrence in [iterative.c](adda/src/iterative.c) is unchanged. The public driver always supplies explicit damping and window settings. It clears inherited `ADDA_*` settings and leaves the optional `ADDA_NPW_SYM_PRODUCT` optimization off in both arms. Other options and the legacy headers in the vendor tree belong to the parent build. The release API and benchmarks cover the sequential FFTW3 path.

`make` builds the measured production configuration. `make fixed` copies the source into `build/fixed` and replaces `FFTW_MEASURE` with `FFTW_ESTIMATE` in `fft.c` and `precond.c` for numerical regression. Both builds disable the automatic Git hash in the binary.

The ADDA source and modifications are distributed with their existing [GNU General Public License](adda/LICENSE) and copyright notices. See the individual files for additional notices.
