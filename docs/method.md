# How the preconditioner works

[Run a case](../README.md) · [Results and controls](../results/README.md) · [Reproduce the final training steps](../training/README.md) · [По-русски](ru.md)

The network prepares two small matrices per occupied dipole. ADDA still constructs its own physical interaction, propagates both incident polarizations and checks the final residual. The learned matrices enter only when the Krylov method asks for a preconditioned residual.

![Two-level encoder and decoder with channel widths 24, 48, 96, 48, 24. Local matrices D and S wrap the analytical FFT operator in ADDA.](assets/architecture.svg)

## 1. What one solve means

The target is one homogeneous, isotropic, nonabsorbing dielectric in a homogeneous medium. The incident wave propagates along the positive $z$ axis. The two right-hand sides correspond to linear polarizations along $y$ and $x$. Everything below uses the cubic dipole spacing $d$ as the length unit.

| Quantity | Meaning |
|---|---|
| $n$ | Real relative refractive index. The physical relative permittivity is $n^2$. |
| $\lambda$, $k$ | Wavelength and wavenumber in the surrounding medium, $k=2\pi/\lambda$. |
| $\mathrm{DPL}=\lambda/d$ | Dipoles per wavelength. The dimensionless wavenumber is $kd=2\pi/\mathrm{DPL}$. |
| $g$ | Number of grid cells across the bounding box along $x$. Its nominal width in wavelengths is $g/\mathrm{DPL}$. |
| $N$, $L$ | Number of occupied dipoles and the three padded FFT lengths. $P=L_xL_yL_z$ counts padded sites. |

For a fixed grid, increasing DPL decreases the physical size in wavelengths. To refine the grid for a fixed scattering problem, increase $g$ and DPL in proportion, keep the shape ratios and $n$ fixed and compare observables. A small algebraic residual alone says nothing about convergence to the continuous scattering solution.

Write the discrete dipole approximation (DDA) system as $A x=b$. Each of the $N$ occupied sites contributes three complex entries, so $x,b,r\in\mathbb C^{3N}$. Here $x$ is the solver unknown, $b$ is the incident excitation and $r=b-Ax$ is the residual. With point interactions, a single scalar material and lattice dispersion relation (LDR) polarizability, the matrix is complex symmetric. The [preconditioned branch of `-iter bicg`](../vendor/adda/src/iterative.c) implements preconditioned conjugate orthogonal conjugate gradient (PCOCG).

At step $j$ the method computes $z_j=M r_j$ and $\rho_j=r_j^{\mathsf T}z_j$. Starting with $x_0=0$ and $p_0=z_0$, it updates

$$
a_j=\frac{\rho_j}{p_j^{\mathsf T}A p_j},\qquad
x_{j+1}=x_j+a_j p_j,\qquad
r_{j+1}=r_j-a_j A p_j.
$$

After applying $M$ to the new residual, the next direction is $p_{j+1}=z_{j+1}+(\rho_{j+1}/\rho_j)p_j$. The bilinear products use an ordinary transpose. Norms use complex magnitudes. We require both final, explicitly recomputed relative residuals $\lVert b-Ax\rVert_2/\lVert b\rVert_2\le10^{-5}$. A trial fails if either solve breaks down, reaches the limit without passing, or lacks a final check.

## 2. What the analytical baseline already does

**NPW** is the project's name for the *non-periodic windowed medium* preconditioner. The discrete Fourier transform is periodic on a padded grid with $L_i\ge 2B_i$, where $B_i$ is the corresponding bounding-box length in cells. Opposite faces of the particle box therefore do not become neighbours on that period.

Let $G(t)$ be the $3\times3$ point-dipole Green tensor at integer displacement $t$, with $G(0)=0$. For each padded index $j$, the kernel sums eight images. Products and division of three-component grid indices below are componentwise.

$$
C(j)=\sum_{e\in\{0,1\}^3} G(j-eL)\prod_{i=1}^{3} h\left(\left|\frac{j_i-e_i L_i}{L_i}\right|\right).
$$

The one-dimensional window $h(u)$ on $0\le u\le1$ is triangular $1-u$ or a modified Hann window $h_0+s h_0(1-h_0)(2h_0-1)$ with $h_0=(1+\cos(\pi u))/2$. The analytical medium uses the auxiliary permittivity $n^2(1+\mathrm i\eta)$ with damping $\eta$ and imaginary unit $\mathrm i$. This damping changes only the preconditioner.

For a Fourier index $q$, $H(q)=[I_3-\alpha\,\mathcal F(C)(q)]^{-1}$. Here $I_3$ is the three-dimensional identity, $\alpha$ is the LDR polarizability of the auxiliary medium and $\mathcal F$ is a three-dimensional discrete Fourier transform. Let $J$ zero-fill unoccupied padded sites. Its transpose gathers results back to occupied sites. Then

$$
M_{\mathrm{NPW}}=J^{\mathsf T}\mathcal F^{-1}
\operatorname{blockdiag}_{q} H(q)\,\mathcal F J.
$$

See [ADDA construction](../vendor/adda/src/precond.c) and the [independent NumPy implementation](../tools/check_operator.py). Both arms of every paired trial use the same $(\eta,h,s)$ from [the calibration table](../weights/rules.json).

## 3. What the network learns

[Geometry](../npw/geometry.py) matches the dipole order used by ADDA, with $x$ varying fastest. [Input construction](../npw/predict.py) crops the occupied box and zero-pads each axis to a multiple of four for two downsampling stages. There are nine real channels.

| Channels | Value on occupied sites |
|---|---|
| 1 | The occupancy mask, one inside the particle and zero outside. |
| 2 | City-block distance to the nearest empty site, scaled by $n/\mathrm{DPL}$. |
| 3 | Distance to the centre of the cropped grid, capped at 28.75 cells and scaled by $n/\mathrm{DPL}$. |
| 4–6 | $n-3$, $15/\mathrm{DPL}-1$ and $\log(ka_{\rm eq}/4)$. Here $ka_{\rm eq}=kd(3N/(4\pi))^{1/3}$ uses the volume-equivalent radius. |
| 7–9 | $\log(\max(\eta,10^{-4})/0.05)$, a Hann indicator and window parameter $s$. |

The [3D U-Net](../npw/network.py) adds the first convolutions of the three geometric and six conditioning channels. At each level, two $3^3$ convolutions with GELU activations extract features. Strided $2^3$ convolutions downsample. Transposed convolutions upsample and concatenate encoder skips. Channel counts are 24, 48, 96, 48 and 24. The 31 real outputs represent nine complex entries of a full tensor, six complex entries of a symmetric tensor and one gate logit.

The [projection](../npw/project.cpp) averages over signed axis permutations that preserve the **padded FFT dimensions**. The symmetry group has 8, 16 or 48 elements. Identical transformed masks share a U-Net evaluation. Each tensor is returned to the original frame as $R^{\mathsf T} T R$, where $R$ is the signed permutation matrix and $T$ is the prediction in the transformed frame. The scalar logit is averaged without a component transform. Only occupied sites survive. These discrete coordinate changes do not sample new physical illumination directions.

### Calibration and surface correction

A [24-entry descriptor](../npw/features.py) summarizes material, window, size, shape, exposed faces and FFT padding. A two-hidden-layer network of width 40 with SiLU activations and a linear skip adjusts a fitted 12-entry starting vector. The resulting 12 coefficients specify four complex gains through log magnitude and phase, a complex isotropic bias for the symmetric tensor, a gate offset and a log slope.

For either predicted tensor $T$, split off its isotropic part $T_0=\operatorname{tr}(T)I_3/3$. The calibrated tensor is $c_0T_0+c_1(T-T_0)+b_0I_3$. Each tensor has its own complex gains $c_0,c_1$, and $b_0$ is zero for the full tensor. A sigmoid converts the adjusted logit and depth prior to one scalar weight $w_i\in[0,1]$ per site.

The surface head uses the first 16 descriptors. It solves a fitted quadratic model with a bounded step to produce 12 more real coefficients. These encode three complex coefficients for each tensor. Their spatial bases are computed from the centred difference $v$ of the occupancy mask smoothed along each axis by $(1,2,1)/4$. Write $t=v^{\mathsf T}v+0.12^2$ and $a=v^{\mathsf T}v/t$. At a site with an empty face neighbour the two bases are $vv^{\mathsf T}/t$ and $aI_3-vv^{\mathsf T}/t$. The third is $aI_3$ at sites without an empty face neighbour. It vanishes in a uniform interior. The scalar gate multiplies both the calibrated tensor and these additions.

## 4. What changes inside an iteration

Assemble the resulting gated blocks into block-diagonal matrices $D=\operatorname{blockdiag}_iD_i$ and $S=\operatorname{blockdiag}_iS_i$, with $S_i=S_i^{\mathsf T}$. Define $U=I_{3N}+D$. ADDA applies

$$
\boxed{M_{\rm neural}=U^{\mathsf T} M_{\rm NPW} U+S.}
$$

The right multiplication is fused with scatter and the left multiplication with gather in [npw_local.inc](../vendor/adda/src/npw_local.inc). The added term uses the original residual. Since $M_{\rm NPW}^{\mathsf T}=M_{\rm NPW}$, the result stays complex symmetric even for nonsymmetric $D_i$. At $D=S=0$ it reduces exactly to NPW. This structure preserves the symmetry required by PCOCG. It does not guarantee faster convergence.

Each application costs one forward and one inverse three-component FFT plus small matrix products, of order $P\log P+N$. The neural correction adds local work proportional to $N$ and 240 bytes of complex values per site. The network stays outside the Krylov loop. The largest costs on easy cases can be loading the model and exporting the blocks.

## 5. What the solver reads

The [reader](../vendor/adda/src/npw_blocks.inc) and [writer](../npw/predict.py) share the project-specific file format `NPWBLK01`. A file belongs to one geometry, material, FFT grid and analytical rule. It has a 128-byte little-endian header and one 256-byte record per occupied dipole.

| Offset | Payload |
|---|---|
| Header 0 | Eight ASCII bytes `NPWBLK01`. |
| Header 8 | Eight unsigned 64-bit integers for $N$, three box lengths, three FFT lengths and the window code (0 triangular, 1 Hann). |
| Header 72 | Four binary64 values $n,kd,\eta,s$ followed by 24 reserved bytes. |
| Record 0 | Three unsigned 32-bit box coordinates followed by a 32-bit XOR checksum. |
| Record 16 | Fifteen complex128 values. $D_i$ uses row-major order. $S_i$ uses `xx yy zz xy xz yz`. |

File size, coordinates, material, window and finite entries are checked before solving. The checksum catches accidental damage. For reproducibility every export also reports the SHA-256 digest of the complete file.
