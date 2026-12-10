# Design Specification: 3-Patch All-Spherical 3D Puncture Solver (`punctures_3d_multipatch`)

This specification documents the agreed mathematical, algorithmic, and
repository-interface design for a fifth Pinndorama solver package,
`src/pinndorama/solvers/punctures_3d_multipatch/`, which solves the
three-dimensional conformally flat binary-puncture Hamiltonian constraint on
three overlapping `SinhSpherical` charts combined through a closed-form $C^6$
Partition of Unity.

The solver is designed both to push single-configuration 3D accuracy past the
native `SinhSymTP` puncture-cone floor (targeting `< 1.0e-10` volume-weighted
relative $L_2$ error inside `r < 15M` in `<= 5 min` on CPU) and to provide a
clean, unified all-spherical spatial trunk for the Horizon I and Horizon II 3D
neural operators described in `docs/neural_operators_3d_roadmap.md`.

---

## 1. Scope & First-Class Repository Integration

- **Dedicated solver package:** `src/pinndorama/solvers/punctures_3d_multipatch/`,
  preserving `src/pinndorama/solvers/punctures_3d/` and its native `SinhSymTP`
  publication contract untouched. Planned package modules:
  - `config.py` (strict TOML schema, validation, and proportional CLI resolution
    scaling)
  - `coordinates.py` (three `SinhSpherical` charts, shared azimuthal grid, and
    cell-centered patch sampling)
  - `operator.py` (algebraically singularity-free spherical Laplacian, $C^6$
    Partition-of-Unity product-rule operators, outer Robin operator, and exact
    5-angle azimuthal Fourier Bowen--York source decomposition)
  - `model.py` (orthonormal real spherical harmonics $Y_{\ell m,\sigma}$,
    solid-harmonic spectral radial trunk $\sigma_\alpha^\ell \cos(n\pi s_\alpha/2)$,
    and TOML-configurable Bowen--York cusp enrichment)
  - `multistage.py` (joint 3-patch row-blocked Householder QR+SVD Variable
    Projection with symmetric azimuthal Gauss--Seidel V-cycles and blind
    self-convergence auditing)
  - `ssbroyden_trainer.py` (shared loader via `pinndorama._ssbroyden.load_ssbroyden_api`
    for optional trainable-trunk polish stages)
  - `checkpoint.py` (atomic float64 `.npz` checkpoints with `allow_pickle=False`,
    UTF-8 JSON stored as `uint8` `metadata_json`, immutable physics/geometry/ansatz
    validation, and parent SHA-256 lineage)
  - `train.py`, `evaluate.py`, and `relative_l2_twopunctures.py`
- **Repository registration:**
  - Register `"punctures-3d-multipatch"` in
    `src/pinndorama/reproducibility/evaluate.py`.
  - Register the new solver root, public module imports, and evaluator name in
    `tests/test_publication_surface.py`.
  - Add unit and integration tests in `tests/test_punctures_3d_multipatch.py`,
    solver documentation in `docs/solvers/punctures_3d_multipatch.md`, and an
    explicit scientific contract entry in `AGENTS.md`.
- **CLI contracts:**
  - Training follows the repository convention:
    ```bash
    python -m pinndorama.solvers.punctures_3d_multipatch.train \
      --config CONFIG.toml --output-dir DIR \
      [--resume-checkpoint CHECKPOINT.npz]
    ```
    with only `--Nxx0`, `--Nxx1`, `--Nxx2`, `--seed`, `--adam-steps`, and
    `--ssbroyden-steps` permitted as CLI overrides (`--Nxx0` and `--Nxx1` scale
    ball and exterior radial/polar grids proportionally; `--Nxx2` scales the
    shared azimuthal sample count).
  - Evaluation (`pinndorama.solvers.punctures_3d_multipatch.evaluate` and
    `pinndorama.reproducibility.evaluate punctures-3d-multipatch`) accepts
    Cartesian `(x, y, z)` 3-column text files, `.npz` archives containing
    `x`, `y`, `z`, or 6-column `xx0 xx1 xx2 x y z` files for direct cross-solver
    comparisons.
- **Physics scope for v1 and Horizon II hooks:**
  - v1 solves the conformally flat ($\tilde{\gamma}_{ij} = \delta_{ij}$,
    $K = 0$) 3D Bowen--York two-puncture Hamiltonian constraint with punctures
    on the $z$-axis at $(0, 0, \pm z_{\mathrm{Punc}})$ and arbitrary 3D raw
    Bowen--York linear momenta $\mathbf{P}_0, \mathbf{P}_1$ and spins
    $\mathbf{S}_0, \mathbf{S}_1$ (distinguishing raw Bowen--York spin $S^i$
    explicitly from dimensionless spin $\chi^i$).
  - Each inner spherical chart carries an explicit inner radius
    $r_{\mathrm{in},\alpha} \ge 0$ (`0.0` for v1 punctures) and uses orthonormal
    real spherical harmonics $Y_{\ell m,\sigma}$ across all three patches so
    apparent-horizon excision shells ($r_{\mathrm{in},\alpha} = r_{\mathrm{AH},\alpha} > 0$)
    and vector spherical harmonics ($\mathbf{Y}_{\ell m}, \mathbf{\Psi}_{\ell m}, \mathbf{\Phi}_{\ell m}$)
    plug in directly for Horizon II coupled CTT/XCTS operators.

---

## 2. All-Spherical 3-Patch Geometry & Cell-Centered Collocation

### 2.1 Three `SinhSpherical` charts sharing $\phi$

Because both punctures lie on the $z$-axis at $\mathbf{x}_0 = (0, 0, +z_{\mathrm{Punc}})$
and $\mathbf{x}_1 = (0, 0, -z_{\mathrm{Punc}})$ ($z_{\mathrm{Punc}} = b > 0$),
all three spherical coordinate systems share the **exact same azimuthal angle**
$\phi = \operatorname{atan2}(y, x) \in (-\pi, \pi)$:

- **Ball $0$ ($\alpha = 0$, centered at $(0, 0, +b)$) and Ball $1$ ($\alpha = 1$, centered at $(0, 0, -b)$):**
  $$\mathbf{x} - \mathbf{x}_\alpha = (r_\alpha \sin\theta_\alpha \cos\phi,\; r_\alpha \sin\theta_\alpha \sin\phi,\; r_\alpha \cos\theta_\alpha),$$
  $$r_\alpha(s_\alpha) = r_{\mathrm{in},\alpha} + (R_{2,\alpha} - r_{\mathrm{in},\alpha}) \frac{\sinh(s_\alpha / \texttt{sinhw}_\alpha)}{\sinh(1 / \texttt{sinhw}_\alpha)}, \qquad s_\alpha \in [0, 1], \;\; \alpha \in \{0, 1\},$$
  satisfying $0 \le r_{\mathrm{in},\alpha} < R_{1,\alpha} < R_{2,\alpha}$ and
  the strict disjointness condition $R_{2,0} + R_{2,1} < 2 z_{\mathrm{Punc}}$.
- **Global Exterior ($\alpha = \mathrm{ext}$, centered at $(0, 0, 0)$):**
  $$\mathbf{x} = (r \sin\theta \cos\phi,\; r \sin\theta \sin\phi,\; r \cos\theta),$$
  $$r(s_{\mathrm{ext}}) = A_{\max} \frac{\sinh(s_{\mathrm{ext}} / \texttt{sinhw}_{\mathrm{ext}})}{\sinh(1 / \texttt{sinhw}_{\mathrm{ext}})}, \qquad s_{\mathrm{ext}} \in [0, 1].$$

### 2.2 Explicit TOML `[geometry]` sizing for equal and unequal masses

Every geometric scale lives explicitly in `[geometry]`:

- `zPunc`, `AMAX`, `sinhw_ext`,
- `r_in_0`, `R1_0`, `R2_0`, `sinhw_0`,
- `r_in_1`, `R1_1`, `R2_1`, `sinhw_1`.

Even for asymmetric mass ratios ($q = m_0 / m_1 \gg 1$), the recommended
configuration keeps large symmetric Partition-of-Unity transition radii
$[R_{1,\alpha}, R_{2,\alpha}] \approx [0.36\,z_{\mathrm{Punc}}, 0.74\,z_{\mathrm{Punc}}]$
(e.g., `[1.8, 3.7]` for `zPunc = 5.0`), while adapting `sinhw_0` and `sinhw_1`
to `bare_mass_0` and `bare_mass_1`. Keeping $[R_1, R_2]$ large prevents the
origin-centered exterior chart from approaching either puncture closely (keeping
exterior angular bandwidth moderate) and keeps the Partition-of-Unity windows
fixed in $b$-units for future parametric neural operators.

### 2.3 Cell-centered collocation grids

Each patch uses uniform cell centers in its native radial and polar coordinates:

$$s_{\alpha, i} = \frac{i + 0.5}{N_{s,\alpha}} \in (0, 1), \qquad \theta_{\alpha, j} = \frac{\pi (j + 0.5)}{N_{\theta,\alpha}} \in (0, \pi),$$

sharing a single uniform cell-centered azimuthal grid
$\phi_q = -\pi + 2\pi (q + 0.5) / N_\phi$ across all three patches. On the
Exterior 2D meridian grid $(r_i, \theta_j)$, points strictly inside the masked
inner cores ($r_0 < R_{1,0}$ or $r_1 < R_{1,1}$, where $\chi_{\mathrm{ext}} \equiv 0$,
$\nabla\chi_{\mathrm{ext}} \equiv \mathbf{0}$, and $\nabla^2\chi_{\mathrm{ext}} \equiv 0$)
are excluded from Exterior residual rows; points in the transition annuli
$R_{1,\alpha} \le r_\alpha \le R_{2,\alpha}$ are sampled by **both** Ball $\alpha$
and Exterior grids.

---

## 3. Closed-Form $C^6$ Partition of Unity & Singularity-Free Spherical Basis

### 3.1 Global ansatz and $C^6$ smoothstep

The solver preserves the mandatory smooth inverse-radius output transform
(`output_transform = "smooth_inverse_radius"`):

$$u(\mathbf{x}) = \frac{f(\mathbf{x})}{\sqrt{1 + r^2}}, \qquad f(\mathbf{x}) = \chi_0(r_0)\, f_0(r_0, \theta_0, \phi) + \chi_1(r_1)\, f_1(r_1, \theta_1, \phi) + \chi_{\mathrm{ext}}(\mathbf{x})\, f_{\mathrm{ext}}(r, \theta, \phi),$$

where $r = |\mathbf{x}|$ is the global spherical radius,
$\chi_{\mathrm{ext}}(\mathbf{x}) \equiv 1 - \chi_0(r_0) - \chi_1(r_1)$, and
each radial window uses the exact degree-13 $C^6$ polynomial smoothstep
($I_{1 - t}(7, 7)$) on
$t_\alpha = \operatorname{clip}\!\big((r_\alpha - R_{1,\alpha}) / (R_{2,\alpha} - R_{1,\alpha}),\, 0,\, 1\big)$:

$$\chi_\alpha(r_\alpha) = 1 - t_\alpha^7 \big(1716 - 9009 t_\alpha + 20020 t_\alpha^2 - 24024 t_\alpha^3 + 16380 t_\alpha^4 - 6006 t_\alpha^5 + 924 t_\alpha^6\big).$$

All derivatives $\chi_\alpha^{(k)}$ ($k = 1, \dots, 6$) vanish identically at
$r_\alpha = R_{1,\alpha}$ and $r_\alpha = R_{2,\alpha}$, guaranteeing
$u \in C^6(\mathbb{R}^3 \setminus \{\mathbf{x}_0, \mathbf{x}_1\})$ globally
with zero interface penalty losses and zero second-derivative kinks on
evolution grids. Factoring out the single global $(1 + r^2)^{-1/2}$ preserves
the exact cancellation-free asymptotic identity
$\nabla^2((1 + r^2)^{-1/2}) = -3 (1 + r^2)^{-5/2}$ out to $r = A_{\max}$.

### 3.2 Cancellation-free solid-harmonic spectral radial trunk

On every patch $\alpha \in \{0, 1, \mathrm{ext}\}$, smooth fields are expanded
in orthonormal real spherical harmonics
$Y_{\ell m,\sigma}(\theta_\alpha, \phi) = \tilde{P}_\ell^m(\cos\theta_\alpha)\, h_{m\sigma}(\phi)$
($0 \le m \le \ell \le L_\alpha$) multiplied by even solid-harmonic spectral
radial functions:

$$R_{n,\ell}^{(\alpha)}(r_\alpha) = \sigma_\alpha(r_\alpha)^\ell \, g_n(s_\alpha), \qquad \sigma_\alpha(r_\alpha) = \frac{r_\alpha}{\sqrt{r_\alpha^2 + R_{0,\alpha}^2}}, \qquad g_n(s_\alpha) = \cos\!\left(\frac{n \pi s_\alpha}{2}\right),$$

for $n = 0, \dots, N_{\mathrm{rad},\alpha}(\ell)$, plus an explicit subleading
far-field feature $g_{\mathrm{tail}}(r) = (1 + r^2)^{-1/2}$ on the Exterior
patch (spanning both $1/r$ and $1/r^2$ asymptotic falloff in $u_{\mathrm{ext}}$).
The basis $g_n(s_\alpha) = \cos(n\pi s_\alpha / 2)$ is identically $s_\alpha$-even
at $r_\alpha = 0$, imposes zero boundary-derivative constraints at $s_\alpha = 1$,
has $\mathcal{O}(1)$ conditioning on uniform cell-centered grids, and converges
exponentially without the pairwise collinearity saturation of shifted `tanh`
dictionaries.

Two algebraic identities eliminate every coordinate division by $r_\alpha$ or
$\sin\theta_\alpha$ across all three patches:

1. **Singularity-free spherical Laplacian at $r_\alpha \to 0$:**
   $$\Delta_\alpha\!\left(\sigma_\alpha^\ell g_n \, Y_{\ell m,\sigma}\right) = \sigma_\alpha^\ell \left[ g_n''(r_\alpha) + \frac{2\big(r_\alpha^2 + (\ell + 1) R_{0,\alpha}^2\big)}{r_\alpha^2 + R_{0,\alpha}^2} \left(\frac{g_n'(r_\alpha)}{r_\alpha}\right) - \frac{\ell(2\ell + 3) R_{0,\alpha}^2 + \ell(\ell + 1) r_\alpha^2}{(r_\alpha^2 + R_{0,\alpha}^2)^2} g_n(r_\alpha) \right] Y_{\ell m,\sigma},$$
   where $g_n'(r_\alpha) / r_\alpha = \big(g_n'(s_\alpha) / s_\alpha\big) \cdot \big(s_\alpha / (r_\alpha r_\alpha')\big)$
   is evaluated via `sinc` with zero $0/0$ loss near $s_\alpha = 0$.

2. **Singularity-free Partition-of-Unity annulus cross term along $\theta \in \{0, \pi\}$:**
   Inside Annulus $\alpha$ ($R_{1,\alpha} < r_\alpha < R_{2,\alpha}$, where
   $\mathbf{x}_\alpha = (0, 0, z_\alpha)$ with $z_0 = +b, z_1 = -b$ and
   $\mathbf{r}_\alpha \cdot \hat{\boldsymbol{\theta}} = +z_\alpha \sin\theta$),
   $$\nabla \chi_{\mathrm{ext}} \cdot \nabla f_{\mathrm{ext}} = -\chi_\alpha'(r_\alpha) \left[\frac{r - z_\alpha \cos\theta}{r_\alpha} \partial_r f_{\mathrm{ext}} + \frac{z_\alpha \sin\theta}{r_\alpha \, r} \partial_\theta f_{\mathrm{ext}}\right],$$
   where the product $\sin\theta \, \partial_\theta \tilde{P}_\ell^m(\cos\theta)$
   is evaluated directly by recurrence with zero $1 / \sin\theta$ division even
   on the polar axis.

### 3.3 TOML-configurable Bowen--York puncture-cusp enrichment

Near each puncture $\mathbf{x}_\alpha$ ($\alpha \in \{0, 1\}$), the Bowen--York
source $\frac{1}{8}\tilde{A}_{ij}\tilde{A}^{ij}\psi^{-7} = \mathcal{O}(r_\alpha^1)$
induces non-analytic terms $r_\alpha^3, r_\alpha^4, r_\alpha^4 \ln r_\alpha, \dots$
When `cusp_enrichment = true` (default enabled; configurable per stage in TOML
to permit clean ablations), Balls $0$ and $1$ augment low multipoles
($\ell \le \ell_{\mathrm{cusp}}$, e.g. $\ell_{\mathrm{cusp}} = 6$) with
$\{r_\alpha^n, r_\alpha^n \ln r_\alpha\} Y_{\ell m,\sigma}(\theta_\alpha, \phi)$
for $n \in \{3, 4, 5, 6, 7\}$, whose spherical Laplacians are exact and strictly
$\mathcal{O}(r_\alpha^1)$ or smoother at $r_\alpha \to 0$:

$$\Delta_\alpha\!\big(r_\alpha^n Y_{\ell m,\sigma}\big) = \big(n(n+1) - \ell(\ell+1)\big) r_\alpha^{n-2} Y_{\ell m,\sigma},$$

$$\Delta_\alpha\!\big(r_\alpha^n \ln r_\alpha \, Y_{\ell m,\sigma}\big) = \Big[\big(n(n+1) - \ell(\ell+1)\big) \ln r_\alpha + (2n + 1)\Big] r_\alpha^{n-2} Y_{\ell m,\sigma}.$$

---

## 4. Residual, Joint 3-Patch VarPro Solver, & Blind Self-Certification

- **Regularized divergence-form residual and outer Robin condition:**
  Each patch $\alpha \in \{0, 1, \mathrm{ext}\}$ minimizes the Jacobian-regularized
  Hamiltonian residual $J_\alpha R_H$ with
  $J_\alpha = r_\alpha^2 r_\alpha'(s_\alpha) \sin\theta_\alpha$ and
  volume-balanced spherical row weights (matching physical $\|R_H\|_{L_2(dV)}$
  inside the puncture balls and scale-invariant $\|J_{\mathrm{ext}} R_H / \sqrt{\sin\theta}\|_2$
  in the asymptotic exterior), paired with the scaled outer Robin condition
  $(1 + r)(r \partial_r u + u) = 0$ at $s_{\mathrm{ext}} = 1$.
- **Exact 5-angle azimuthal source decomposition:**
  Because all three patches share $\phi$, $\psi_{\mathrm{bg}}$ is
  $\phi$-independent on every patch's 2D meridian grid and
  $\tilde{A}_{ij}\tilde{A}^{ij}$ is an exact degree-2 trigonometric polynomial
  in $\phi$, precomputed to machine precision from 5 uniform azimuthal samples.
- **Joint 3-patch QR+SVD and symmetric azimuthal V-cycles:**
  For each azimuthal wavenumber $m \in \{0, \dots, M_\phi\}$, the solver stacks
  meridian rows `[Ball_0; Ball_1; Exterior; Outer_Robin]` and columns
  `[Basis_0^(m), Basis_1^(m), Basis_ext^(m)]` (~1,500--2,200 total columns per
  mode $m$) into a single column-equilibrated, row-blocked Householder QR+SVD
  (`mode="r"`), eliminating Schwarz interface iteration lag across $[R_1, R_2]$
  while keeping peak memory `< 1 GB`. Stages sweep azimuthal wavenumbers in
  symmetric Gauss--Seidel V-cycles (`0 -> 2 -> 4 ... -> 4 -> 2 -> 0`, plus the
  odd V-cycle `1 -> 3 ... -> 1`, and targeted low-$m$ `{0, 2, 4}` Newton polish
  sweeps) so nonlinear $(\psi_{\mathrm{bg}} + u)^{-7}$ and $m = 0 \leftrightarrow m = 2$
  feedback converges fully, accepted against both the training grid and a
  disjoint 3D midpoint holdout (`anti_alias_guard = true`).
- **Blind equation-only self-certification:**
  Every stage records off-grid 3D $J_\alpha R_H$ per patch and inside
  `r < 15M`, outer Robin residual, polar-axis and $C^1$ azimuthal regularity
  checks, and consecutive-stage volume-weighted self-convergence
  $\|u^{(s)} - u^{(s-1)}\|_{L_2,\mathrm{rel}}$ on `r < 15M`, `r < 50M`, and the
  full domain. No reference solver is ever accessed during training.

---

## 5. Checked-In Benchmark Configurations & Post-Hoc Acceptance Criteria

Two checked-in TOML configurations under `configs/punctures_3d_multipatch/`
validate v1, with all reference comparisons performed strictly post-hoc after
blind training completes:

1. **`configs/punctures_3d_multipatch/MP01_gw150914_3d.toml` (GW150914 head-to-head):**
   - Identical physical parameters to `C04.toml` and `C06_multistage_3d.toml`.
   - Runtime target: **`<= 5 min`** on Apple M2 CPU.
   - Post-hoc accuracy target against **`TwoPunctures 72×72×32`** (reporting
     `48×48×24` and `60×60×28` alongside it to verify spectral reference
     convergence below `10^-12`):
     - **`rel_L2(r < 15M) < 1.0e-10`**
     - **Full-domain `rel_L2(r < 1.1e6M) < 1.0e-8`**
2. **`configs/punctures_3d_multipatch/MP02_q6_precessing_3d.toml` (Asymmetric $q = 6$ precessing BBH):**
   - Unequal bare masses ($m_0 / m_1 = 6$) with 3D orbital momenta and misaligned
     spins, using symmetric `[R1, R2]` and mass-adapted `sinhw_0` vs `sinhw_1`.
   - Blind-trained and benchmarked post-hoc against converged 3D `TwoPunctures`
     to verify asymmetric mass-ratio performance.
