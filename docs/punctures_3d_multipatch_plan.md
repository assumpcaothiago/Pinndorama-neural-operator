# Design Specification: 3-Patch All-Spherical 3D Puncture Solver (`punctures_3d_multipatch`)

This specification documents the revised mathematical, algorithmic, and
repository-interface design for a fifth Pinndorama solver package,
`src/pinndorama/solvers/punctures_3d_multipatch/`, which solves the
three-dimensional conformally flat binary-puncture Hamiltonian constraint on
three overlapping `SinhSpherical` charts combined through a closed-form $C^6$
Partition of Unity. It incorporates the conditioning, boundary-reflection,
cusp-resonance, memory-streaming, and reference-precision refinements identified
in `docs/punctures_3d_multipatch_feasibility.md`.

The solver is designed both to push single-configuration 3D accuracy past the
native `SinhSymTP` puncture-cone floor and to serve as the unified all-spherical
spatial-trunk foundation for the Horizon I and Horizon II 3D neural operators
described in `docs/neural_operators_3d_roadmap.md`. All accuracy, peak-RSS, and
wall-clock targets in Section 5 are **empirical acceptance gates** to be
measured and substantiated before promotion, not assumptions.

---

## 1. Scope & First-Class Repository Integration

- **Dedicated solver package:** `src/pinndorama/solvers/punctures_3d_multipatch/`,
  preserving `src/pinndorama/solvers/punctures_3d/` and its native `SinhSymTP`
  publication contract untouched. Planned package modules:
  - `config.py` (strict TOML schema, invariant validation, single source of
    truth for `zPunc`, and proportional CLI resolution rounding)
  - `coordinates.py` (three `SinhSpherical` charts, shared azimuthal grid, and
    cell-centered patch sampling)
  - `operator.py` (algebraically singularity-free spherical Laplacian, $C^6$
    Partition-of-Unity product-rule operators, outer Robin operator, locally
    factored near-puncture source evaluation, and exact 5-angle azimuthal
    Fourier Bowen--York source decomposition)
  - `model.py` (orthonormal real spherical harmonics $Y_{\ell m,\sigma}$,
    solid-harmonic even-Legendre radial trunk $\sigma_\alpha^\ell \sqrt{4n+1}\,P_{2n}(s_\alpha)$,
    and TOML-configurable Bowen--York polynomial cusp enrichment)
  - `multistage.py` (joint 3-patch two-pass/block-streamed incremental
    Householder QR+SVD Variable Projection, exact $2\times 2$ `(cos, sin)`
    azimuthal Newton projection, symmetric azimuthal Gauss--Seidel V-cycles, and
    three-grid blind self-certification)
  - `ssbroyden_trainer.py` (shared loader via
    `pinndorama._ssbroyden.load_ssbroyden_api`, scoped strictly to small
    trainable-trunk parameter subsets when optional nonlinear trunk polish is
    enabled)
  - `checkpoint.py` (atomic float64 `.npz` checkpoints with `allow_pickle=False`,
    UTF-8 JSON stored as `uint8` `metadata_json`, recording effective geometry,
    harmonic phase/ordering, radial scales $R_{0,\alpha}$, cusp selections,
    exterior tail channels, `outer_robin_mode`, coefficient layout,
    completed-stage descriptors, immutable validation, and parent SHA-256
    lineage)
  - `train.py`, `evaluate.py`, and `relative_l2_twopunctures.py`
- **Repository registration:**
  - Register `"punctures-3d-multipatch"` in
    `src/pinndorama/reproducibility/evaluate.py`.
  - Register the new solver root, public module imports, and evaluator name in
    `tests/test_publication_surface.py`.
  - Add unit and integration tests in `tests/test_punctures_3d_multipatch.py`,
    solver documentation in `docs/solvers/punctures_3d_multipatch.md`, and a
    scoped scientific contract entry in `AGENTS.md` covering the spherical
    charts, optimizer, and checkpoint rules of the fifth package.
- **CLI contracts:**
  - Training follows the repository convention:
    ```bash
    python -m pinndorama.solvers.punctures_3d_multipatch.train \
      --config CONFIG.toml --output-dir DIR \
      [--resume-checkpoint CHECKPOINT.npz]
    ```
    with only `--Nxx0`, `--Nxx1`, `--Nxx2`, `--seed`, `--adam-steps`, and
    `--ssbroyden-steps` permitted as CLI overrides (`--Nxx0` and `--Nxx1` scale
    ball and exterior radial/polar grids proportionally with explicit rounding
    preserving minimum angular/radial Nyquist margins; `--Nxx2` scales the
    shared azimuthal sample count and must exceed $2 m_{\max}$).
  - Evaluation (`pinndorama.solvers.punctures_3d_multipatch.evaluate` and
    `pinndorama.reproducibility.evaluate punctures-3d-multipatch`) accepts
    Cartesian `(x, y, z)` 3-column text files, `.npz` archives containing
    `x`, `y`, `z`, or 6-column `xx0 xx1 xx2 x y z` tables (explicitly selecting
    Cartesian columns and preserving row order, tested with deliberately
    distinct native vs. Cartesian triples).
  - `TwoPunctures` comparison uses a physics-only reference-metadata adapter for
    `punctures_3d_multipatch` TOMLs (verifying the existing axis rotation at
    identical physical points with misaligned spins while preserving row order),
    keeping existing `SinhSymTP` geometry checks untouched for native
    `punctures_3d` comparisons and keeping the canonical 9-point reader for
    NRPy comparisons.
- **Physics scope for v1 and Horizon II separation:**
  - v1 solves the conformally flat ($\tilde{\gamma}_{ij} = \delta_{ij}$,
    $K = 0$) 3D Bowen--York two-puncture Hamiltonian constraint with punctures
    on the $z$-axis at $(0, 0, \pm z_{\mathrm{Punc}})$ and arbitrary 3D raw
    Bowen--York linear momenta $\mathbf{P}_0, \mathbf{P}_1$ and spins
    $\mathbf{S}_0, \mathbf{S}_1$ (never conflating raw Bowen--York spin $S^i$
    with dimensionless spin $\chi^i$).
  - Inner ball radii are fixed at $r_{\mathrm{in},\alpha} = 0.0$ for v1
    punctures. Apparent-horizon excision shells ($r_{\mathrm{in},\alpha} > 0$)
    and coupled CTT/XCTS vector equations require dedicated inner boundary
    conditions, field representations, and validation and are separate
    feasibility milestones beyond v1.

---

## 2. All-Spherical 3-Patch Geometry & Cell-Centered Collocation

### 2.1 Three `SinhSpherical` charts sharing $\phi$

With both punctures on the $z$-axis at $\mathbf{x}_0 = (0, 0, +z_{\mathrm{Punc}})$
and $\mathbf{x}_1 = (0, 0, -z_{\mathrm{Punc}})$ (`zPunc = b > 0`, defined once
in `[physics].zPunc` as the single source of truth), all three spherical charts
share the **exact same azimuthal angle** $\phi = \operatorname{atan2}(y, x) \in (-\pi, \pi)$:

- **Ball $0$ ($\alpha = 0$, centered at $(0, 0, +b)$) and Ball $1$ ($\alpha = 1$, centered at $(0, 0, -b)$):**
  $$\mathbf{x} - \mathbf{x}_\alpha = (r_\alpha \sin\theta_\alpha \cos\phi,\; r_\alpha \sin\theta_\alpha \sin\phi,\; r_\alpha \cos\theta_\alpha),$$
  $$r_\alpha(s_\alpha) = R_{2,\alpha} \frac{\sinh(s_\alpha / \texttt{sinhw}_\alpha)}{\sinh(1 / \texttt{sinhw}_\alpha)}, \qquad s_\alpha \in [0, 1], \;\; \alpha \in \{0, 1\}.$$
- **Global Exterior ($\alpha = \mathrm{ext}$, centered at $(0, 0, 0)$):**
  $$\mathbf{x} = (r \sin\theta \cos\phi,\; r \sin\theta \sin\phi,\; r \cos\theta),$$
  $$r(s_{\mathrm{ext}}) = A_{\max} \frac{\sinh(s_{\mathrm{ext}} / \texttt{sinhw}_{\mathrm{ext}})}{\sinh(1 / \texttt{sinhw}_{\mathrm{ext}})}, \qquad s_{\mathrm{ext}} \in [0, 1].$$

### 2.2 Explicit TOML `[geometry]` invariants

Every geometric scale lives explicitly in `[geometry]`:

- `AMAX`, `sinhw_ext`, `R0_ext`,
- `R1_0`, `R2_0`, `sinhw_0`, `R0_0`,
- `R1_1`, `R2_1`, `sinhw_1`, `R0_1`,

validated strictly before training:

- `sinhw_0 > 0`, `sinhw_1 > 0`, `sinhw_ext > 0`, `R0_0 > 0`, `R0_1 > 0`, `R0_ext > 0`,
- `0 < R1_0 < R2_0` and `0 < R1_1 < R2_1` (with `r_in_0 = r_in_1 = 0.0` fixed in v1),
- disjoint ball supports: $R_{2,0} + R_{2,1} < 2 z_{\mathrm{Punc}}$,
- exterior-only outer boundary: $z_{\mathrm{Punc}} + \max(R_{2,0}, R_{2,1}) < A_{\max}$
  so outer Robin rows lie strictly where $\chi_{\mathrm{ext}} \equiv 1$.

Even for asymmetric mass ratios ($q = m_0 / m_1 \gg 1$), the recommended
configuration keeps large symmetric Partition-of-Unity transition radii
$[R_{1,\alpha}, R_{2,\alpha}] \approx [0.36\,z_{\mathrm{Punc}}, 0.74\,z_{\mathrm{Punc}}]$
(e.g. `[1.8, 3.7]` for `zPunc = 5.0`), while adapting `sinhw_0` and `sinhw_1`
to `bare_mass_0` and `bare_mass_1` so `u_ext` stays smooth and Partition-of-Unity
windows remain static across mass ratios.

### 2.3 Cell-centered collocation grids

Each patch uses uniform cell centers in its native radial and polar coordinates:

$$s_{\alpha, i} = \frac{i + 0.5}{N_{s,\alpha}} \in (0, 1), \qquad \theta_{\alpha, j} = \frac{\pi (j + 0.5)}{N_{\theta,\alpha}} \in (0, \pi),$$

sharing a single uniform cell-centered azimuthal grid
$\phi_q = -\pi + 2\pi (q + 0.5) / N_\phi$ across all three patches. On the
Exterior 2D meridian grid $(r_i, \theta_j)$, points strictly inside the masked
inner cores ($r_0 < R_{1,0}$ or $r_1 < R_{1,1}$, where $\chi_{\mathrm{ext}} \equiv 0$)
are skipped before forming any local intermediates; points in the transition
annuli $R_{1,\alpha} \le r_\alpha \le R_{2,\alpha}$ are sampled by both Ball
$\alpha$ and Exterior grids with partition quadrature weights summing to one
(Section 4.1).

---

## 3. Closed-Form $C^6$ Partition of Unity & Singularity-Free Spherical Basis

### 3.1 Blended physical field and cancellation-free $C^6$ smoothstep

The solver preserves the smooth inverse-radius output transform
(`output_transform = "smooth_inverse_radius"`):

$$u(\mathbf{x}) = w(r)\, F(\mathbf{x}), \qquad w(r) = (1 + r^2)^{-1/2}, \qquad F(\mathbf{x}) = \chi_0(r_0)\, f_0 + \chi_1(r_1)\, f_1 + \chi_{\mathrm{ext}}(\mathbf{x})\, f_{\mathrm{ext}},$$

where $r = |\mathbf{x}|$ is the global spherical radius and
$\chi_{\mathrm{ext}}(\mathbf{x}) \equiv 1 - \chi_0(r_0) - \chi_1(r_1)$. The
Laplacian of the blended physical field is assembled explicitly as

$$\Delta u = w\,\Delta F + 2\,\nabla w \cdot \nabla F + F\,\Delta w, \qquad \Delta w = -3(1 + r^2)^{-5/2},$$

$$\Delta F = \sum_{\alpha \in \{0, 1, \mathrm{ext}\}} \Big(\chi_\alpha\,\Delta f_\alpha + 2\,\nabla \chi_\alpha \cdot \nabla f_\alpha + f_\alpha\,\Delta \chi_\alpha\Big),$$

accounting explicitly for the translated radial directions between $\hat{\mathbf{r}}_\alpha$
and $\hat{\mathbf{r}}$ inside Balls $0$ and $1$ and both transition annuli.

On $t_\alpha = (r_\alpha - R_{1,\alpha}) / (R_{2,\alpha} - R_{1,\alpha}) \in (0, 1)$,
the degree-13 $C^6$ smoothstep $I_{1 - t}(7, 7)$ and its complement
$1 - \chi_\alpha$ are evaluated **directly from the nearer endpoint** using the
exact symmetry $\chi_\alpha(t) = S_6(1 - t)$, $1 - \chi_\alpha(t) = S_6(t)$
with

$$S_6(t) = t^7 \big(1716 - 9009 t + 20020 t^2 - 24024 t^3 + 16380 t^4 - 6006 t^5 + 924 t^6\big),$$

and exact constant branches (`0.0` or `1.0` with zero derivatives) outside
$t_\alpha \in (0, 1)$. Evaluating $1 - \chi_\alpha$ directly as $S_6(t_\alpha)$
near $t_\alpha \to 0$ eliminates float64 cancellation in $\chi_{\mathrm{ext}}$
at the inner annulus edge, while evaluating $\chi_\alpha = S_6(1 - t_\alpha)$
directly near $t_\alpha \to 1$ eliminates cancellation at the outer annulus
edge. Inactive charts are skipped before computing singular intermediates.

### 3.2 Well-conditioned even-Legendre solid-harmonic radial trunk

Because restricting the half-frequency cosine family $\cos(n\pi s/2)$ to
$s \in [0, 1]$ is a half-range Fourier extension whose float64 value-matrix
condition number reaches $\kappa_2 = 8.31\times 10^{14}$ by $n_{\max} = 20$,
each spherical patch uses the **even Legendre radial basis** orthonormal for
uniform $ds$ on $[0, 1]$:

$$R_{n,\ell}^{(\alpha)}(r_\alpha) = \sigma_\alpha(r_\alpha)^\ell \, g_n(s_\alpha), \qquad \sigma_\alpha(r_\alpha) = \frac{r_\alpha}{\sqrt{r_\alpha^2 + R_{0,\alpha}^2}}, \qquad g_n(s_\alpha) = \sqrt{4n + 1}\, P_{2n}(s_\alpha),$$

for $n = 0, \dots, N_{\mathrm{rad},\alpha}(\ell)$, multiplying orthonormal real
spherical harmonics $Y_{\ell m,\sigma}(\theta_\alpha, \phi) = \tilde{P}_\ell^m(\cos\theta_\alpha)\, h_{m\sigma}(\phi)$,
plus an explicit subleading far-field decay feature $g_{\mathrm{tail}}(r) = (1 + r^2)^{-1/2}$
on the Exterior patch. When `ext_mp_n_rad > 0` and `ext_mp_l_max >= m`, the
Exterior patch additionally includes puncture-centered inverse-radius multipoles
active strictly on $\mathrm{supp}(\chi_{\mathrm{ext}})$ ($r_\alpha \ge R_{1,\alpha}$,
where $t_\alpha \equiv R_{1,\alpha} / r_\alpha \in (0, 1]$ is $C^\infty$ and bounded):
$$\chi_{\mathrm{ext}}(\mathbf{x})\, t_\alpha^{\ell+1} \sqrt{2k+1}\, P_k(2 t_\alpha - 1)\, Y_{\ell m,\sigma}(\theta_\alpha, \phi), \qquad \alpha \in \{0, 1\},$$
whose exact Laplacian $\Delta(t_\alpha^{\ell+1} g(t_\alpha) Y_{\ell m}) = (t_\alpha^{\ell+3}/R_{1,\alpha}^2)[t_\alpha^2 g'' + 2(\ell+1)t_\alpha g'] Y_{\ell m}$
eliminates the single-center $r = z_{\mathrm{Punc}}$ complex-plane bottleneck at
$A_{\max} = 10^6$ while preserving exact azimuthal $m$-decoupling, the bounded
$u = \mathrm{raw}/\sqrt{1+r^2}$ output transform, and exact harmonic annihilation
under `"multipole_consistent"` outer Robin. On 256 uniform cell centers, $g_n(s) = \sqrt{4n+1}\,P_{2n}(s)$
is identically $s$-even at $r = 0$, unconstrained in value and slope at $s = 1$
($P_{2n}'(1) = n(2n+1) \ne 0$), and achieves value-matrix condition number
$\kappa_2 = 1.33$ at $n_{\max} = 20$ and $\kappa_2 = 2.99$ at $n_{\max} = 28$.
Final radial degrees, cell counts, and SVD truncation cutoffs are selected from
the equilibrated singular spectrum and out-of-sample value and Laplacian errors
of the actual weighted PDE+Robin operator.

Two algebraic identities eliminate coordinate divisions by $r_\alpha$ and
$\sin\theta_\alpha$:

1. **Singularity-free spherical Laplacian at $r_\alpha \to 0$:**
   $$\Delta_\alpha\!\left(\sigma_\alpha^\ell g_n \, Y_{\ell m,\sigma}\right) = \sigma_\alpha^\ell \left[ g_n''(r_\alpha) + \frac{2\big(r_\alpha^2 + (\ell + 1) R_{0,\alpha}^2\big)}{r_\alpha^2 + R_{0,\alpha}^2} \left(\frac{g_n'(r_\alpha)}{r_\alpha}\right) - \frac{\ell(2\ell + 3) R_{0,\alpha}^2 + \ell(\ell + 1) r_\alpha^2}{(r_\alpha^2 + R_{0,\alpha}^2)^2} g_n(r_\alpha) \right] Y_{\ell m,\sigma},$$
   where $g_n'(r_\alpha) / r_\alpha$ is evaluated smoothly via the exact
   polynomial quotient $g_n'(s_\alpha) / s_\alpha$ (finite at $s_\alpha = 0$)
   multiplied by $s_\alpha / (r_\alpha r_\alpha')$. Writing any patch map as
   $r(s) = L \sinh(s / h) / \sinh(1 / h)$ (with $L = R_{2,\alpha}$ on a ball
   and $L = A_{\max}$ on Exterior), $r(s) = r'(0)\,s + \mathcal{O}(s^3)$ gives
   the exact finite center limit
   $$\lim_{s \to 0} \frac{s}{r(s)\, r'(s)} = \frac{1}{r'(0)^2} = \left[\frac{h \sinh(1 / h)}{L}\right]^2,$$
   verified directly by $\Delta[g_n Y_{00}](0) = 3\,\partial_s^2 g_n(0)\,Y_{00} / r'(0)^2$.

2. **Singularity-free Partition-of-Unity annulus cross term along $\theta \in \{0, \pi\}$ and at $r = 0$:**
   Inside Annulus $\alpha$ ($R_{1,\alpha} < r_\alpha < R_{2,\alpha}$, where
   $z_0 = +b, z_1 = -b$ and $\mathbf{r}_\alpha \cdot \hat{\boldsymbol{\theta}} = +z_\alpha \sin\theta$),
   $$\nabla \chi_{\mathrm{ext}} \cdot \nabla f_{\mathrm{ext}} = -\chi_\alpha'(r_\alpha) \left[\frac{r - z_\alpha \cos\theta}{r_\alpha} \partial_r f_{\mathrm{ext}} + \frac{z_\alpha \sin\theta}{r_\alpha \, r} \partial_\theta f_{\mathrm{ext}}\right],$$
   where $\sin\theta\,\partial_\theta \tilde{P}_\ell^m(\cos\theta)$ is evaluated
   by recurrence with zero $1 / \sin\theta$ division along the $z$-axis. For
   allowed asymmetric geometries with $R_{1,\alpha} < z_{\mathrm{Punc}} < R_{2,\alpha}$,
   Annulus $\alpha$ contains the global origin $r = 0$; near $r = 0$, the
   exterior gradient $\nabla f_{\mathrm{ext}}$ is evaluated via the smooth
   Cartesian solid-harmonic gradient (factoring one power of $r$ analytically
   out of $\sigma_{\mathrm{ext}}(r)^\ell$ for $\ell \ge 1$) rather than
   dividing by $r$, and verified by approaching $r = 0$ from multiple directions.

### 3.3 Source-consistent polynomial puncture-cusp enrichment and local source factoring

For positive bare mass $m_\alpha > 0$, the leading local Bowen--York
self-contractions in $\frac{1}{8}\tilde{A}_{ij}\tilde{A}^{ij}\psi^{-7}$
(spin-squared, spin--momentum, and momentum-squared) have radial orders
$k = 1, 2, 3$ and spherical-harmonic degrees $\ell \in \{0, 2\}$, $\{1\}$, and
$\{0, 2\}$, respectively (noting $(\mathbf{S}\times\hat{\mathbf{n}})\cdot\hat{\mathbf{n}} \equiv 0$
collapses the $k = 2$ spin--momentum cross term to $\ell = 1$). Because
$\ell \ne k + 2$ for all three leading orders, each admits a pure power-law
particular solution without a logarithmic resonance. Higher-order companion
multipoles and nonlinear $(\psi_{\mathrm{bg}} + u)^{-7}$ couplings are not
claimed to be logarithm-free to all orders a priori; polynomial-only enrichment
is adopted for v1 and verified empirically through the retained source
expansion and shrinking-shell cusp-on vs. cusp-off comparisons:

- **No $\ln r_\alpha$ cusp functions are included in v1** (in particular,
  $\Delta(r_\alpha^3 \ln r_\alpha\, Y_{\ell m})$ would spuriously inject
  $r_\alpha \ln r_\alpha$ residuals for $\ell \ne 3$).
- When `cusp_enrichment = true` (configurable per stage in TOML to enable clean
  cusp-on vs. cusp-off ablations on shrinking shells for pure-spin,
  pure-momentum, and mixed data), Balls $0$ and $1$ augment low multipoles
  ($\ell \le \ell_{\mathrm{cusp}}$) with either `"polynomial"` dimensionless
  opposite-parity powers
  $$\left(\frac{r_\alpha}{R_{0,\alpha}}\right)^n Y_{\ell m,\sigma}(\theta_\alpha, \phi), \qquad n = \ell + 1 + 2j \ge 3, \quad n \le n_{\mathrm{cusp,max}},$$
  whose exact closed-form Laplacian is
  $$\Delta_\alpha\!\left[\left(\frac{r_\alpha}{R_{0,\alpha}}\right)^n Y_{\ell m,\sigma}\right] = \frac{n(n+1) - \ell(\ell+1)}{R_{0,\alpha}^2} \left(\frac{r_\alpha}{R_{0,\alpha}}\right)^{n-2} Y_{\ell m,\sigma},$$
  or `"spectral"` bounded odd-parity functions
  $$\sigma_\alpha(r_\alpha)^\ell s_\alpha^{p(\ell)} g_n(s_\alpha) Y_{\ell m,\sigma}(\theta_\alpha, \phi), \qquad p(\ell) = \begin{cases} 3 & \ell \le 1, \\ 1 & \ell \ge 2, \end{cases}$$
  which preserve $C^2$ regularity at $r_\alpha = 0$ ($\mathcal{O}(r_\alpha^3)$ for $\ell = 0$, $\mathcal{O}(r_\alpha^4)$ for $\ell = 1$, $\mathcal{O}(r_\alpha^{\ell+1})$ for $\ell \ge 2$) and converge spectrally across the $(m_\alpha/2 + r_\alpha)^{-7}$ horizon scale without high-degree monomial growth.
- **Pre-contraction bounded source factoring near punctures:** Near puncture
  $\alpha$ (with companion $\beta = 1 - \alpha$), form the bounded **total**
  two-puncture tensor
  $$\hat{A}_{ij}^{[\alpha]} \equiv r_\alpha^3 \big(\tilde{A}_{ij}^{(0)} + \tilde{A}_{ij}^{(1)}\big) = \big(r_\alpha^3 \tilde{A}_{ij}^{(\alpha)}\big) + r_\alpha^3 \tilde{A}_{ij}^{(\beta)}$$
  and bounded conformal factor $\hat{\psi}_\alpha \equiv r_\alpha \psi$
  **directly before** tensor contraction and exponentiation,
  $$\frac{1}{8}\tilde{A}_{ij}\tilde{A}^{ij} \psi^{-7} = \frac{1}{8}\big(\hat{A}_{ij}^{[\alpha]} \hat{A}^{[\alpha]ij}\big) \frac{r_\alpha}{\hat{\psi}_\alpha^7},$$
  so the regular companion contribution and cross term survive while every
  intermediate remains $\mathcal{O}(1)$ down to $r_\alpha \to 0$ without
  forming $r_\alpha^{-6}$ or $r_\alpha^7$ intermediates. Verify this factored
  source against the pinned NRPy Bowen--York source at asymmetric, off-axis
  points.

---

## 4. Residual Measure, Streaming Joint VarPro Solver, & Three-Grid Certification

### 4.1 Chart-independent overlap residual integral and outer Robin options

Each patch $\alpha \in \{0, 1, \mathrm{ext}\}$ evaluates the divergence-form
Jacobian-regularized residual $J_\alpha R_H$ with
$J_\alpha = r_\alpha^2 r_\alpha'(s_\alpha) \sin\theta_\alpha$. To make the
interior objective strictly independent of chart coordinates across shared
overlap annuli and invariant under independent patch-grid refinement, define
one **single chart-independent physical volume integral** first:

$$\mathcal{J}_{\mathrm{int}}[u] = \int_{\mathbb{R}^3} q(\mathbf{x})\, R_H(\mathbf{x})^2\, dV,$$

using a single scalar weight $q(\mathbf{x}) > 0$ evaluated identically on every
chart. With native cell volume $\Delta\xi_\alpha = \Delta s_\alpha\,\Delta\theta_\alpha\,\Delta\phi$
($dV = J_\alpha\,d\xi_\alpha$) and smooth spatial coverage weights
$p_\alpha(\mathbf{x}) = \chi_\alpha(\mathbf{x})$ summing to
$\sum_\alpha p_\alpha(\mathbf{x}) \equiv 1$ everywhere, the **squared**
multiplier on each $J_\alpha R_H$ residual row is

$$W_{\alpha, ijq}^2 = \frac{p_\alpha(\mathbf{x}_{ijq})\, q(\mathbf{x}_{ijq})\, \Delta\xi_\alpha}{J_{\alpha, ij}}.$$

Specifically, $q(\mathbf{x}) \equiv 1$ throughout both ball supports
($r_\alpha \le R_{2,\alpha}$, including both overlap annuli so overlapping
charts share identical physical weight), and strictly outside
$r > z_{\mathrm{Punc}} + \max(R_{2,0}, R_{2,1})$ (where $p_{\mathrm{ext}} \equiv 1$),
$q(r)$ transitions smoothly from $1$ to $r^2 r'_{\mathrm{ext}}(s_{\mathrm{ext}})$
using a radial transition schedule fixed explicitly in TOML (so independent
runs and resumed continuations measure the exact same objective), recovering
the scale-invariant far-field weighting $(J_{\mathrm{ext}} R_H)^2 \Delta\xi_{\mathrm{ext}} / \sin\theta$
with an explicit relative outer Robin weight in TOML. This discrete quadrature
is verified by refining each patch independently on an analytic integrand
spanning an overlap annulus.

**Outer boundary condition and boundary-vs.-chart ablations:**
On a finite sphere $r = A_{\max}$, first-order monopole Robin
$(r\partial_r + 1) u = 0$ is exact for $C/r$ but leaves a dipole defect
$-D\cos\theta / A_{\max}^2$, generating a regular interior harmonic reflection
$\delta u = D r \cos\theta / (2 A_{\max}^3)$ whose whole-ball relative $L_2$
norm scales as
$$\|\delta u\|_{L_2(B_{A_{\max}})} / \|u\|_{L_2(B_{A_{\max}})} = \frac{1}{2\sqrt{15}}\,\frac{|D/C|}{A_{\max}}$$
(with case-dependent ratio $D/C$). `punctures_3d_multipatch` supports a
TOML-configured `outer_robin_mode`:

- `"monopole_first_order"`: imposes the publication scaled Robin operator
  $(1 + r)(r\partial_r + 1) u(A_{\max}) = 0$ (required for strict head-to-head
  comparison against `C04`/`C06`);
- `"multipole_consistent"`: imposes $(1 + r)(r\partial_r + \ell + 1) u_{\ell m}(A_{\max}) = 0$
  on each exterior spherical harmonic $\ell$, which is exact for decaying
  source-free harmonics $r^{-(\ell+1)} Y_{\ell m}$ (noting the nonlinear
  Bowen--York source still extends beyond any finite $A_{\max}$).

To separate interior chart improvements from outer boundary-operator changes,
head-to-head `MP01` results report **both** `"monopole_first_order"` and
`"multipole_consistent"` at identical `AMAX`, physics, basis, and sampling,
keeping separate checkpoint families for the two boundary conditions, plus
`AMAX` sensitivity runs at preserved inner spacing on the common physical
aperture, tagging the boundary mode in every reported error table.

### 4.2 Streaming joint 3-patch QR+SVD and exact $2\times 2$ `(cos, sin)` Newton block

- **Exact 5-angle source check & azimuthal anti-aliasing:**
  The 5-angle Fourier decomposition of $\tilde{A}_{ij}\tilde{A}^{ij}$ is
  verified pointwise against the pinned NRPy Bowen--York source at common
  Cartesian points for arbitrary misaligned spins and momenta. Because
  $(\psi_{\mathrm{bg}} + u)^{-7}$ generates higher harmonics, `Nxx2` must
  exceed $2 m_{\max}$ with sufficient margin, verified by refining and
  phase-shifting the $\phi$ grid.
- **Two-pass / block-streamed incremental QR (avoiding multi-GB dense allocation):**
  Rather than materializing a full dense `N_rows x N_cols` Jacobian plus a
  second augmented copy (`1.056 GB` per matrix at `60,000 x 2,200`), each mode
  solve:
  1. Accumulates exact column $\ell_2$ norms across patch row chunks in a first
     pass, then
  2. Streams weighted, column-equilibrated row chunks `[J_block, rhs_block]` into
     incremental upper-triangular Householder QR (`mode="r"`) reductions so only
     `O(chunk_rows * n_cols)` and `(n_cols x n_cols)` triangular buffers (plus
     SVD workspace and step-acceptance fields) reside in memory, verified
     against dense QR+SVD on a small rank-deficient fixture.
- **Exact coupled $2\times 2$ `(cos m phi, sin m phi)` projected Newton block:**
  For $m > 0$, the projected Newton derivative
  $\partial N / \partial u = -7 \tilde{A}^2 (\psi_{\mathrm{bg}} + u)^{-8} / 8$
  has distinct `cos(m phi)` and `sin(m phi)` diagonals (`mean + 0.5 c_{2m}` vs.
  `mean - 0.5 c_{2m}`) and an off-diagonal coupling proportional to `0.5 s_{2m}`
  for misaligned spins/momenta (e.g. `MP02`). Resource and FLOP budgets
  explicitly count **both** sets of real coefficients ($2 N_{\mathrm{cols},m}$
  coupled columns and $2 N_{\mathrm{rows},m}$ projected rows) for $m > 0$.
  A Jacobian-vector product of this coupled block is verified against a
  full-grid directional derivative with a nonzero $\sin(2m\phi)$ cross term.
  Damped updates are accepted only when the full nonlinear 3D residual improves
  and sampled $\psi_{\mathrm{bg}} + u > 0$ holds on both training and guard
  grids (with the sampled minimum of $\psi$ reported on the frozen final audit
  grid).
- **Symmetric azimuthal Gauss--Seidel V-cycles:**
  Sweeps run in symmetric V-cycle order (`0 -> 2 -> 4 ... -> 4 -> 2 -> 0` and
  odd `1 -> 3 ... -> 1`), verifying odd-mode convergence before restricting any
  late-stage polish passes to even modes. Optional `SSBroyden` polish is scoped
  explicitly to small trainable-trunk parameter sets (budgeting the dense
  inverse-Hessian state and including it in measured cold runtime and peak RSS
  if needed to meet the accuracy gate).

### 4.3 Three-grid blind self-certification discipline

Because a shifted midpoint grid that accepts or rejects steps participates in
fitting, blind certification uses **three distinct grids**:

1. **Training grid** (cell centers on all three patches),
2. **Step-acceptance holdout grid** (half-cell shifted 3D midpoint grid used by
   `anti_alias_guard = true`), and
3. **Independent final blind audit grid** (disjoint off-grid resolution kept
   completely unused until truncation, damping, and stage choices are frozen),
   reporting per-patch and per-region (`core_0`, `core_1`, `annulus_0`,
   `annulus_1`, `r < 15M`, `r < 50M`, full domain) $J_\alpha R_H$, outer Robin
   residual, axis/$C^1$ regularity, sampled $\min(\psi)$, and consecutive-stage
   self-convergence (paired with residual decay so stagnation is never misread
   as convergence).

---

## 5. Staged Experimental Order, Milestone Ladder, & Empirical Acceptance Gates

Rather than demanding a single run meet the strictest time and $10^{-10}$
accuracy limits simultaneously, `punctures_3d_multipatch` uses **one
multi-stage solver with a fast standalone prefix (`<= 300 s`) and a resumed
high-accuracy continuation**, maintaining **`< 1 GB` peak process RSS**
throughout.

### 5.1 `MP01` progression from fast solves to $10^{-10}$ (GW150914)

All milestones use the **same score**: physical-volume-weighted relative $L_2$
error of $u$ on `C06`'s historical inner aperture $r_{\mathrm{code}} < 15$
(relative to final `C06`'s measured $7.55\times 10^{-7}$), alongside
full-domain `rel_L2` and local core/annulus/exterior `max_abs` and volume $L_2$
errors:

| Inner error (`r_code < 15`) | Gain over `C06` | Runtime objective (M2 CPU) | Role & stage criterion |
| :--- | ---: | :--- | :--- |
| **Below $10^{-7}$** | `7.5×` | Within `300 s` | First fast checkpoint: modest joint 3-patch basis retaining odd modes and both azimuthal phases; audit every core, annulus, and outer boundary for localized defects. |
| **Below $10^{-8}$** | `75×` | **Primary fast target, within `300 s`** | Append targeted correction where guarded residual peaks; save and re-time this prefix cold on its own so later stages never subsidize setup or audit. |
| **Below $10^{-9}$** | `755×` | Longer continuation allowed | Resume fast prefix checkpoint; widen limiting patch/harmonic with supporting collocation rows; confirm gain survives independent grid and reference refinement. |
| **Below $10^{-10}$** | `7,550×` | Accuracy takes priority over `300 s` | Append fine continuation stage after checking rank, boundary sensitivity, and reference precision; require separate full-domain `rel_L2 < 10^-8` for the final `MP01` accuracy claim. |

Report both the **most accurate confirmed result under `300 s`** and the
**least cumulative time observed to each confirmed threshold** (`10^-7`,
`10^-8`, `10^-9`, `10^-10`), keeping the `< 1 GB` peak RSS budget across both
paths. Equation-only diagnostics select predeclared stage refinements
(shrinking-shell residual $\to$ radial/cusp trial; annulus peak $\to$
overlap/blending check; top-$m$ excess $\to$ oversampled phase-shifted $\phi$
check; rank stall or worsening guard derivatives $\to$ retain earlier prefix).
If any post-hoc comparison motivates a redesign, treat it as development
evidence and re-confirm the updated schedule on fresh audit points and held-out
parameter cases.

### 5.2 Four gated implementation phases

Development proceeds in four gated phases before promoting production configs:

1. **Phase 1 — Independent operator and quadrature verification:**
   - Axisymmetric and non-axisymmetric manufactured Poisson tests across all
     three charts using **distinct** smooth fields on Ball $0$, Ball $1$, and
     Exterior, compared against independent Cartesian derivatives in both
     transition annuli, at the center via
     $\Delta[g_n Y_{00}](0) = 3\,\partial_s^2 g_n(0)\,Y_{00}/r'(0)^2$, at the
     global origin (including an allowed asymmetric geometry
     $R_{1,\alpha} < z_{\mathrm{Punc}} < R_{2,\alpha}$ approached from multiple
     directions), punctures, poles, azimuth seam, and approaching
     $R_{1,\alpha}, R_{2,\alpha}$ from both sides.
   - Verify the factored source $r_\alpha^3(\tilde{A}_0 + \tilde{A}_1)$ against
     the pinned NRPy source at asymmetric, off-axis points, run the independent
     patch-refinement check on an analytic annulus integral verifying
     $W_\alpha^2 = p_\alpha q \Delta\xi_\alpha / J_\alpha$, check the coupled
     $2\times 2$ Jacobian-vector product against a full-grid directional
     derivative with nonzero $\sin(2m\phi)$, and pass the exact $u \equiv 0$
     absolute-error smoke test at zero momenta and spins.
   - Standalone radial-basis conditioning and operator-rank study confirming
     even-Legendre $g_n(s) = \sqrt{4n+1}\,P_{2n}(s)$ singular spectra and
     out-of-sample value/Laplacian accuracy against $\cos(n\pi s/2)$.
2. **Phase 2 — Fixed-basis `MP01` prototype & resource profiling:**
   - Profile exact row/column counts per patch, stage, and mode $m$ (counting
     coupled $2 N_{\mathrm{cols},m}$ real columns for $m > 0$); verify streamed
     QR matches dense QR on a small rank-deficient fixture; profile the widest
     coupled real mode first, then measure cold wall-clock elapsed time from
     process launch through checkpoint writing and independent audit (with chip,
     BLAS thread count, incremental stage time, cumulative time, and peak
     process RSS, timing post-hoc reference evaluation separately).
   - Run cusp-on vs. cusp-off ablations on shrinking shells for pure-spin,
     pure-momentum, and mixed Bowen--York data, and compare both
     `"monopole_first_order"` and `"multipole_consistent"` Robin modes across
     `AMAX` at preserved inner spacing.
3. **Phase 3 — Reproducibility & comparison infrastructure:**
   - Implement atomic float64 checkpoint round-trip, resumed vs. uninterrupted
     continuation equivalence (verifying that resuming from the fast prefix
     reproduces the uninterrupted high-accuracy continuation to numerical
     tolerance), parent SHA-256 lineage, and incompatible-basis rejection tests.
   - Implement Cartesian `evaluate.py` (testing 6-column tables with
     deliberately distinct native and Cartesian triples),
     `reproducibility.evaluate` registration, and `relative_l2_twopunctures.py`
     with a physics-only reference-metadata adapter and axis-rotation test on
     asymmetric spins preserving row order.
4. **Phase 4 — Reference calibration (`0.1 T` margin) & promotion of `MP01` and `MP02`:**
   - Substantiate `TwoPunctures` reference convergence empirically by measuring
     `48×48×24` vs. `60×60×28` vs. `72×72×32` (and `84×84×36` or finer plus
     independent Newton-tolerance and integration-quadrature variations as
     needed) on identical physical Cartesian points using `C06`'s exact
     $r_{\mathrm{code}} < 15$ mask, explicit full-domain sphere radius,
     explicit mass unit $M$, and physical cell volumes for both `MP01` and
     `MP02`.
   - **`0.1 T` calibration margin:** To confirm any accuracy milestone $T$,
     require both fine-to-finer reference differences and comparison-quadrature
     shifts in that region to lie below $0.1\,T$ (i.e., `< 10^-11` for
     $T = 10^{-10}$). If measured errors cross $T$ under reference or
     quadrature variations, mark the milestone unresolved.
   - **Far-shell spectral-reader cancellation cross-check:** Because
     `PunctIntPolAtArbitPosition` / `PunctIntPolAtArbitPositionFast` in
     `reference_solvers/twopunctures/TwoPunctures/TP_FuncAndJacobian.c`
     subtract nearly equal float64 quantities at large radius
     (`sqrt(-aux1 + aux2)` and `(A - 1) * result`), resolution differences
     (`60` vs. `72`) can conceal a shared far-field reader error. Independently
     cross-check representative far-shell values before certifying full-domain
     errors.
   - Promote checked-in TOML configurations under
     `configs/punctures_3d_multipatch/`:
     - **`MP01_gw150914_3d.toml`** (fast standalone prefix, `<= 300 s`,
       `< 1 GB` peak RSS, targeting `< 10^-7` and primary fast target
       `< 10^-8`) and its high-accuracy continuation config (resuming from the
       fast prefix with `< 1 GB` peak RSS to pursue `< 10^-9` and `< 10^-10`
       inner / `< 10^-8` full-domain `rel_L2`), tagging `outer_robin_mode` and
       keeping separate checkpoint families for `"monopole_first_order"` and
       `"multipole_consistent"`.
     - **`MP02_q6_precessing_3d.toml`** (pre-frozen bare masses, raw 3D
       momentum/spin vectors, mass unit, and lighter-core numerical criteria
       before training, with symmetric `[R1, R2]` and mass-adapted `sinhw_0`
       vs. `sinhw_1`): blind-trained and benchmarked post-hoc against converged
       3D `TwoPunctures`.

---

## 6. Neural-Operator Readiness, Coefficient Portability, & Transfer Checks

To ensure `punctures_3d_multipatch` serves directly as the spatial trunk and
anchor generator for the future 3D neural operator
(`docs/neural_operators_3d_roadmap.md`), the v1 implementation enforces four
interface invariants from the first fast stage:

- **Reusable cached spatial basis:** Express every stage cleanly as a spatial
  basis evaluated on its three charts times a coefficient vector, caching
  geometry-dependent basis values and derivatives whenever chart geometry
  matches and recomputing only the source and nonlinear Newton potential for
  new parameters or fields. Report future operator inference and optional
  residual-correction times separately from per-instance solves.
- **Versioned, un-equilibrated physical coefficients & common-dictionary rule:**
  Export coefficients in the physical basis after undoing QR column
  equilibration, with versioned metadata recording patch, stage, $(\ell, m)$,
  sine/cosine, radial/cusp/tail ordering, harmonic phase, and code units.
  Because mass-adapted `sinhw` widths, case-specific SVD truncation, and nearly
  dependent overlap columns can alter raw coefficient vectors for equally
  accurate fields, operator anchors must either share a common dimensionless
  chart family or project reconstructed fields onto a common spatial dictionary
  before SVD compression and branch training (tested by field reconstruction on
  common physical points). Keep a future branch-predicted initial field
  distinct from a same-physics checkpoint resume.
- **General 3D parameter domain from Stage 1:** Accept arbitrary bare masses,
  separation `zPunc`, and all 12 raw Bowen--York momentum and spin components;
  retain code units and raw values alongside any future $b$-normalized inputs
  $(m/b, \mathbf{P}/b, \mathbf{S}/b^2)$; preserve odd modes and `(cos, sin)`
  pairs even when `MP01` excites them weakly.
- **Early transfer panel & blind $SO(2)$ rotation covariance test:** As soon as
  the fast prefix works, test `MP02` ($q = 6$) alongside a small held-out panel
  spanning aligned and misaligned spins, unequal masses, varying
  separation-to-mass ratio, and a nonzero net boost, tracking typical/worst
  regional errors, fraction of cases meeting the fast target within `300 s`,
  and continuation cost. Rotate all momenta, spins, and Cartesian query points
  about the $z$-axis by an arbitrary off-grid angle as a direct reference-free
  covariance test. Keep v1 scalar source/boundary/center assumptions isolated
  from Horizon II's vector fields, general conformal metrics, and excision.
