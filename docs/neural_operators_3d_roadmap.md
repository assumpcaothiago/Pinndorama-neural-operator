# Roadmap: Multi-Stage 3D Neural Operators for Binary Black Hole Initial Data

The active target is a quasi-circular operator covering target mass ratios from 1 to 10 and both signed aligned spins independently from −0.9 to +0.9. The wide-domain campaign below takes priority over the earlier mass–spin pilots. GW150914 supplies one regression test. The [local GW150914 execution roadmap](3d_puncture_operator_execution_roadmap.md) records the original fixed-case milestones.

## Active campaign for wide mass ratios and aligned spins

Use $q=M_{\rm heavy}/M_{\rm light}$ for the individual puncture-end target ADM masses, with their sum fixed to one. Each spin is the signed NRPyPN orbital-frame component along the orbital angular momentum. The two transverse components vanish for each hole. Begin at full separation $D/M=10$, covering the complete mass-ratio and spin intervals from the first experiment. Varying separation will require a declared interval and additional field tests. The public outputs remain the regular field and both bare masses in one forward pass.

| Deliverable | Implementation and decision |
|---|---|
| Spatial accuracy at the extremes | Use the existing float64 physics fit with an independently fitted spatial readout for each diagnostic binary. Include equal and unequal spins, zero spin, and opposing high spins at low, intermediate and high mass ratios. Test the existing grid against a mass-dependent inner radial stretch at fixed point counts on the difficult binaries. Keep the three overlapping sampling patches and global regular SinhSymTP field. At fixed separation the current patch radii do not vary with the masses. On the unshifted light-hole patch the number of radial shells inside one light target mass falls from 17 to 8 at stage one and from 42 to 20 at stage four between the GW ratio and $q=10$. Use an independently refined grid and both core field errors to decide whether to change sampling, spatial bandwidth or both. |
| Shared spatial prediction | Introduce an aligned-family configuration with explicit active inputs and bounds. At each additive stage let a trainable parameter branch predict a vector of coefficients for independent radial, polar and azimuthal field patterns. The existing G13 fitter separates the loss over a prescribed set of cardinal nodes. The new trainer must fit shared weights on arbitrary joint parameter samples, with branch rank independent of the number of binaries. A starting basis can be built from physics-only per-binary readouts and compressed using their actual fields on a common grid. Select its rank by the field error on additional diagnostic binaries. |
| Training on one H100 | Start with 256 space-filling joint draws in `log(q)` and the two signed spins, with explicit boundary examples. Draw the training, development and final test sets separately. Train with fixed-shape case minibatches in one JAX float64 process. Cache geometry and spatial derivatives wherever shared, carry each binary's own NRPyPN momenta and raw spins, and differentiate through the bare masses reconstructed from its predicted focal values. Optimize the full nonlinear `J R_H` and outer Robin condition, monitor source–flux balance, and freeze accepted prefixes. Record cold compilation, warm cases per second, peak device memory and checkpoint progress within the two-hour debug limit. Increase sample count when field error at unseen parameters is the limiting factor. |
| Accuracy decision | Compare the shared operator and independently fitted readouts on the same development binaries. If individual solves miss the target, establish spatial accuracy there. If individual solves pass while the shared model misses, measure the best fit obtainable in its spatial basis and then test branch rank, training density or optimization. Freeze the checkpoint before scoring new interior and near-boundary binaries. Use TwoPunctures with the same target ADM masses and orbital data only for evaluation. Check reference resolution on difficult cases. Require relative field L2 inside $r/M<15$ and each bare-mass relative error at or below $10^{-5}$ on the declared panel. Report the worst case, full-domain field error, both cores, both overlaps and near exterior separately. Report any optional inference correction separately from the forward-pass measurements. |

**Why change the trainer.** At the reserved GWJ-037 edge, the lowest possible inner field error from multiplying the parent field by any scalar was $1.427\times10^{-5}$, measured by volume-weighted projection. A shared model must be able to change the spatial shape. The measured H100 costs were 21.76 s for the 256-binary scalar fit with a frozen parent and 655.36 s for the earlier four-stage, 45-binary spatial fit. The budget for a wide-domain spatial fit must come from its own measured throughput. As an input check, the pinned NRPyPN prescription produced finite tangential and inward momenta at $q=1,10$ for all four combinations of ±0.9 spins at $D/M=10$. Field accuracy at those corners is open. [Experiments GWJ-036 and GWJ-037](gw150914_jax_experiments.md#gwj-037--256-joint-aligned-spin-training-binaries-with-a-frozen-spatial-parent)

## Longer-term operator design

This note documents the architectural, mathematical, and engineering roadmap for
extending Pinndorama's multi-stage `SinhSymTP` solver into **physics-informed 3D
neural operators** that map generic initial-data inputs (puncture parameters,
conformal metrics, and extrinsic-curvature data) directly to converged 3D
solutions of the Einstein constraint equations.

The design builds directly on the existing single-configuration 3D multi-stage
baseline:

- `src/pinndorama/solvers/punctures_3d/operator.py` (cancellation-free,
  algebraically axis-regularized 3D `SinhSymTP` operators and 5-angle azimuthal
  source decomposition)
- `src/pinndorama/solvers/punctures_3d/model.py` (parity-minimal
  `azimuthal_fourier_rf_tanh` and `rf_tanh_3d` ansatzes satisfying all five
  `SinhSymTP` coordinate identifications identically)
- `src/pinndorama/solvers/punctures_3d/multistage.py` (azimuthal Gauss--Seidel
  row-blocked QR+SVD Variable Projection and blind self-convergence auditing)
- `configs/punctures_3d/C06_multistage_3d.toml` (GW150914 benchmark reaching
  `7.55e-7` volume-weighted relative $L_2$ error inside `r < 15M` in under
  5 minutes and `< 600 MB` RAM on a laptop CPU)
- `src/pinndorama/solvers/punctures_2d_parametric/` (repository precedent for
  parametric TOML schemas, cell-centered sampling, and parametric CLI
  evaluation)

---

## 1. Two-Horizon Scope

The roadmap is organized into two progressive horizons:

- **Horizon I — Conformally Flat 3D Bowen--York Neural Operator
  (`punctures_3d_parametric`, proposed):**
  Fixes $\tilde{\gamma}_{ij} = \delta_{ij}$ and $K = 0$ and learns the scalar
  Hamiltonian correction $u(\mathbf{x}; \boldsymbol{\mu})$ over the full 3D
  two-puncture Bowen--York parameter space
  $\boldsymbol{\mu} = (m_+, m_-, \mathbf{P}_+, \mathbf{P}_-, \mathbf{S}_+, \mathbf{S}_-)$,
  where $\mathbf{P}_\pm$ and $\mathbf{S}_\pm$ denote **raw Bowen--York**
  linear momenta and spins (never dimensionless spin $\chi^i$, which is
  distinguished explicitly whenever referenced).
- **Horizon II — Full Non-Conformally-Flat & Coupled 3D Constraint Neural
  Operator (`constraints_3d_operator`, proposed):**
  Lifts the conformally flat and maximal-slicing restrictions to arbitrary
  smooth conformal metrics $\tilde{\gamma}_{ij}(\mathbf{x}) = \delta_{ij} + h_{ij}(\mathbf{x})$,
  mean curvature $K(\mathbf{x})$, and seed trace-free extrinsic curvature
  $\tilde{M}^{ij}(\mathbf{x})$, solving the **coupled 4-equation Conformally
  Transverse-Traceless (CTT)** system for $(u, W^i)$ and, subsequently, the
  **5-equation Extended Conformal Thin-Sandwich (XCTS)** system for
  $(u, \beta^i, \alpha\psi)$.

---

## 2. Structural Symmetries & Computational Leverage

Four exact structural properties make 3D neural operators tractable without the
memory and autograd bottlenecks of dense coordinate MLPs:

1. **Exact scale invariance fixes native `zPunc = b` permanently.**
   Under spatial rescaling $\mathbf{x} \to \lambda \mathbf{x}$ accompanied by
   $$m_\pm \to \lambda m_\pm, \quad \mathbf{P}_\pm \to \lambda \mathbf{P}_\pm, \quad \mathbf{S}_\pm \to \lambda^2 \mathbf{S}_\pm,$$
   and, in Horizon II,
   $$h_{ij}(\lambda \mathbf{x}) = h_{ij}(\mathbf{x}), \quad K(\lambda \mathbf{x}) = \lambda^{-1} K(\mathbf{x}), \quad \tilde{M}^{ij}(\lambda \mathbf{x}) = \lambda^{-1} \tilde{M}^{ij}(\mathbf{x}),$$
   the Hamiltonian and Momentum constraints are invariant with
   $u(\lambda \mathbf{x}) = u(\mathbf{x})$ and $W^i(\lambda \mathbf{x}) = W^i(\mathbf{x})$.
   Keeping the two punctures fixed on the $z$-axis at native `zPunc = b` in
   `SinhSymTP` therefore spans **all physical separations** $D/M \approx 2b / (m_+ + m_-)$
   while keeping the prolate foci, Jacobian $J(xx_0, xx_1)$, metric factors, and
   spatial trunk matrices completely static across every parameter instance.

2. **$SO(2)$ azimuthal equivariance around the $z$-axis.**
   Aligning the punctures along the $z$-axis reduces global rotational
   redundancy to $SO(2)$ rotations in $xx_2 = \phi$. In the branch network,
   representing $(m_\pm, P_{\pm z}, S_{\pm z})$ as $m = 0$ scalars and
   $(P_{\pm x} + i P_{\pm y}, S_{\pm x} + i S_{\pm y})$ as azimuthal charge
   $m = \pm 1$ complex vectors enforces exact rotational covariance around the
   $z$-axis instead of forcing the network to re-learn arbitrary azimuths.

3. **Exact 2D meridian quadratic-form source tensorization (Horizon I).**
   For any 3D raw Bowen--York vector
   $\boldsymbol{\theta} = (\mathbf{P}_+, \mathbf{P}_-, \mathbf{S}_+, \mathbf{S}_-) \in \mathbb{R}^{12}$
   with punctures on the $z$-axis at $\pm b$:
   - $\psi_{\mathrm{bg}}(xx_0, xx_1; m_+, m_-) = 1 + m_+ G_+(xx_0, xx_1) + m_- G_-(xx_0, xx_1)$
     is $xx_2$-independent and requires only two precomputed 2D meridian fields
     $G_\pm = (2 r_\pm)^{-1}$.
   - Because $\tilde{A}_{ij}^\pm$ is linear in $\boldsymbol{\theta}$, $SO(2)$
     representation theory guarantees that $\tilde{A}_{ij}\tilde{A}^{ij}$ is
     **identically** an exact degree-2 trigonometric polynomial in $xx_2$
     ($m \in \{0, 1, 2\}$, five real harmonics $\{1, \cos\phi, \sin\phi, \cos 2\phi, \sin 2\phi\}$)
     and a symmetric quadratic form
     $$\tilde{A}_{ij}\tilde{A}^{ij}(xx_0, xx_1, \phi; \boldsymbol{\theta}) = \sum_{(m,\sigma)} \left(\boldsymbol{\theta}^\top \mathbf{M}^{(m,\sigma)}(xx_0, xx_1) \boldsymbol{\theta}\right) h_{m\sigma}(\phi)$$
     over at most $\binom{12 + 1}{2} = 78$ fixed 2D meridian fields per
     harmonic. Evaluating exact 3D sources across a batch of parameter draws
     reduces to microsecond BLAS contractions on 2D arrays.

4. **Decoupling spatial differentiation from branch differentiation (zero
   runtime spatial autograd).**
   When the spatial trunk $\Psi^{(s)}_{m,r}(xx_0, xx_1)$ depends only on spatial
   coordinates and the branch $B^{(s)}_{m\sigma,r}(\xi)$ depends only on the
   operator input $\xi$, the cancellation-free, algebraically axis-regularized
   spatial operators $\mathcal{L}_{\mathrm{lin}} \Psi^{(s)}_{m,r}$ and outer
   Robin operators $\mathcal{B}_{\mathrm{Robin}} \Psi^{(s)}_{m,r}$ are
   precomputed **once** on the 2D meridian grid. Training differentiates only
   the algebraic nonlinear PDE residual with respect to the branch parameters,
   requiring zero automatic differentiation with respect to $(xx_0, xx_1, xx_2)$.

---

## 3. Multi-Stage Trunk--Branch Architecture (Scalar & Vector Fields)

### 3.1 Scalar conformal correction $u(\mathbf{x}; \xi)$

The operator uses the same additive multi-stage hierarchy as
`punctures_3d/multistage.py`, replacing per-run linear weights with
input-conditioned branch outputs $B^{(s)}_{m\sigma,r}(\xi)$:

$$u(\mathbf{x}; \xi) = \sum_{s=1}^{S} \varepsilon_s \, u^{(s)}(\mathbf{x}; \xi),$$

$$u^{(s)}(xx_0, xx_1, xx_2; \xi) = \frac{1}{\sqrt{1 + r^2}} \sum_{m=0}^{M_s} \sum_{\sigma} \gamma_{p(m)}(xx_0, xx_1) \left[\sum_{r=1}^{R_{s,m}} B^{(s)}_{m\sigma, r}(\xi) \, \Psi^{(s)}_{m, r}(xx_0, xx_1)\right] h_{m\sigma}(xx_2),$$

where:

- $\xi$ denotes the finite puncture vector $\boldsymbol{\mu}$ in Horizon I, or
  the encoded metric/curvature latents $(\mathbf{z}_h, \mathbf{z}_K, \mathbf{z}_M, \boldsymbol{\mu})$
  in Horizon II;
- $(1 + r^2)^{-1/2}$ preserves the mandatory Pinndorama smooth inverse-radius
  output transform;
- $\gamma_{p(m)}(xx_0, xx_1) = \left(\frac{A(xx_0)}{\sqrt{A(xx_0)^2 + b^2}} \sin xx_1\right)^{p(m)}$
  uses the parity-minimal regularity exponent $p(0) = 0$, $p(m) = 1$ for odd
  $m$, and $p(m) = 2$ for even $m \ge 2$, avoiding high-$m$ near-puncture
  underflow while algebraically canceling the $(A \sin xx_1)^{-1}$ singularity
  in $J g^{22} \partial_{22} u$;
- $\Psi^{(s)}_{m, r}(xx_0, xx_1)$ are $R_{s,m}$ compressed 2D meridian spatial
  trunk modes built from `xx0`-even reflected radial overlap `tanh` features and
  polar `cos(k xx1)` harmonics;
- $h_{m\sigma}(xx_2) \in \{\cos(m\,xx_2), \sin(m\,xx_2)\}$.

Because every spatial trunk mode satisfies all five `SinhSymTP` coordinate
identifications (focal reflection $xx_0 \to -xx_0$, north/south polar axis
identifications across $xx_1 \in \{0, \pi\}$ with $xx_2 \to xx_2 + \pi$, and
$C^\infty$ periodicity at $xx_2 = \pm \pi$), **every** branch output
$B^{(s)}(\xi)$ satisfies all coordinate regularities identically to machine zero
with zero axis/periodicity penalty losses.

### 3.2 Spin-weighted vector ansatz for $W^i$ (and shift $\beta^i$) in Horizon II

To enforce smooth Cartesian vector regularity across the $z$-axis and focal
segment without coordinate singularities, Cartesian vector components
$(W^x, W^y, W^z)$ are decomposed into axial and circular transverse spin-weight
combinations:

$$W_z = W^z \quad (\text{spin weight } s = 0), \qquad W_\pm = W^x \pm i W^y \quad (\text{spin weight } s = \pm 1).$$

Under $xx_2 \to xx_2 + \pi$ (polar-axis and focal-segment reflections):

- $W_z$ transforms as a scalar, so its azimuthal harmonic $m$ uses the scalar
  parity-minimal factor $\gamma_{p(m)}(xx_0, xx_1)$;
- $W_\pm$ picks up an additional factor $e^{\pm i\phi}$ relative to cylindrical
  basis components, so its azimuthal harmonic $m$ carries **shifted parity**
  $\gamma_{p(|m \mp 1|)}(xx_0, xx_1)$ (for example, the $m = 0$ axisymmetric
  Cartesian transverse components $W^x, W^y$ are finite at the axis with
  $p(0) = 0$ in the $W_\pm \propto e^{\pm i\phi}$ cylindrical frame, whereas
  axisymmetric azimuthal swirl $W^\phi$ vanishes linearly with $\rho$).

Multiplying all components by $(1 + r^2)^{-1/2}$ (or the appropriate asymptotic
$1/r$ decay for $W^i$ / $\beta^i$) guarantees smooth Cartesian vectors across
the entire `SinhSymTP` domain identically to machine precision.

### 3.3 Alternative all-spherical 3-patch spatial trunk (`punctures_3d_multipatch`)

As specified in `docs/punctures_3d_multipatch_plan.md`, the multi-stage
Trunk--Branch operator can alternatively sit on the **all-spherical 3-patch
Partition-of-Unity spatial trunk** (two puncture-centered `SinhSpherical` balls
plus an origin-centered `SinhSpherical` exterior sharing $\phi$, using
even-Legendre radial trunks $\sigma_\alpha^\ell \sqrt{4n+1}\,P_{2n}(s_\alpha)$
and real orthonormal spherical harmonics $Y_{\ell m,\sigma}$):

- **Shared single-BH branch symmetry:** Sphere $0$ and Sphere $1$ can share one
  local-BH branch network conditioned on local parameters plus low-$\ell$ tidal
  multipoles, enforcing exact BH-exchange symmetry ($0 \leftrightarrow 1$) and
  reducing near-zone parameter dimensionality.
- **Horizon II readiness:** All three patches are spherical, so vector
  spherical harmonics $(\mathbf{Y}_{\ell m}, \mathbf{\Psi}_{\ell m}, \mathbf{\Phi}_{\ell m})$
  diagonalize the flat-background vector Killing operator $\Delta_L W^i$ block
  by block per $(\ell, m)$, while inner balls generalize cleanly to
  apparent-horizon excision shells ($r_{\mathrm{in},\alpha} = r_{\mathrm{AH},\alpha} > 0$)
  as a separate Horizon II milestone.
- **Coefficient portability across anchors:** Anchor solves must export
  physical coefficients after undoing QR column equilibration in a versioned
  `(patch, stage, l, m, trig, radial/cusp/tail)` layout. Because mass-adapted
  `sinhw` maps, case-specific SVD truncation, and nearly dependent overlap
  columns can alter raw coefficient vectors for equally accurate fields,
  operator anchors must either share a common dimensionless chart family or
  project reconstructed fields onto a common spatial dictionary before SVD
  compression and branch training. Retain code units and raw Bowen--York values
  alongside $b$-normalized branch inputs $(m/b, \mathbf{P}/b, \mathbf{S}/b^2)$,
  and treat a branch-predicted initial field as distinct from a same-physics
  checkpoint resume.

---

## 4. Horizon I Plan: Conformally Flat 3D Bowen--York Operator

Target package: `src/pinndorama/solvers/punctures_3d_parametric/` (proposed,
independent of `punctures_3d` and `punctures_2d_parametric`).

### 4.1 Parameter-space tiers and physically bounded sampling

Sampling a naive Cartesian box directly in raw $(m_\pm, \mathbf{P}_\pm, \mathbf{S}_\pm)$
creates ill-conditioned corners where $m_\pm \to 0$ at large raw $|\mathbf{S}_\pm|$
(unphysical over-extremal / near-singular bare-mass ratios). Instead, the
training distribution should sample physically bounded normalized coordinates:

- mass scale $M_0 = m_+ + m_-$ (encoding $D/M_0 = 2b / M_0$ at fixed `zPunc = b`),
- symmetric mass ratio $\eta = m_+ m_- / M_0^2 \in [\eta_{\min}, 0.25]$,
- bounded spin ratios $|\mathbf{S}_\pm| / m_\pm^2$ (calibrated to keep
  dimensionless horizon spins $\chi_\pm \lesssim 0.85$ within the conformally
  flat regime),
- orbital and radial infall momenta scaled relative to post-Newtonian
  quasicircular values,

and map deterministically to raw Bowen--York $(m_+, m_-, \mathbf{P}_+, \mathbf{P}_-, \mathbf{S}_+, \mathbf{S}_-)$
before invoking the quadratic-form source evaluator.

Three natural parameter-space scopes:

- **Tier 1 (aligned-spin families).** A four-input example is bare mass
  ratio, the two individual spins along the orbital angular momentum and the
  magnitude of equal-and-opposite tangential momenta. For the current
  GW150914 convention the separation is along $z$ and the tangential
  momentum along $x$, so the spin components are $S_{0y}$ and $S_{1y}$.
  Varying separation or radial momentum introduces further independent inputs.
- **Tier 2 (9--10D, precessing center-of-momentum BBH):** $(m_+/b, m_-/b)$,
  center-of-momentum $\mathbf{P}_+ = -\mathbf{P}_-$ rotated to $P_{+x} = 0$
  (2 components), and full 6D raw spins $(\mathbf{S}_+, \mathbf{S}_-)$.
- **Tier 3 (12--13D, generic boosted + precessing Bowen--York):** $(m_+/b, m_-/b)$,
  unaligned $(\mathbf{P}_+, \mathbf{P}_-)$ modulo $z$-rotation (5 components),
  and arbitrary $(\mathbf{S}_+, \mathbf{S}_-)$ (6 components).

#### Historical proposal for the first expansion beyond the mass-ratio operator

The following pilot design predates the target-ADM NRPyPN operator. The active campaign above uses the requested wide aligned-spin family.

GWJ-033 gives a measured starting point. One four-stage network takes bare
mass ratio $q$ in $[1,2]$. Its worst inner field error on six untrained
ratios was $8.52\times10^{-6}$. The next pilot varies the raw Bowen–York
component $S_{0y}$ independently over $0.09509112426035504 \pm 0.08$ in
the existing code units. Keep $S_{1y}$, both momenta, total bare mass and
separation at their original values. This choice reuses all three sampling
patches, the native SinhSymTP trunk and the outer boundary. The GWJ-034
design study measures the spin response directly. [Experiment log](gw150914_jax_experiments.md#gwj-034--exploring-an-independent-spin-input)

Keep G12 as the control and give the new branch both mass and spin. One
transfer experiment starts from the frozen G12 field and fits additive
stages using products of mass features and centered spin features
$h_j(t)-h_j(0)$, with $t=(S_{0y}-S_{0y}^{\rm GW})/0.08$. This preserves
the verified field on the original spin slice exactly. The spin response
can vary with both $q$ and position. All learned terms are evaluated in
one forward pass.

For the physics loss, precompute the three coefficients of the source
numerator as a quadratic in $t$ on the shared meridians. In each case
use its masses for the singular background and its spin for the source.
Evaluate the nonlinear factor using the complete current field. Apply
the same physical inputs in the shifted-grid guard, flux integral,
reference metadata checks and evaluator. Include spin units, parameter
order, normalization, bounds and G12 parent hash in the checkpoint.

Run the first joint fit on one H100 within one two-hour debug allocation.
Compile once per grid, rank and case-batch shape. Keep the process alive
across same-shaped case batches. If chunking cases, accumulate the joint
update across chunks and choose one step using the full-case objective
and guard. Measure peak device memory, cold startup, warm sweep time and
field errors per stage. The 102-second G12 cold fit is the one-input
baseline.

Use three checks. Reproduce the original six GW-spin fields, test varying
spin at fixed $q$, and hold out pairs where both coordinates are unseen.
Reserve $(q,t)=(1.12,+0.63)$ and $(1.91,-0.83)$ through model selection.
Seek inner relative field error at or below $10^{-5}$ for both seeds on
these checks. Report full-domain, core, overlap, near-exterior and flux
results independently on the C06 evaluation grid. TwoPunctures supplies
evaluation fields only.

After joint mass–spin accuracy holds, add $S_{1y}$, then the orbital
momentum magnitude with $P_{0x}=-P_{1x}$. Further inputs can use
space-filling joint designs or sparse grids with explicit edge checks.
Choose additional cases using an independent equation-residual panel
and keep a separate field panel sealed. Changing dimensionless
separation requires a tested coordinate and outer-boundary scaling
before reusing the fixed grids.

### 4.2 Two-phase equation-only training protocol

Training remains **100% blind** to `TwoPunctures` and NRPy reference solutions:

1. **Phase A — Warm-started VarPro anchors + SVD trunk compression.**
   Solve $N_{\mathrm{anc}}$ space-filling anchor configurations (Sobol or
   Chebyshev points across the parameter domain) using either the existing
   multi-stage `SinhSymTP` solver (`punctures_3d/multistage.py`) or the fast
   standalone prefix (`<= 300 s`, `< 10^-8` target, `< 1 GB` peak RSS) of
   `punctures_3d_multipatch`, caching geometry-dependent spatial basis values
   and derivatives when the chart family matches and warm-starting nearby
   anchors. Before training a branch network, test anchor transfer on a small
   held-out panel (aligned/misaligned spins, unequal masses including $q = 6$,
   varying $D/M$, and nonzero net boost) plus a reference-free $z$-axis
   rotation covariance check. Perform SVD compression on a common dimensionless
   chart family or common projected spatial dictionary for each stage $s$ and
   azimuthal harmonic $m$ to extract a compact low-rank spatial trunk of
   $R_{s,m} \approx 25\text{--}50$ modes capturing spatial variability to
   $< 10^{-7}$, and initialize the float64 branch MLP $B^{(s)}(\boldsymbol{\mu})$
   by least-squares projection onto the anchor coefficients.

2. **Phase B — Continuous physics-informed PDE refinement.**
   Sequentially for stages $s = 1, \dots, S$, freeze (or gently co-tune) the
   precomputed spatial trunk $\Psi^{(s)}_{m,r}$ and minimize the continuous
   weighted 3D Hamiltonian residual plus scaled outer Robin loss
   $$\mathcal{L}_s(\theta_{\mathrm{branch}}) = \mathbb{E}_{\boldsymbol{\mu} \sim \mathcal{P}} \left[ \| w_{\mathrm{cyl}} \, J R_H(\mathbf{x}; \boldsymbol{\mu}) \|_2^2 + \lambda_{\mathrm{outer}} \| (1 + r)(r u_r + u) \|_{\partial\Omega}^2 \right]$$
   over fresh random continuous parameter draws $\boldsymbol{\mu}$ using Adam
   warm-up followed by Gauss--Newton, L-BFGS, or vendored SSBroyden. Because
   spatial derivatives are precomputed, evaluating both $u$ and $\nabla^2 u$ on
   a batch of $B = 32$ parameter draws and $N_x \approx 6.5 \times 10^4$ spatial
   points costs $\sim 1.2\text{--}1.5$ GFLOPs per step (~20--50 ms on Apple M2
   CPU, ~1--3 ms on a single A100/H100 GPU).

### 4.3 Hybrid query-time option ("Operator + 1-Step VarPro Polish")

In 9--13D, Stages 1--3 ($\sim 5 \times 10^{-6}$ relative $L_2$) are smooth across
parameter space and train rapidly, whereas forcing a pure feed-forward branch
to $< 10^{-6}$ across high-spin near-puncture corners dominates total training
cost. A practical hybrid deployment combines:

- **Fast feed-forward inference** through Stage $S-1$ (`< 3 ms` for coefficients,
  `~15--25 ms` on a full 3D grid) reaching $\sim 5 \times 10^{-6}$, followed by
- **Optional single linear QR VarPro polish** on Stage $S$ (`~1--2 s` on CPU,
  `< 50 ms` on GPU; reported separately from branch inference time and from
  cold per-instance solve times) that drives any arbitrary query point below
  `1e-6` while emitting an exact off-grid $J R_H$ certificate.

### 4.4 Estimated implementation and training budgets (Horizon I)

| Parameter Scope (fixed `zPunc = b`, modulo $z$-rotation) | Dim $d_p$ | Target Rel-$L_2$ | Local Apple M2 CPU | 1x A100 / H100 GPU | Query Inference Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Aligned-spin inspirals** | 3--4D | `~1e-5` / `~1e-6` | 20--45 min / 1.5--3 hr | 2--5 min / 10--20 min | `< 2 ms` coeffs / `~15 ms` 3D grid |
| **Tier 2: Precessing CoM BBH** | 9--10D | `~1e-5` / `~1e-6` | 3--6 hr / 12--24 hr | 15--35 min / 1.5--3 hr | `< 2 ms` coeffs / `~25 ms` 3D grid |
| **Tier 3: Generic boosted + precessing BY** | 12--13D | `~1e-5` / `~1e-6` | GPU recommended | 1--2 hr / 4--8 hr (1--4 GPUs) | `< 3 ms` coeffs / `~25 ms` 3D grid |

Implementation effort for Horizon I (reusing `punctures_3d/{operator,model,multistage}.py`):
~2--3 engineering days (~0.5 day for the 12D quadratic-form source tensorizer,
~1 day for the low-rank Trunk--Branch model and zero-spatial-autograd residual,
~1--1.5 days for the two-phase trainer, checkpoints, CLI, and tests).

---

## 5. Horizon II Plan: Full Non-Conformally-Flat & Coupled 3D Constraint Operator

Target package: `src/pinndorama/solvers/constraints_3d_operator/` (proposed).

Bowen--York conformally flat initial data imposes a well-known physical spin
ceiling ($\chi \lesssim 0.93$) and introduces spurious "junk" radiation. Solving
the **full 3D initial-data problem** requires supporting non-flat conformal
metrics $\tilde{\gamma}_{ij} = \delta_{ij} + h_{ij}$ ($\det \tilde{\gamma} = 1$),
spatially varying mean curvature $K(\mathbf{x})$, and arbitrary seed trace-free
tensors $\tilde{M}^{ij}(\mathbf{x})$ (such as superposed Kerr--Schild or
damped-harmonic Kerr binaries).

### 5.1 Coupled CTT and XCTS constraint equations in divergence-form `SinhSymTP`

Under the Conformally Transverse-Traceless (CTT) decomposition, the rescaled
trace-free extrinsic curvature is
$\tilde{A}^{ij} = \tilde{M}^{ij} + (\tilde{L} W)^{ij}$ with conformal Killing
operator
$$(\tilde{L} W)^{ij} = \tilde{D}^i W^j + \tilde{D}^j W^i - \frac{2}{3} \tilde{\gamma}^{ij} \tilde{D}_k W^k,$$
yielding the Jacobian-regularized 4-equation coupled system:

$$J R_H \equiv \partial_a \!\left(J \tilde{\gamma}^{ab} \partial_b \psi\right) - \frac{1}{8} J \tilde{R} \psi - \frac{1}{12} J K^2 \psi^5 + \frac{1}{8} J \tilde{A}_{ij}\tilde{A}^{ij} \psi^{-7} = 0,$$

$$J R_M^i \equiv J \tilde{D}_j (\tilde{L} W)^{ij} + J \tilde{D}_j \tilde{M}^{ij} - \frac{2}{3} J \psi^6 \tilde{\gamma}^{ij} \partial_j K = 0,$$

with asymptotic falloff $\psi = \psi_{\mathrm{bg}} + u$, $u \sim \mathcal{O}(r^{-1})$,
$W^i \sim \mathcal{O}(r^{-1})$ (and inner puncture or apparent-horizon excision
conditions matching the chosen background).

Two distinct coupling regimes guide implementation order:

1. **Decoupled CTT regime ($K = \text{const}$ or maximal slicing $K = 0$,
   $\tilde{\gamma}_{ij} \ne \delta_{ij}$):**
   Because $\partial_j K = 0$, the 3D vector Momentum constraint for $W^i$ is
   **linear** and **completely decoupled from $\psi$** (depending only on
   $\tilde{\gamma}_{ij}$ and $\tilde{M}^{ij}$). Solving the vector Momentum
   operator for $W^i$ first yields $\tilde{A}_{ij}\tilde{A}^{ij}$, which then
   enters the variable-metric scalar Hamiltonian operator for $u$.
2. **Fully coupled CTT ($K(\mathbf{x}) \ne \text{const}$) and 5-equation XCTS:**
   When $K(\mathbf{x})$ varies spatially (as in superposed Kerr--Schild data),
   the $-\frac{2}{3} J \psi^6 \tilde{\gamma}^{ij} \partial_j K$ term couples
   Momentum and Hamiltonian bidirectionally, requiring a joint 4-field state
   $(u, W_z, W_+, W_-)$. Extending further to **XCTS** adds the fifth elliptic
   equation for the densitized lapse $\alpha \psi$ and replaces $W^i$ with the
   shift vector $\beta^i$ via $\tilde{A}^{ij} = \frac{\psi^6}{2\alpha} ((\tilde{L}\beta)^{ij} - \tilde{u}^{ij})$
   with free data $(\tilde{\gamma}_{ij}, \tilde{u}_{ij} = \partial_t \tilde{\gamma}_{ij}, K, \partial_t K)$.

### 5.2 Input encodings for $(\tilde{\gamma}_{ij}, K, \tilde{M}^{ij})$ and affine operator decomposition

Horizon II supports two complementary input representations that share the same
spatial trunk and PDE residual engine:

1. **Parametric analytic superposition mode (near-term Horizon II):**
   $(\tilde{\gamma}_{ij}(\mathbf{x}; \boldsymbol{\mu}), K(\mathbf{x}; \boldsymbol{\mu}), \tilde{M}^{ij}(\mathbf{x}; \boldsymbol{\mu}))$
   are smooth closed-form superpositions (e.g., attenuated superposed
   Kerr--Schild or harmonic Kerr data) parameterized by finite binary parameters
   $\boldsymbol{\mu}$ (bare/Kerr masses, separation via fixed `zPunc = b`,
   arbitrary spins up to $\chi \to 0.99$, boosts/eccentricity, and attenuation
   widths) plus optional finite multipole perturbations.

2. **Function-space spectral encoder mode (true infinite-dimensional neural
   operator):**
   Arbitrary smooth input fields $(h_{ij}, K, \tilde{M}^{ij})$ are projected
   onto their `SinhSymTP` azimuthal-Fourier + meridian basis coefficients
   $\mathbf{c}_{\mathrm{in}}$ (discretization-invariant across input grids) and
   encoded by an $SO(2)$-equivariant spectral/attention branch network.

   To preserve **zero runtime spatial autograd** even when $\tilde{\gamma}_{ij} = \delta_{ij} + h_{ij}$
   varies across inputs, expand the inverse conformal metric density and Ricci
   scalar in an affine low-rank basis on the `SinhSymTP` grid:

   $$J \tilde{\gamma}^{ab}(\mathbf{x}; h) = J g_{\mathrm{flat}}^{ab}(\mathbf{x}) + \sum_{q=1}^{Q_h} \alpha_q(h) \, \delta G_q^{ab}(\mathbf{x}), \qquad J \tilde{R}(\mathbf{x}; h) = \sum_{q=1}^{Q_R} \beta_q(h) \, \delta R_q(\mathbf{x}).$$

   Because the spatial derivatives $\partial_a \Psi^{(s)}_{m,r}$ and
   $\partial_a \partial_b \Psi^{(s)}_{m,r}$ are precomputed once on the fixed
   meridian grid, applying the variable-coefficient operator
   $\mathcal{L}(h)\Psi = \partial_a(J \tilde{\gamma}^{ab}(h)\partial_b \Psi) - \frac{1}{8} J \tilde{R}(h)\Psi$
   still requires only batched tensor contractions, while the separable
   flat-space operator $J g_{\mathrm{flat}}^{ab}$ serves as a fast, exact
   mode-diagonal preconditioner.

### 5.3 Coupled multi-stage block-VarPro & Gauss--Seidel Schur solver

At each stage $s$, linearizing the coupled 4-field residual
$(J R_H, J R_{M,z}, J R_{M,+}, J R_{M,-})$ around $(u^{(<s)}, \mathbf{W}^{(<s)})$
yields a structured $4 \times 4$ field block system over azimuthal modes $m$:

- The flat-space principal part is **completely decoupled across azimuthal
  modes $m$** (and couples $W_z, W_+, W_-$ only within each fixed $m$ via
  $\nabla(\nabla \cdot \mathbf{W})$).
- Non-flat metric perturbations $h_{ij}$ and nonlinear $\psi^{-7}\tilde{A}^2$ /
  $\psi^6 \partial_j K$ terms couple only narrow $|\Delta m|$ bands and are
  resolved cleanly by azimuthal block Gauss--Seidel sweeps with row-blocked
  Householder QR+SVD, preserving the low memory footprint (`< 1 GB`) of
  `punctures_3d/multistage.py` for generating anchor solutions and performing
  optional query-time polish.

---

## 6. Blind Certification, Reproducibility, & Repository Contract

Every Horizon I and Horizon II package must uphold the Pinndorama scientific
and software contract (`AGENTS.md`):

- **Isolation:** Implement new packages under
  `src/pinndorama/solvers/punctures_3d_parametric/` and
  `src/pinndorama/solvers/constraints_3d_operator/` without altering the
  contracts of `toy_problem_1d`, `punctures_2d`, `punctures_2d_parametric`, or
  `punctures_3d`.
- **Precision & Checkpoints:** Enable JAX x64 end-to-end; preserve float64
  weights, trunk arrays, and residuals; write atomic non-pickle `.npz`
  checkpoints containing float64 arrays plus UTF-8 JSON metadata stored as a
  1D `uint8` array (`metadata_json`) with immutable physics/geometry/ansatz
  validation and parent SHA-256 lineage on resume.
- **Explicit Interfaces:** Keep physics, sampling domain, architecture, ansatz,
  and optimizer tolerances in versioned TOML files under `configs/`; allow only
  resolution, seed, optimizer step limits, output directory, and resume
  checkpoint as CLI overrides; require explicit paths for all artifacts and
  zero machine-specific defaults.
- **Blind Self-Certification & Post-Hoc Firewall:**
  - During development and training, certify generalization exclusively via
    **blind equation-only metrics** evaluated on held-out continuous parameter
    and field draws: off-grid volume-weighted $J R_H$ (and $J R_M^i$), outer
    Robin residual, all five `SinhSymTP` coordinate-identification checks for
    scalars and spin-weighted vectors, and consecutive-stage self-convergence
    $\|u^{(s)} - u^{(s-1)}\|_{L_2, \mathrm{rel}}$ (and
    $\|\mathbf{W}^{(s)} - \mathbf{W}^{(s-1)}\|_{L_2, \mathrm{rel}}$).
  - Run independent reference comparisons strictly **post-hoc** after freezing
    checkpoints: against `TwoPunctures` (via
    `src/pinndorama/solvers/punctures_3d/relative_l2_twopunctures.py`) for
    Horizon I, and against independent spectral CTT/XCTS reference solvers
    (e.g., SpEC / Elliptica / SXS initial-data benchmarks) for Horizon II.

---

## 7. Ordered Implementation Milestones

1. **M1 — 12D Quadratic-Form Bowen--York Meridian Source Tensorizer:**
   Implement the precomputed 2D meridian basis $(G_\pm, \mathbf{M}^{(m,\sigma)})$
   for arbitrary 3D raw Bowen--York $(m_\pm, \mathbf{P}_\pm, \mathbf{S}_\pm)$ at
   fixed `zPunc = b` and verify agreement to machine precision (`< 1e-14`)
   against `build_3d_background_and_source_terms` in
   `src/pinndorama/solvers/punctures_3d/operator.py` across random asymmetric,
   precessing, and boosted configurations.
2. **M2 — Horizon I Tier-1 Prototype (3--4D Aligned-Spin Operator):**
   Build `punctures_3d_parametric` with SVD-compressed multi-stage spatial
   trunks, float64 branch MLPs, two-phase blind training, atomic NPZ
   checkpointing, blind held-out certification, and post-hoc `TwoPunctures`
   multi-parameter sweeps (target `<= 1e-6` relative $L_2$).
3. **M3 — Horizon I Tier-2/3 Scaling (9--13D Precessing & Boosted BBH):**
   Add $SO(2)$-equivariant branch layers, physically normalized sampling bounds,
   batched GPU PDE refinement, and the optional 1-step query-time VarPro
   Stage-$S$ polish.
4. **M4 — Horizon II Stage A (Non-Flat $\tilde{\gamma}_{ij} = \delta_{ij} + h_{ij}$, $K = 0$ Decoupled CTT):**
   Implement the spin-weighted vector ansatz $(W_z, W_+, W_-)$, divergence-form
   3D Momentum operator $J R_M^i$, affine variable-metric decomposition
   $J \tilde{\gamma}^{ab}(h)$, and decoupled Momentum-then-Hamiltonian
   multi-stage solver/operator; validate on single and superposed Kerr--Schild
   initial data.
5. **M5 — Horizon II Stage B (Fully Coupled 4-Field CTT & 5-Field XCTS):**
   Enable spatially varying $K(\mathbf{x})$ with bidirectional
   Hamiltonian--Momentum coupling, coupled $4 \times 4$ block-VarPro / Schur
   stage solves, function-space spectral encoders for generic
   $(h_{ij}, K, \tilde{M}^{ij})$, and extension to the 5-equation XCTS system.
