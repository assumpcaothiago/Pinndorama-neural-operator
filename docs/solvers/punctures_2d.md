# Fixed 2D SinhSymTP solver

This is the publication-facing axisymmetric JAX solver. It trains in native
SinhSymTP coordinates with float64 arrays and the divergence-form regularized
Hamiltonian residual

```text
J R_H = d_0(J g^00 u_,0) + d_1(J g^11 u_,1)
        + J (ADD_times_AUU / 8) (psi_background + u)^(-7).
```

The total loss is the mean-square `J R_H` plus theta-parity regularity and the
scaled outer Robin condition `(1+r)(r du/dr + u)`. The network ansatz is
`u = raw / sqrt(1+r^2)`. Interior and polar coordinates are cell-centered;
parity and outer-boundary samples remain structured. Adam is followed by the
pinned full-JIT SSBroyden implementation shared under `vendor/ssbroyden/`.

The TOML fields `Nxx0` and `Nxx1` count cell-centered PINN collocation samples
in native SinhSymTP coordinates. They are not finite-difference grid sizes and
do not include ghost zones. Their optional CLI overrides are `--Nxx0` and
`--Nxx1`.

Run a checked-in paper configuration explicitly:

```bash
python -m pinndorama.solvers.punctures_2d.train \
  --config configs/punctures_2d/C002_w40d4.toml \
  --output-dir /path/to/run
```

Continuation uses only the clean-break NPZ schema:

```bash
python -m pinndorama.solvers.punctures_2d.train \
  --config configs/punctures_2d/C002_w40d4.toml \
  --output-dir /path/to/continued-run \
  --resume-checkpoint /path/to/checkpoint_final.npz
```

Immutable physics, geometry, architecture, dtype, and output ansatz are checked
on resume. Optimizer and collocation settings may change, and the child
checkpoint records its parent's SHA256. Legacy pickle checkpoints are not read.
Model leaves are stored as `leaf_000`, `leaf_001`, ... in Equinox dense-layer
weight/bias order, with weights shaped `(out_features, in_features)`.

Evaluate explicit native-coordinate points (`xx0 xx1`) without bundled data:

```bash
python -m pinndorama.solvers.punctures_2d.evaluate \
  --config configs/punctures_2d/C002_w40d4.toml \
  --checkpoint /path/to/checkpoint_final.npz \
  --coords /path/to/native_coords.txt \
  --output /path/to/predictions.txt
```

Compare a directory of final checkpoints with an authenticated three-dimensional
NRPyElliptic reference on one independent cell-centered grid:

```bash
OMP_NUM_THREADS=8 python -m pinndorama.solvers.punctures_2d.relative_l2_nrpy \
  --config configs/punctures_2d/C004_square_w40d4.toml \
  --grid-mode common \
  --Nxx0 760 \
  --Nxx1 760 \
  --radius 7.5 \
  --output /path/to/relative_l2_common.tsv \
  /path/to/checkpoint/root
```

Use `--grid-mode native` to evaluate each checkpoint on its own training grid.
In either mode, points from every required unique grid are concatenated and sent
to the canonical nine-point reader in one invocation. The native-grid reference
values are then reused across checkpoints with matching resolutions. The metric
is the volume-weighted relative `L2` norm, with weights
`sqrt(det(gamma_hat))*dxx0*dxx1`, restricted by default to `r<7.5M`.
Checkpoint inference uses the equivalent NumPy forward pass, so this
postprocessing command does not initialize JAX or require a GPU.

The default binary is
`reference_solvers/nrpyelliptic/nrpyelliptic_conformally_flat_symmetricID/NRPYELL_solution.bin`.
Its authenticated `NRPYELL_solution.reference.toml` must be stored beside it.
Create that metadata after generating the binary:

```bash
python -m pinndorama.reproducibility.create_reference \
  --binary reference_solvers/nrpyelliptic/nrpyelliptic_conformally_flat_symmetricID/NRPYELL_solution.bin \
  --solver-config configs/punctures_2d/C004_square_w40d4.toml \
  --output reference_solvers/nrpyelliptic/nrpyelliptic_conformally_flat_symmetricID/NRPYELL_solution.reference.toml
```

The binary, authenticated reference metadata, interpolation scratch files, and
result TSV are analysis artifacts and are not part of the source distribution.

Generate seed-resolved and aggregate convergence figures from a common-grid
comparison TSV:

```bash
python -m pinndorama.solvers.punctures_2d.plot_relative_l2_convergence \
  --input /path/to/relative_l2_common.tsv \
  --output-prefix /path/to/c004_convergence
```

The plotting command requires one coherent common evaluation grid and rejects
mixed reference hashes, radii, sample counts, or incomplete seed sets. It writes
seed-curve and median/interquartile figures as PDF and PNG, together with a
per-resolution summary TSV and a JSON provenance record. These generated files
are analysis artifacts and remain outside the source repository.

The checked-in single-stage configs capture C002 `w40d4`, C002 `70x70 w40d4`,
C002 `w60d10`, and the C004 square-grid `w40d4` anchor. They contain only the
upstream `zPunc` separation model.

## Multi-stage sequential cascade

For fast, high-precision local solves, `punctures_2d` also supports a sequential
multi-stage additive cascade (`schema_version = 3` TOML configurations and
`schema_version = 2` atomic NPZ checkpoints) solving the exact same governing
divergence-form Hamiltonian constraint `J R_H = 0`, native `SinhSymTP` map,
pinned `zPunc` Bowen--York source terms, `smooth_inverse_radius` ansatz, polar
axis regularity, and scaled outer Robin boundary condition `(1 + r)(r u_r + u) = 0`.

### Formulation and numerical optimizations

1. **Cancellation-free algebraic operators (`operator.py`):** Expanding the
   axisymmetric orthogonal `SinhSymTP` divergence-form operator under
   `u = f / sqrt(1 + r^2)` uses the exact flat-space Euclidean identity
   `div(J g^ij d_j (1 + r^2)^(-1/2)) = -3 J (1 + r^2)^(-5/2)` together with
   overflow-free hyperbolic metric factors and the cancellation-free outer Robin
   form `(1 + r)(r u_r + u) = (1 + r)(r (1 + r^2)^(-1/2) f_r + (1 + r^2)^(-3/2) f)`.
   This eliminates 12-digit large-radius floating-point cancellation at `r = AMAX`
   and removes nested scalar autodiff calls in favor of vectorized analytic 2-jets
   `(f, f_,0, f_,00, f_,1, f_,11)`.

2. **Residual-scaled additive stages with exact axis and polar parity:** The raw
   field is represented as a sum of sequentially frozen neural stages,

   ```text
   f_raw^(K)(xx0, xx1) = sum_{k=0}^{K-1} eps_k W_k Phi_k(xx0, xx1; theta_k),
   u^(K)(xx0, xx1) = f_raw^(K)(xx0, xx1) / sqrt(1 + r(xx0, xx1)^2).
   ```

   Because any axisymmetric scalar in `SinhSymTP` is even under both `xx0 -> -xx0`
   (the inter-puncture z-axis segment) and reflections across `xx1 = 0` and
   `xx1 = pi`, each stage enforces both symmetries identically to machine zero
   (`theta_inner_parity_loss = 0`) while retaining both even and odd `cos(m xx1)`
   harmonics for unequal puncture spins (`S0_z != S1_z`):
   - `tapered_cosine_rf_tanh`: hyperbolic-cross tensor basis combining
     `xx0`-even reflected radial `tanh` features
     `0.5 * (tanh(w_j xx0 + b_j) + tanh(-w_j xx0 + b_j))` with `cos(m xx1)`
     harmonics. Low harmonics `0 <= m <= m_full` pair with all `1 + n_core + n_outer`
     radial features, while puncture-localized high harmonics `m_full < m <= m_max`
     pair with the `1 + n_core` core radial features. Setting optional
     `radial_basis = "overlap"` caps radial transition slopes to the local
     center spacing (`w_j <= 1.35 / dc`) and extends smooth outer coverage up to
     `xx0 = 0.76`, eliminating mid/far-field picket-fence gaps (while omitted
     or `radial_basis = "legacy"` preserves historical `C005`/`C006` behavior).
   - `rf_tanh_2d`: non-separable 2D polar-even `tanh` ridge features in
     `(xx0, cos(xx1))`, symmetrized in `xx0 -> -xx0`.

3. **Axis-balanced row weighting (`loss.residual_weighting`):** Because every
   term in `J R_H` vanishes on both the polar rays (`sin(xx1) -> 0`) and the
   inter-puncture focal line (`xx0 -> 0`), `loss.residual_weighting` supports
   `"sqrt_axis_balanced"` (`1 / sqrt(max(sin(xx1), 1e-6))`),
   `"cylindrical_axis_balanced"`
   (`1 / sqrt(max(tanh(xx0 / SINHWAA), 1e-4) * max(sin(xx1), 1e-6))`),
   `"axis_balanced"`, and `"unweighted"`.

4. **QR+SVD Variable Projection, nonlinear refinement, 2D anti-aliasing, and blind self-certification:**
   Frozen-trunk stages (`freeze_trunk = true`, `optimizer = "varpro"`) solve
   exact analytical-Jacobian damped Gauss--Newton steps via column-scaled reduced
   QR followed by an `M x M` SVD, enforcing `eps_k * ||W_k||_inf <= max_stage_amplitude`,
   positivity `psi_background + u > 0`, and an equation-only disjoint 2D midpoint
   holdout guard (`training.anti_alias_guard = true`). Trainable-trunk stages
   (`freeze_trunk = false`) support both `optimizer = "varpro_lm"` (column-scaled
   Levenberg--Marquardt) and `optimizer = "ssbroyden"` (via the pinned shared
   runtime under `vendor/ssbroyden/`). After every stage, training logs and stores
   equation-only blind self-certification diagnostics: consecutive-stage
   volume-weighted self-convergence `||u^(k) - u^(k-1)||_{L2,rel}` on `r < 7.5M`,
   `r < 50M`, and the full domain, alongside regional and operator-normalized
   off-grid PDE residuals.

### Multi-stage training, continuation, and evaluation

Checked-in multi-stage configurations under `configs/punctures_2d/` solve the
same unequal-spin binary-puncture problem as `C002` and `C004`:

- `configs/punctures_2d/C005_multistage_5stage.toml` (5-stage high-precision
  local cascade up to `384x168`, `m_max = 64`)
- `configs/punctures_2d/C006_multistage_hybrid_4stage.toml` (fast 4-stage local
  cascade up to `256x112`, `m_max = 46`)
- `configs/punctures_2d/C007_multistage_overlap_5stage.toml` (5-stage overlap
  radial basis + `cylindrical_axis_balanced` weighting up to `384x168`, `m_max = 64`)

They use the exact same CLI training, continuation, evaluation, and NRPyElliptic
comparison commands as the single-stage configurations:

```bash
python -m pinndorama.solvers.punctures_2d.train \
  --config configs/punctures_2d/C005_multistage_5stage.toml \
  --output-dir /path/to/c005_run

python -m pinndorama.reproducibility.evaluate punctures-2d \
  --config configs/punctures_2d/C005_multistage_5stage.toml \
  --checkpoint /path/to/c005_run/checkpoint_final.npz \
  --coords /path/to/native_coords.txt \
  --output /path/to/predictions.txt

python -m pinndorama.solvers.punctures_2d.relative_l2_nrpy \
  --config configs/punctures_2d/C005_multistage_5stage.toml \
  --nrpy-binary /path/to/NRPYELL_solution.bin \
  --grid-mode common \
  --Nxx0 760 \
  --Nxx1 760 \
  --radius 7.5 \
  --output /path/to/relative_l2_c005.tsv \
  /path/to/c005_run/checkpoint_final.npz
```

Multi-stage NPZ checkpoints (`schema_version = 2`) store contiguous float64
leaves `leaf_{2k}` (`W_k`) and `leaf_{2k+1}` (`theta_k`) alongside UTF-8 JSON
metadata in `metadata_json`. Passing `--resume-checkpoint` with an intermediate
`checkpoint_stage_XX.npz` validates immutable geometry, physics, ansatz, and
prefix stage structure, records `parent_checkpoint_sha256`, and trains only the
remaining stages.

To benchmark 2D checkpoints (single-stage or multi-stage), `NRPyElliptic`
binaries, and coarser `TwoPunctures` binaries together against an authenticated
`TwoPunctures` spectral reference on the same volume-weighted `SinhSymTP` grid:

```bash
python -m pinndorama.solvers.punctures_2d.relative_l2_twopunctures \
  --config configs/punctures_2d/C005_multistage_5stage.toml \
  --tp-binary /path/to/tp_80x80x4.bin \
  --nrpy-binary /path/to/NRPYELL_solution.bin \
  --grid-mode common \
  --Nxx0 760 \
  --Nxx1 760 \
  --radius 7.5 \
  --output /path/to/relative_l2_vs_twopunctures.tsv \
  /path/to/c005_run/checkpoint_stage_0*.npz
```
