# Publication 3D SinhSymTP PINN

This directory contains the publication-facing float64 JAX solver for the
three-dimensional conformally flat Hamiltonian constraint in native SinhSymTP
coordinates.

The retained objective is

```text
loss = mean((J R_H)^2)
     + theta-axis regularity
     + phi periodicity
     + scaled outer Robin
```

`J R_H` is evaluated directly in divergence form. The network is a `tanh` MLP
on `(xx0, xx1, xx2)` with the fixed smooth ansatz
`raw_MLP / sqrt(1 + r^2)`. The source is the upstream NRPy Bowen--York
two-puncture model with punctures separated only along the z axis.

## Reproducing the publication stages

Fresh C04 training:

```bash
python -m pinndorama.solvers.punctures_3d.train \
  --config configs/punctures_3d/C04.toml \
  --output-dir runs/C04
```

C05 is a continuation with two-zone `xx0` sampling and therefore requires the
C04 checkpoint explicitly:

```bash
python -m pinndorama.solvers.punctures_3d.train \
  --config configs/punctures_3d/C05.toml \
  --output-dir runs/C05 \
  --resume-checkpoint runs/C04/checkpoint_final.npz
```

Only collocation resolution, seed, Adam length, and SSBroyden length may be
overridden on the command line. `Nxx0`, `Nxx1`, and `Nxx2` count
cell-centered native-coordinate PINN samples and do not include
finite-difference ghost zones; their overrides are `--Nxx0`, `--Nxx1`, and
`--Nxx2`. Geometry, physics, architecture, ansatz, loss, sampling rule, and
optimizer tolerances live in TOML and are validated before training.

For C05, the radial samples are 236 cell centers on `[0,0.5]` and 20 on
`[0.5,1]`, with spacings `0.5/236` and `0.5/20`. The interface is not a
residual sample, and no single global radial spacing describes this grid.

The polar matching samples are separate from the residual grid: both C04
and C05 use endpoint-inclusive uniform `xx0` on `[9e-4,1]` and `delta` on
`[1e-5,0.1]`, including `delta=0.1`. Their azimuthal samples are uniform
without a duplicated endpoint. Cell centering of the residual grid does not
imply cell centering of the boundary samples.

## Checkpoints and evaluation

Checkpoints are atomic NPZ files. Parameters use the stable order
`leaf_000=W0, leaf_001=b0, ...`, with dense weights stored in Equinox
`(out_features, in_features)` order; `metadata_json` is a UTF-8 JSON document
stored as a one-dimensional `uint8` array. No pickle is used. A continuation
validates the checkpoint's dtype, architecture, geometry, physics, and ansatz
and records the SHA256 of its parent checkpoint.

Evaluate on explicit native-coordinate arrays (`xx0`, `xx1`, `xx2`):

```bash
python -m pinndorama.solvers.punctures_3d.evaluate \
  --config configs/punctures_3d/C04.toml \
  --checkpoint runs/C04/checkpoint_final.npz \
  --coords native_xx_points.txt \
  --output solution.txt
```

Coordinates may instead be an NPZ containing exactly `xx0`, `xx1`, and `xx2`.
The evaluator validates the checkpoint against the supplied scientific TOML
and writes `xx0 xx1 xx2 x y z u_nn`; it has no cluster paths or scheduler
assumptions.

The runtime environment must provide NumPy, SymPy, JAX with float64 enabled,
Optax, Equinox, Lineax, JAXTyping, and Typing Extensions. The vendored
Optimistix `pyproject.toml` records its compatibility bounds; accelerator- and
cluster-specific JAX installation belongs to the external workflow.

## Optimizer provenance

The shared SSBroyden implementation is vendored in `vendor/ssbroyden/`. Its
historical source gitlink was
`4c87785c68f0fec6b09000f474daef76fb181eea`; the accepted-state loss reuse is
the local patch recorded by Pinndorama commit `0010580`. See the vendored
README and `VENDORED_FROM.md` for citations. The SSBroyden add-on and nested
Optimistix code use the Apache-2.0 license.

## Multi-stage 3D azimuthal-Fourier cascade

For fast, high-precision 3D solves without axis singularities or boundary
penalty losses, `punctures_3d` also supports a sequential multi-stage additive
cascade (`schema_version = 3` TOML configurations and `schema_version = 2`
atomic float64 NPZ checkpoints) solving the exact same 3D divergence-form
Hamiltonian constraint `J R_H = 0`, native `SinhSymTP` coordinate map, pinned
`zPunc` Bowen--York source model, `smooth_inverse_radius` ansatz, and scaled
outer Robin boundary condition `(1 + r)(r u_r + u) = 0`.

### Formulation and numerical properties

1. **Exact satisfaction of all five `SinhSymTP` coordinate identifications:**
   In `azimuthal_fourier_rf_tanh` and `rf_tanh_3d` stages, each azimuthal
   harmonic `m >= 1` carries the parity-minimal prolate cylindrical
   direction-cosine factor
   `gamma_{p(m)}(xx0, xx1) = ((A(xx0) / sqrt(A(xx0)^2 + b^2)) * sin(xx1))^{p(m)}`
   with `p(0) = 0`, `p(m) = 1` for odd `m`, and `p(m) = 2` for even `m >= 2`,
   multiplying `{cos(m xx2), sin(m xx2)}`, polar `cos(k xx1)` harmonics, and
   `xx0`-even reflected radial `tanh` features. This enforces:
   - focal-segment reflection `u(-xx0, xx1, xx2) = u(xx0, xx1, xx2 + pi)`,
   - polar-axis identifications across `xx1 = 0` and `xx1 = pi` with `xx2 -> xx2 + pi`,
   - `C^infinity` azimuthal periodicity at `xx2 = +-pi` (both values and
     derivatives `d_xx2 u`),
   identically to machine zero with zero boundary-penalty losses while avoiding
   high-`m` underflow near the punctures.

2. **Cancellation-free and algebraically axis-regularized 3D operators (`operator.py`):**
   Expanding the 3D `SinhSymTP` divergence-form operator under
   `u = f / sqrt(1 + r^2)` eliminates large-radius `r^4` float64 cancellation
   via `div(J g^ij d_j (1 + r^2)^(-1/2)) = -3 J (1 + r^2)^(-5/2)`, and
   algebraically cancels the `1 / (A(xx0) * sin(xx1))` coordinate singularity in
   `J g^22 d_22 u` against `gamma_{p(m)}`, remaining finite even on `xx0 = 0` and
   `xx1 in {0, pi}`. Because `psi_background` is `xx2`-independent and
   `ADD_times_AUU` for arbitrary 3D z-axis Bowen--York momenta and spins is an
   exact degree-2 trigonometric polynomial in `xx2`, the source is decomposed
   to machine precision from 5 uniform azimuthal samples.

3. **Azimuthal Gauss--Seidel QR+SVD Variable Projection and blind self-certification:**
   Frozen-trunk `azimuthal_fourier_rf_tanh` stages (`freeze_trunk = true`,
   `optimizer = "varpro"`) sweep across azimuthal wavenumbers in Gauss--Seidel
   order (`m = 0, 2, 4, ...` then `1, 3, 5, ...`), project the live 3D nonlinear
   residual onto each active `m`, solve one shared row-blocked Householder
   QR+SVD factorization across `cos(m xx2)` and `sin(m xx2)` using the diagonal
   `phi`-weighted Newton potential, and accept steps against the full 3D
   nonlinear residual, a physical increment bound `max |Delta u| <= max_stage_amplitude`,
   and a disjoint 3D midpoint holdout (`training.anti_alias_guard = true`) via
   memory-free separable tensor contractions. Trainable-trunk `rf_tanh_3d`
   stages (`freeze_trunk = false`) support both `varpro_lm` and vendored
   `ssbroyden`. Every stage records blind equation-only diagnostics: off-grid 3D
   `J R_H`, all five coordinate-identification checks (including `C^1`
   `d_xx2 u` periodicity), outer Robin error, and consecutive-stage volume-weighted
   self-convergence `||u^(k) - u^(k-1)||_{L2,rel}` inside `r < 15M`.

### Multi-stage 3D training, evaluation, and post-hoc TwoPunctures comparison

The checked-in configuration `configs/punctures_3d/C06_multistage_3d.toml`
solves the exact GW150914 3D binary-puncture problem of `C04.toml` and `C05.toml`
using the same CLI entrypoints:

```bash
python -m pinndorama.solvers.punctures_3d.train \
  --config configs/punctures_3d/C06_multistage_3d.toml \
  --output-dir /path/to/c06_run

python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config configs/punctures_3d/C06_multistage_3d.toml \
  --checkpoint /path/to/c06_run/checkpoint_final.npz \
  --coords /path/to/native_coords_3d.txt \
  --output /path/to/predictions_3d.txt
```

Passing `--resume-checkpoint /path/to/c06_run/checkpoint_stage_00.npz` validates
immutable geometry, physics, ansatz, and prefix stage descriptors, records
`parent_checkpoint_sha256`, and trains only the remaining stages.

To benchmark 3D checkpoints (single-stage or multi-stage), 3D `NRPyElliptic`
binaries, or coarser 3D `TwoPunctures` binaries against an authenticated 3D
`TwoPunctures` spectral reference on a common cell-centered `SinhSymTP` grid
(default `256x256x64` inside `r < 15M`):

```bash
python -m pinndorama.solvers.punctures_3d.relative_l2_twopunctures \
  --config configs/punctures_3d/C06_multistage_3d.toml \
  --tp-binary /path/to/tp_48x48x24.bin \
  --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 15.0 \
  --output /path/to/relative_l2_3d_vs_twopunctures.tsv \
  /path/to/c06_run/checkpoint_stage_0*.npz \
  /path/to/c06_run/checkpoint_final.npz
```

### Parametric mass-ratio operator (schema 5)

`G12_mass_ratio.toml` trains one set of weights over the bare-mass ratio
`q = bare_mass_0 / bare_mass_1` in [1, 2]. The total bare mass, separation,
momenta and spins come from the GW150914 configuration. Three spherical
charts supply the spatial quadrature. The field uses global SinhSymTP
coordinates. Each stage fits a single shared matrix connecting the mass-ratio
branch to its spatial Fourier trunk. The fit uses the Hamiltonian residual
and the outer Robin condition for all training ratios.

From the repository root with the project environment active:

```bash
export PYTHONPATH=src JAX_ENABLE_X64=true
python -m pinndorama.solvers.punctures_3d.train \
  --config configs/punctures_3d/G12_mass_ratio.toml --output-dir /path/to/mass-family
python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config configs/punctures_3d/G12_mass_ratio.toml \
  --checkpoint /path/to/mass-family/checkpoint_final.npz \
  --mass-ratio 1.37 --coords /path/to/native_points.txt --output /path/to/field.txt
```

Inference takes the requested ratio and native coordinates and evaluates the
stored network directly. To resume a fit, pass the completed stage or sweep
checkpoint to the same training command with `--resume-checkpoint`. The sweep
checkpoint contains the active readout, frozen prefixes and completed sweep
index. Each sweep uses the entire deterministic parameter batch.

To score every saved stage against a TwoPunctures binary generated at the
same mass ratio, use the field scorer below. The example uses the GWJ-033
primary checkpoint and sealed reference. It reports physical-volume-weighted
errors on the historical C06 grid for the full domain, the inner region,
both cores, both overlaps and the near exterior. The JSON output records
the integrated source and the angle-averaged outer flux for each stage.

```bash
run=runs/gwj/GWJ-033
python -m pinndorama.solvers.punctures_3d.mass_ratio_score \
  --config configs/punctures_3d/G12_mass_ratio.toml \
  --region-config configs/punctures_3d_multipatch/GWJ14_c06_profile.toml \
  --checkpoint "$run/job-49977418/primary/output/checkpoint_final.npz" \
  --q 1.79 --tp-binary "$run/reference/bare_q_1.79.bin" \
  --tp-reference-config "$run/reference/bare_q_1.79.tp_reference.toml" \
  --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 \
  --output /path/to/field_errors.tsv --flux-output /path/to/flux.json
```

### Quasi-circular target-mass operator (schema 6)

The G13 operator takes eight NRPyPN inputs. In order, they are the heavy-to-light ratio of individual target ADM masses, full coordinate separation in total-mass units, the light hole's three dimensionless spin components, and the heavy hole's three spin components. Both spins use the instantaneous NRPyPN orbital frame. The two individual masses sum to one. In the solver frame the heavy puncture is at positive z and the light puncture at negative z. The separation sets both the distance between punctures and the focal scale of the SinhSymTP chart.

The network returns the regular field and two bare masses. It evaluates the physical field at both foci and solves the two puncture ADM equations algebraically. Training uses those masses in the nonlinear Hamiltonian residual, including their change during the monopole update. The spatial derivatives hold the two masses fixed within each binary. No reference fields or reference masses enter the fit. Inference uses the saved branch and trunk and requires no PN checkout, momentum table or iterative mass solve.

Prepare the training momenta once from the NRPyPN revision declared in the chosen configuration. Substitute the explicit path to that checkout in the first command. The public trainer checkpoints each completed Fourier stage; pass a stage checkpoint back with `--resume-checkpoint` to continue.

For large parameter tables, `pn_inputs --method compiled` evaluates the same pinned symbolic expressions with common subexpressions shared within each momentum. It accepts full spin vectors and uses the computed tangential momentum in the radial expression. The default `upstream` method retains the original floating-point substitution order. When extending an existing table, pass `--reuse-table OLD_TABLE.json` and a distinct output path. Matching inputs reuse their exact stored momenta, which preserves the shared-row identity required by checkpoint evaluation. The output authenticates the selected method, previous table hash and reused-row count separately from the orbital source. For repeated individual queries, `pn_inputs.momentum_evaluator(checkout, expected_revision=revision)` returns the reusable compiled callable and its source provenance.

```bash
export PYTHONPATH=src JAX_ENABLE_X64=true
cfg=configs/punctures_3d/G13_pn_target.toml
run=runs/gwj/GWJ-036
python -m pinndorama.solvers.punctures_3d.pn_inputs \
  --config "$cfg" --nrpypn-checkout /path/to/nrpypn --output "$run/pn_train.json"
python -m pinndorama.solvers.punctures_3d.train \
  --config "$cfg" --output-dir "$run/output"
python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config "$cfg" --checkpoint "$run/output/checkpoint_final.npz" \
  --pn-inputs 1.253 9.95 0.003 -0.004 -0.453 0.004 0.002 0.303 \
  --coords /path/to/native_points.txt --output /path/to/prediction.txt
```

Each output row contains the three native coordinates, three Cartesian coordinates, the field, and the two bare masses in heavy/light order. The same masses apply to every point of that binary. The Python equivalent is `pn_model.predict(cfg, stages, inputs, points)`, which returns named arrays `field` and `bare_masses`. The G13 box and all 28 pairwise branch terms are specified in the [training configuration](../../configs/punctures_3d/G13_pn_target.toml).

For an independent comparison prepare a separate PN table for the binaries being evaluated. The JSON input is an array of rows in the same eight-parameter order. With the project environment active and the standalone reference executable built, run the following for row zero.

```bash
python -m pinndorama.solvers.punctures_3d.pn_inputs \
  --config "$cfg" --nrpypn-checkout /path/to/nrpypn --inputs /path/to/cases.json \
  --output "$run/pn_eval.json"
python -m pinndorama.reproducibility.pn_reference \
  --config "$cfg" --pn-table "$run/pn_eval.json" --case-index 0 \
  --tp-solver /path/to/tp_solver --output "$run/case0.bin" \
  --reference-output "$run/case0.tp_reference.toml" --npoints-A 60 --npoints-B 60 --npoints-phi 28
python -m pinndorama.solvers.punctures_3d.pn_score \
  --config "$cfg" --checkpoint "$run/output/checkpoint_final.npz" \
  --pn-table "$run/pn_eval.json" --case-index 0 --tp-binary "$run/case0.bin" \
  --tp-reference-config "$run/case0.tp_reference.toml" \
  --reference-report "$run/case0.pn_target.json" --output "$run/case0.tsv" \
  --summary "$run/case0.json" --time-forward
```

TwoPunctures starts with zero regular field and uses the target masses as initial bare-mass guesses. The comparison binds both runs to the same orbital inputs, source revision, momenta, raw spins and separation. The TSV records every saved prefix on the historical 256 × 256 × 64 grid. The summary reports the errors in both bare masses, the ADM mass identities, the integrals of flux and source, and timings. The bare-mass errors use the independent converged values from the spectral binary.

To check equation convergence while a reference solve is running, evaluate the zero field and all checkpoint prefixes on the same shifted 83 × 73 × 43 native spatial grid. The report gives the weighted interior and Robin norms and the combined norm divided by its zero-field value for each binary. It reconstructs the Bowen–York source in Cartesian coordinates.

```bash
python -m pinndorama.solvers.punctures_3d.pn_residual_audit \
  --config "$cfg" --checkpoint "$run/output/checkpoint_final.npz" \
  --pn-table "$run/pn_eval.json" --case-index 0 1 --output "$run/residual_audit.json"
```

### Four-input aligned-spin amplitude experiment

The four inputs are the heavy-to-light target mass ratio, full separation in total-mass units, and the two signed dimensionless spin components along the orbital angular momentum (light hole first). The four transverse components are zero. The experiment freezes a G13 checkpoint and fits a 35-coefficient parameter branch to the integrated Hamiltonian equation at 256 Latin-hypercube binaries. Its scale multiplies the regular field before the operator reconstructs both bare masses from the two focus values. The unscaled parent supplies all spatial and angular structure. Training requires the original parent training table at its configured path. Forward evaluation requires the parent weights and aligned head.

With the same G13 `cfg`, frozen parent checkpoint `parent`, output directory `aligned`, and explicit upstream checkout `pn_checkout`, run:

```bash
export PYTHONPATH=src JAX_ENABLE_X64=true
for split in training validation; do
  python -m pinndorama.solvers.punctures_3d.pn_inputs \
    --config "$cfg" --nrpypn-checkout "$pn_checkout" --aligned-split "$split" \
    --output "$aligned/$split.json"
done
python -m pinndorama.solvers.punctures_3d.pn_aligned_train \
  --config "$cfg" --parent "$parent" --train-table "$aligned/training.json" \
  --validation-table "$aligned/validation.json" --output-dir "$aligned/output"
python -m pinndorama.solvers.punctures_3d.pn_aligned_head \
  --config "$cfg" --parent "$parent" --checkpoint "$aligned/output/checkpoint_final.npz" \
  --inputs 1.253 9.95 -0.453 0.303 --coords /path/to/native_points.txt --output "$aligned/field.txt"
```

During training the scalar target for each binary equates the outer flux to the integrated Hamiltonian source, recomputing both bare masses as the scale varies. The validation table contains 32 independent parameter tuples and uses a finer spatial integration rule. The checkpoint evaluates the learned scale directly. Add `--aligned-head "$aligned/output/checkpoint_final.npz"` to the `pn_score` command above to compare both the frozen parent and the four-input model to a matching aligned-spin reference. The independent `pn_flux_audit` module also accepts the G13 config, parent checkpoint, PN table, case index and output path as in the residual audit, with a single case index per call.

### Wide aligned-spin field operator

G15 takes target mass ratio, signed light-hole spin and signed heavy-hole spin. The spins are parallel or antiparallel to the orbital angular momentum. The training domain is `1 ≤ q ≤ 10` and `−0.9 ≤ χ ≤ 0.9` independently for each hole, with full separation fixed at 10 total target masses. The trainer projects per-binary nonlinear equation updates into a shared branch and checks its predicted field against the equation on all 283 training binaries before freezing each stage. Independent TwoPunctures runs provide field and bare-mass evaluation data.

From the repository root, set `pn_checkout` to the local checkout of the pinned NRPyPN revision and `coords` to a three-column native-coordinate text file. The output includes the regular field and both derived bare masses, heavy first.

```bash
export PYTHONPATH=src JAX_ENABLE_X64=true
cfg=configs/punctures_3d/G15_wide_aligned.toml
run=runs/gwj/GWJ-038
python -m pinndorama.solvers.punctures_3d.pn_inputs \
  --config "$cfg" --nrpypn-checkout "$pn_checkout" --output "$run/pn_train.json"
python -m pinndorama.solvers.punctures_3d.train \
  --config "$cfg" --output-dir "$run/wide_output"
python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config "$cfg" --checkpoint "$run/wide_output/checkpoint_final.npz" \
  --pn-inputs 4 0.45 -0.6 --coords "$coords" --output "$run/wide_field.txt"
```

For a partial allocation, pass `--resume-checkpoint "$run/wide_output/checkpoint_partial.npz"` to the same training command. This archive contains the accepted prefix and the completed proposals of the active stage. For a per-stage accuracy comparison, select `checkpoint_stage_NN.npz`. The files ending in `_proposals.npz` are training archives.

For the G16 core with total-field-relative Fourier fitting, use `configs/punctures_3d/G20_wide_core_relative_fourier.toml`. Its optional schema-8 setting `fourier_projection = "relative_total_field"` gives each binary an inverse-norm weight based on its proposed total physical field at 63 common probes, including both foci. The calculation includes the frozen core, every accepted Fourier correction and the new local proposal. The shared nonlinear acceptance check uses the original three-patch equation on every binary. The default projection is uniform. A completed G16 core checkpoint can initialize G20 through `--resume-checkpoint`. Rolling partial archives require their original configuration. The saved Fourier stage records the projection rule and weight range.

G21 extends the same physical family to 411 training binaries. It appends 16 stratified inputs on each of the six parameter-box faces, plus 32 over log mass ratio with both signed spins in [−0.3, 0.3]. Its first 283 parameters match G20 exactly. Prepare its momentum table with the same pinned source. To reuse the independent cold fits for that prefix, supply the source configuration and its complete stage-one proposal archive. The importer checks every original parameter, momentum and spatial configuration, records provenance on the imported rows and writes a new partial. The trainer fits the remaining cases and projects the complete design into a new shared core.

```bash
source_cfg=configs/punctures_3d/G16_wide_core.toml
cfg=configs/punctures_3d/G21_wide_core_parameter_refinement.toml
python -m pinndorama.solvers.punctures_3d.pn_refine_design \
  --source-config "$source_cfg" --config "$cfg" \
  --core-proposals "$run/h100_hybrid/checkpoint_stage_01_proposals.npz" \
  --output "$run/g21_core_prefix.npz"
python -m pinndorama.solvers.punctures_3d.train \
  --config "$cfg" --resume-checkpoint "$run/g21_core_prefix.npz" \
  --output-dir "$run/g21_operator"
```

The independent physics validation panel contains 32 interior binaries and 32 binaries on each mass-ratio face. PCG64 seed 150940 generates distinct Latin hypercubes in log mass ratio and signed spins. Preparation verifies that all 96 inputs are disjoint from the training inputs and the TwoPunctures query table. The panel can be reused for G16 at the same separation and parameter bounds.

```bash
python -m pinndorama.solvers.punctures_3d.pn_validation_panel prepare \
  --config "$cfg" --nrpypn-checkout "$pn_checkout" --exclude-pn-table "$run/pn_eval.json" \
  --output "$run/pn_validation96.json"
python -m pinndorama.solvers.punctures_3d.pn_validation_panel score \
  --config "$cfg" --checkpoint "$run/wide_output/checkpoint_final.npz" \
  --panel-table "$run/pn_validation96.json" --exclude-pn-table "$run/pn_eval.json" \
  --output "$run/wide_panel_score.json"
```

The score measures each saved prefix on the shifted 83 × 73 × 43 native grid. It reports the distribution of the nonlinear residual relative to the zero field, both bare masses, the minimum conformal factor, and extrema of the regular field. TwoPunctures field accuracy is measured separately.

To check the four signed spin limits, add `--panel-type spin-faces` to both panel commands above and choose a separate table and score file. This panel fixes the light or heavy spin at each of its two endpoints in turn. Each of the four faces has 24 independently stratified mass ratios and companion spins. The design uses log mass ratio and PCG64 seed 150942. The scorer checks the inputs against the training design, the excluded evaluation table and the original 96-binary panel. Its per-face summaries retain the individual cases, including the worst residual and the minimum conformal factor.

### Learned parameter branch and frozen-feature corrections

The learned branch fits 49 tanh units together with a degree-four Legendre basis. Variable projection optimizes the hidden features using the local physics proposals' regular fields at 63 common native probes. The readout then fits every spatial coefficient using the chosen features. Both fits weight each binary by its inverse field norm. Full nonlinear and Robin residuals on all training binaries determine the stage scale.

```bash
python -m pinndorama.solvers.punctures_3d.pn_learned_branch \
  --config "$cfg" --parameter-design configs/punctures_3d/GWJ042_trainable_parameter_branch.toml \
  --spatial-checkpoint "$run/wide_output/checkpoint_stage_01.npz" \
  --proposals "$run/wide_output/checkpoint_stage_01_proposals.npz" \
  --output-dir "$run/learned_branch"
python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config "$cfg" --checkpoint "$run/learned_branch/checkpoint_final.npz" \
  --pn-inputs 4 0.45 -0.6 --coords "$coords" --output "$run/learned_field.txt"
```

The resulting checkpoint contains the fitted hidden weights, spatial readout, spatial trunk and stage scale. It can also be scored with the existing TwoPunctures, residual, and 96-binary panel commands. The archived first-stage proposals and the old fixed-branch checkpoint are used during training only.

Continue from that learned field with the ordinary trainer.

```bash
python -m pinndorama.solvers.punctures_3d.train \
  --config "$cfg" --resume-checkpoint "$run/learned_branch/checkpoint_final.npz" \
  --output-dir "$run/learned_corrections"
```

At each training binary the new spatial fit starts from the full prediction of every accepted stage. The learned parameter features stay frozen. Each new head fits the local corrections with inverse-norm weights computed from the proposed **total** regular field at the same 63 probes. The trainer checks this regression directly in field values and tests candidate step sizes on both nonlinear three-patch grids for every training binary. A checkpoint records the accepted fraction, per-case residuals, the proposal archive digest and a digest for each frozen stage. In an interrupted run, pass the correction directory’s `checkpoint_partial.npz` to `--resume-checkpoint` to reuse its completed per-case fits.
