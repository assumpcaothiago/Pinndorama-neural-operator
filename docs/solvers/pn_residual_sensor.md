# Residual-conditioned aligned-spin operator

The GWJ-040R experiment trains a JAX float64 branch on the 283-binary, fixed-separation G16 design. For each query it contracts the frozen core and evaluates its analytic Cartesian Hamiltonian defect at 60 points. Each puncture has five directions at six radii scaled by its target mass. The branch combines the original 84 Legendre functions with 32 principal components of the sampled defect. The two orbital momenta used inside these probes come from a linear fit to NRPyPN training momenta. The training Hamiltonian and all validation equations retain the original NRPyPN values.

Start with a completed G16 core and the archived proposals from its first Fourier fit. Supply the directory containing those two files as `source` below. Supply a separate output directory as `run`. The trainer writes `checkpoint_final.npz` and one immutable checkpoint per completed stage.

```bash
cfg=configs/punctures_3d/G16_wide_core.toml
branch=configs/punctures_3d/GWJ040R_residual_sensor.toml
python -m pinndorama.solvers.punctures_3d.pn_sensor_train \
  --config "$cfg" --branch-config "$branch" \
  --resume-checkpoint "$source/checkpoint_stage_01.npz" \
  --proposals "$source/checkpoint_stage_02_proposals.npz" --output-dir "$run"
```

A continuation fits one new Fourier correction. At every training binary, the trainer computes the current shared field and both predicted bare masses from the saved sensor branch. It fits a new local readout on this frozen prefix, and regresses those proposals on the same 116 branch features with inverse proposed-total-field weighting. A full nonlinear check on the original and shifted three-patch grids selects a shared stage scale. Each atomic node file records the frozen parent, case and stage. Rerun the identical command to reuse intermediate proposals after an interruption.

```bash
python -m pinndorama.solvers.punctures_3d.pn_sensor_train \
  --config "$cfg" --branch-config "$branch" \
  --resume-checkpoint "$run/checkpoint_stage_02.npz" --output-dir "$run"
```

For inference, the saved NPZ contains the momentum predictor, defect normalization, principal components and all spatial and branch readouts. The ordinary evaluation command accepts `q χ_light χ_heavy` and returns the field and both bare masses. Supply native evaluation points in `coords`.

```bash
python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config "$cfg" --checkpoint "$run/checkpoint_final.npz" \
  --pn-inputs 4 0.45 -0.6 --coords "$coords" --output "$run/field.txt"
```

For the authenticated TwoPunctures and independent equation comparisons, use the existing `pn_score` or `pn_validation_panel score` commands with `--sensor-branch`. The `pn_score --time-forward` measurement includes the defect samples, branch contraction, field and bare masses. The 60 sensor samples are computed once per binary and reused for every batch of field points.

The development comparison at the positive-light-spin q=10 corner changed appreciably between TP48 and TP60. The dedicated local fits also showed a field-error regression after the first Fourier correction at both reference resolutions. The residual-conditioned checkpoint improved the independent weak-spin query and both equation panels. The broad held-out `1e-5` field and mass acceptance test remains open. [Experiment measurements](../gw150914_jax_experiments.md)
