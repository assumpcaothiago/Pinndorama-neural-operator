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

## Isolated spin, orbital field and trainable interaction corrections

G22 takes mass ratio and the two signed aligned spins at fixed separation. Its first stage embeds an isolated-spin field around each puncture using a companion background and adds the G16 stage-two orbital predictor evaluated at the same mass ratio and zero spins. Each interaction correction freezes this prefix. The first correction uses the 116 mass-scaled spatial channels. Later corrections use the shared-azimuth Fourier trunks. The orbital and interaction branches can have different polynomial degrees. For every prefix the operator sums the regular field at both punctures before solving the two coupled mass identities.

Set `orbital` to the accepted G16 residual-conditioned stage-two checkpoint and `isolated` to the authenticated isolated-spin tanh checkpoint. Set `run` to the output directory and `coords` to the native-coordinate file.

```bash
cfg=configs/punctures_3d/G22_wide_spin_orbit_interactions.toml
python -m pinndorama.solvers.punctures_3d.pn_spin_orbit \
  --config "$cfg" --orbital-config configs/punctures_3d/G16_wide_core.toml \
  --orbital-checkpoint "$orbital" --isolated-checkpoint "$isolated" \
  --output "$run/checkpoint_stage_01.npz"
python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config "$cfg" --checkpoint "$run/checkpoint_stage_01.npz" \
  --pn-inputs 4 0.45 -0.6 --coords "$coords" --output "$run/field.txt"
```

The snapshot carries the isolated tanh weights and radial centers, orbital sensor and trunk, prior source hashes, and all accepted interaction heads. Forward inference needs the snapshot, the matching configuration and the requested coordinates. The TwoPunctures evaluator and independent equation-panel scorer accept `--spin-orbit` and report every saved prefix, starting with the combined prior.

The first standalone G22 checkpoint has SHA-256 `57127c0a34b0c7409dd5bd270c5e2c2bb88bf82088dfa8a8f143b226b82dd2d3`. Its mass-ratio/interior and spin-face panels have RMS equation ratios 0.19488 and 0.14817 on 96 held-out binaries each. The following forward-only field scores use the historical inner volume and the full domain separately.

| Development binary | TP48 inner | TP48 full |
| --- | ---: | ---: |
| Equal masses, zero spin | 1.492e-4 | 1.755e-4 |
| q=4 | 8.519e-3 | 2.374e-3 |
| q=10, weak spins (row 77) | 6.989e-3 | 3.611e-4 |
| q=10, strong-spin A | 2.329e-3 | 9.093e-4 |
| q=10, strong-spin B | 1.571e-3 | 2.190e-4 |
| q=6.78, light spin −0.9 (spin-face row 8) | 4.955e-3 | 1.080e-3 |

At strong-spin A the inner/full discrepancies are 1.587e-3/7.570e-4 at TP60 and 1.618e-3/3.982e-4 at TP72. The TP72 heavy/light bare-mass errors are 2.510e-4 and 1.473e-2. The resolution dependence precludes a 1e-5 accuracy claim. The interaction corrections need to capture the signed-spin response which the isolated-spin prior omits.

## Signed spin–momentum prior

G23 adds the trained first-order isolated response to the cross product of each puncture’s linear momentum and spin. The signed response, its Cartesian Laplacian, its Robin trace and both focal values become part of the frozen prefix for every subsequent interaction correction. The companion-background scaling and heavy/light ordering match the isolated spin term.

Supply the accepted first G22 checkpoint as `source` and the trained isolated boost checkpoint as `boost`. The bootstrap checks that the boost was trained on exactly the isolated-spin checkpoint embedded in `source`.

```bash
cfg=configs/punctures_3d/G23_wide_signed_spin_orbit.toml
python -m pinndorama.solvers.punctures_3d.pn_signed_spin_orbit \
  --config "$cfg" --source-config configs/punctures_3d/G22_wide_spin_orbit_interactions.toml \
  --source-checkpoint "$source" --boost-checkpoint "$boost" \
  --output "$run/checkpoint_stage_01.npz"
```

The standard native evaluator, TwoPunctures scorer and independent panel scorer use the same interfaces as G22. A fresh query supplies q and the two signed spins. The boost uses the embedded momentum head at the actual signed spins. The orbital field uses that same q at zero spins. Every physical equation and reference uses the original NRPyPN momenta. Across the 283 training and 192 independent panel inputs, substituting the exact momenta into the boost changed the combined field by at most 1.96e-7 in relative norm on 123 probes and either predicted bare mass by at most 5.63e-10.

The signed first-stage snapshot `9cfa33bfdb91f649519396fb1c2834979ed900261b7f8febbff203631de88d1a` yields equation-panel RMS 0.03112 and 0.03255. Compared with G22, its TP48 inner field error decreases on each of the five open inputs with nonzero spins. Its q=10 A error is 0.001255 inside r<15 at TP48, 0.0006131 at TP60 and 0.0003325 at TP72. The signed contribution changes the full-domain errors little. A remaining task for trained interaction stages is to recover the spin-dependent far field and both bare masses.
