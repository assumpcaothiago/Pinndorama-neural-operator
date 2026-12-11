# GW150914 JAX experiment log

**Status:** GWJ-024 five-stage run complete. Stage 4 has the lowest inner field error (8.17404e-4). Stage 5 has the lowest full-domain field error (9.83103e-5). See the [execution roadmap](3d_puncture_operator_execution_roadmap.md).

## Running record

Append entries chronologically, starting with `GWJ-001`. Open the entry when the attempt starts, fill in the outcome when it ends, and update the status above to point to the active attempt or final handoff. Preserve failed and interrupted entries. If later evidence changes an interpretation, link the later entry to the original. The command and tested Git SHA together identify what ran.

### Entry template

| Field | What to record |
| --- | --- |
| Attempt and status | ID, UTC start and end, and status such as running, passed, failed, rejected or interrupted. For a long run, include its local process ID, launch time and output directory so another agent can determine whether it is still active. |
| Question and control | Prior attempt IDs, hypothesis, single change, control revision or checkpoint, predicted outcome and acceptance criterion. |
| Tested version and inputs | Experiment branch, full tested Git SHA, config path and overrides, seed, relevant software/device details, and checkpoint/reference hashes. For numerical changes, name the affected formula, grid, boundary, ansatz or optimization stage. |
| Reproduction | Exact commands and explicit input/output locations or portable artifact identifiers. Record the outcome of each check. For a crash or timeout, capture the last completed step and error. |
| Evidence | For correctness checks, give expected and observed values and tolerance. For training, give stage errors, regional and boundary checks, minimum ψ, reference/grid uncertainty, cold elapsed time, stage timings, peak RSS and checkpoint hash. Cite the control on identical points. |
| Interpretation and next test | Compare with earlier attempts. Which explanation fits? What alternative remains? Record candidate improvements, the one selected, its rationale and the next attempt ID when opened. |
| Independent review | At review points, give reviewer role, commits and evidence inspected, issues raised, resolution, and any confirming attempt ID. |

Use ordinary commits on the experiment branch. Push the tested code and config, then push the log entry recording the result against that SHA. At handoff record the accepted code revision, stable retrieval locations and full hashes for the checkpoint, config, reference and sidecar, the reload check, repeat and review IDs, and the proposed parameter pilot or unresolved blocker.

## GWJ-001 — Trusted multipatch control

Started 2026-12-10 14:59 UTC. Tested revision `03c62692931e0e151176217079b264112a5c1f45` in a detached worktree. Establish a green operator, quadrature and corrected-reader control before comparing the new JAX implementation. In the commands below, `PY` denotes the checkout's existing Python 3.12 virtual environment interpreter, `RUN` the original checkout's ignored `runs/gwj` directory, and `PYTHONPATH=src` resolves imports from the detached revision.

```bash
PYTHONPATH=src "$PY" -m pytest -q tests/test_punctures_3d_multipatch.py
```

The MP01 TP60 and TP72 binaries and their sidecars are retained in `runs/gwj/references/`. SHA-256 in binary/sidecar order is `441204821d4957ed86f2747f2c69c5787f641d07650594835811b5980c7f18aa` / `ed50db887610ad23764f603c6dfe2f5da0c5e7fdec47b2c284d2624e19c60072` for TP60 and `62e2f391126c81b759d0b4a65df48d0137f18f800abe69113836a1b1a4ff3060` / `8fb1a993c7a02f1585d5b849f77e56cde0c2beef45e7765055f5b401ed0935a9` for TP72.

GWJ-001 passed at 14:59 UTC, 17 tests in 6.22 s. This establishes a working numerical comparator. The next test checks the production JAX formulas rather than repeating the spectral fit.

## GWJ-002 — JAX operator parity

Opened 15:01 UTC. Revision `28836545d3fb8cc1b5f4a1ce7c3aac6cea2e5f54`. Use the detached source and local float64 JAX CPU. Run `PYTHONPATH=src "$PY" -m pytest -q tests/test_gwj_operator.py` and compile the changed modules. Require the blended Cartesian Laplacian to match a fourth-order stencil in both transition annuli and at the centers, and the Robin and weighted nonlinear source rows and JVP to match the analytic/NumPy controls. This changes the implementation of the derivatives and retains the MP01 equation and quadrature.

GWJ-002 passed at 15:01 UTC. Compilation succeeded and all three tests passed in 1.20 s. The nonlinear rows and their amplitude derivative agreed with the canonical implementation within `rtol=1e-12, atol=1e-14`; the manufactured Laplacian passed `rtol=1e-7, atol=3e-9`. These tests establish formula parity. They leave representation error and optimizer convergence open. Next, train two small stages and score both against independent field values.

## GWJ-003 — First staged neural fit

Opened 15:03 UTC. Pinned `fe2fa765338676f71d01974d2e4c24d1384a8a0f`. Change from GWJ-002 adds the trainable Cartesian branch/trunk, frozen derivative cache, Adam, versioned NPZ and the normal train/evaluate/score dispatch. GWJ01 imports MP01 first-order Robin physics and geometry. Use seed 507, width 24, depth 2, rank 12, batch 256, 1000+500 updates and stage scales 1 and 0.1. Record stagewise development field errors against TP72 on 96 × 96 × 24 at radius 15, the TP60 drift, and off-grid checks. Target a better field after stage 2 with positive ψ. Use full public reload/compatibility smokes. The reserved 256 × 256 × 64 grid is excluded from tuning.

```bash
CFG=configs/punctures_3d_multipatch/GWJ01.toml
OUT="$RUN/GWJ-003"
"$PY" -m pytest -q tests/test_gwj_neural.py tests/test_gwj_operator.py tests/test_punctures_3d_multipatch.py
"$PY" -m pinndorama.solvers.punctures_3d_multipatch.train --config "$CFG" --output-dir "$OUT"
"$PY" -m pinndorama.solvers.punctures_3d_multipatch.relative_l2_twopunctures "$OUT"/checkpoint_stage_*.npz --config "$CFG" --tp-binary "$RUN/references/mp01_72x72x32.bin" --tp-reference-config "$RUN/references/mp01_72x72x32.tp_reference.toml" --other-tp-binary "$RUN/references/mp01_60x60x28.bin" --python-cancellation-free-tp --Nxx0 96 --Nxx1 96 --Nxx2 24 --radius 15 --output "$OUT/dev.tsv"
```

Store output and the process identifier under `runs/gwj/GWJ-003/`. Include cold process start, checkpoint writes and development scoring in elapsed time.

GWJ-003 completed at 15:03:56 UTC. All changed modules compiled and 22 tests passed in 11.08 s, including a fresh-process evaluation and frozen-prefix continuation. GWJ01 SHA-256 `458ee291d13f347fa79f7ad14d793441f6fb87f9acf94df930fe70c4d6e3026d`. Training and scoring in one timed shell group took 8.158 s. Stage 1/2 inner field errors were 0.840715 / 0.793377, audit PDE norms 0.24070 / 0.21503, Robin norms 2.71e-8 / 2.70e-8 and minimum ψ 1.00000061 in both. Core 0 worsened from 0.4173 to 0.4380. The TP60 versus TP72 inner difference was 6.62e-11. Prefix/final NPZ SHA-256 `c02897ac03243d177aabd83c0d84f172d4ad1862e441dc593475724583b908ad` / `048e54bb7b8574824baf60f84e0f1486046018349dbb6ce447940679b7eef287`. The correction reduced the inner field error by 5.6% but missed the target. Independent reviewer checkfit identified extra optimizer time as an alternative explanation. Queue a stage-1-only continuation matched to the 2.195 s synchronized stage-2 fit, including its compilation/cache cost.

## GWJ-004 — Adam length ablation

Opened 15:04 UTC, same pinned revision and seed as GWJ-003. Repeat its commands with `OUT="$RUN/GWJ-004"` and `--adam-steps 5000` on the train command. The only scientific change is the number of Adam updates per stage. Score the same development grid, and score each stage also at 128 × 128 × 32, radius 15 and radius 1e6, using the same TP binaries. If a tenfold stage-2 increase leaves a large field error, try a deterministic full-grid optimizer and inspect which regions dominate before changing the network.

GWJ-004 ended 15:05 UTC. At radius 15 on the 96 grid the stage errors were 0.80596 and 0.81857. At 128 they were 0.80599 and 0.81859. Full-domain scores on the latter grid were 0.83101 and 0.84822. The field regression is larger than quadrature drift even though the shifted-grid residual fell from 0.15583 to 0.14654. Cold wall including first score 23.97 s. Final SHA-256 `111adcf68f61b8136912ade6e3cd9ccbdadbb47142605fb365097bd7fc98c2b8`. Reject the longer schedule. The 1.0 zero-field error is an analytic comparator; stage 1 of GWJ-003/004 started from a small random branch readout. Next distinguish insufficient optimizer convergence from inadequate spatial features using deterministic full-grid L-BFGS from the better GWJ-003 checkpoint and the queued equal-time control.

## GWJ-005 — Equal-time control and deterministic optimizer

Opened 15:06 UTC. Tested revision `beac7a6ea7f22eb89ba54343d1c715d6d2ac191b`. Compile the changed modules and repeat the GWJ-003 focused tests. Run A then B in separate cold processes, each with the train and 96-grid scoring commands of GWJ-003. A uses `OUT="$RUN/GWJ-005A"`, `GWJ_control.toml`, and `--resume-checkpoint "$RUN/GWJ-003/checkpoint_stage_01.npz"`: give the single stage the observed 2.195 s stage-two fit budget. B uses `OUT="$RUN/GWJ-005B"`, `GWJ02.toml`, and `--resume-checkpoint "$RUN/GWJ-003/checkpoint_final.npz"`: fit the active correction on all existing weighted rows with 150 L-BFGS iterations and 240 evaluations maximum. Keep the architecture, physics, collocation and development aperture fixed. Compare field errors, residuals, and actual incremental wall time. Audit grid drift and full-domain error for B on the 128 grid as in GWJ-004.

GWJ-005 ended 15:08 UTC. Compilation and 22 focused tests passed in 10.77 s. The stage-1 control A ran 359 Adam updates in 2.196 s and reached 0.80240 inside radius 15, versus 0.79338 for the 2.195 s stage-2 fit. This is a modest advantage at one seed. Its PDE norm was 0.21380, Robin 3.00e-8, and minimum ψ 1.00000061. Control SHA-256 `871ce878cfc5874574a6e96640b10a2da21ff56d059137a273e09cab69795218`. B completed 150 L-BFGS iterations / 160 evaluations in 16.42 s (20.59 s through development scoring). Training loss decreased from 0.04485 to 0.01818 and off-grid PDE norm fell to 0.14594. The field error worsened to 0.84463 (0.84466 on the finer inner grid, 0.88107 full domain). SHA-256 `12013b930cdb414a1afe29e3c2f3ee423f4565e81df5fa7aac5aabf335dc719e`. Reject B; the issue persists without minibatch noise. Follow the independent review's proposed exact-subspace diagnostic: optimize only the last neural readout on the full grid, and compare the outer monopole to the enclosed nonlinear source on two quadratures.

## GWJ-006 — Effective neural readout and flux diagnostic

Opened 15:09 UTC. Tested revision `bf09dceab4a661d2ad60ff8e1664fabde207bccc`. Compare a full-grid readout fit to GWJ-005B from the same GWJ-003 parent. Keep its hidden features and branch fixed; use only the three 25-dimensional final scalar readouts for up to five positivity-checked Gauss–Newton iterations. This changes the optimizer subspace, preserving the neural inference function. Run the GWJ-003 train and score commands with `GWJ03.toml`, `OUT="$RUN/GWJ-006"`, and `--resume-checkpoint "$RUN/GWJ-003/checkpoint_final.npz"`; score the 128-grid inner and full domains too. Compile and run `"$PY" -m pytest -q tests/test_gwj_{operator,neural,readout,flux}.py`. For each of GWJ-003 and GWJ-006 use its matching config and the following check at `n=72,144`, measuring the physical-volume nonlinear source integral and the independently differentiated flux. Strong disagreement persisting on refinement would identify a field-scale defect that the training norm obscures.

```bash
"$PY" -m pinndorama.solvers.punctures_3d_multipatch.jax_flux --config "$CFG" --checkpoint "$RUN/$id/checkpoint_final.npz" --Nxx0 "$n" --Nxx1 "$((n*4/9))" --Nxx2 24 --output "$RUN/$id/flux_$n.json"
```

GWJ-006 completed at 15:10 UTC. Compilation and seven operator/neural/readout/flux tests passed in 4.71 s. All 75 effective columns were retained; three updates were accepted. The actual full-grid training loss fell from 0.04485 to 0.04243 and the independent PDE norm to 0.20708, Robin 3.84e-8, minimum ψ 1.00000063. The inner field error improved substantially to 0.54127 (0.54129 on the 128 grid), full-domain error 0.55480. Incremental cold wall plus scoring 7.07 s; the original prefix cost remains additional. Checkpoint `d0de59ac44f9dd57916d4490a0a6a4deed71b17079ed29e7a4cd46dc4cce350e`. GWJ-003 source integral / outward-flux amplitude on the two refined grids was 0.040556 / 0.006773 and 0.040559 / 0.006772. For GWJ-006 it was 0.040380 / 0.017722 and 0.040383 / 0.017718. The flux deficit greatly exceeds its quadrature drift even with a small outer Robin residual. This supports adding two softened puncture-centered monopole features to the learned trunk; test that change against an otherwise identical new stage. The JAX operator, residual, sampling and boundary term carry forward unchanged.

## GWJ-007 — A matched third-stage comparison

Opened 15:13 UTC. Pin `a03d1a176f174565ddb9067ea1dd228f27cd4ad1`. Append a correction to the frozen GWJ-006 checkpoint. A uses `GWJ04_local.toml`, B uses `GWJ04_two_center.toml`, at identical seed, width, rank, 2000 Adam updates and five full-grid readout steps. B changes only the new trunk representation: in addition to the four local inputs, all three charts receive the two smooth features `C_a = L_a sqrt(1+r²)/(sqrt(1+b²) sqrt(L_a²+r_a²))`, where `L_a=R0_a`. Their mean multiplies the learned stage raw field before the usual envelope. Expect stronger exterior-field and flux recovery at the same PDE/Robin weighting. Pinned formula and legacy checkpoint regression checks in `tests/test_gwj_two_center.py`. Use GWJ-003 commands with the respective configs and `--resume-checkpoint "$RUN/GWJ-006/checkpoint_final.npz"`, outputs GWJ-007A/B. Run the 128-grid inner/full-domain and refined flux checks for the better candidate. Run the full repository suite at this cross-cutting revision. RSS reporting starts here; earlier runs lack peak-RSS measurements.

GWJ-007 completed 15:17 UTC. A regressed from the 0.54127 parent to 0.58169. B improved to 0.39789, or 0.39795 on the finer inner grid and 0.45785 over the full domain. Core errors in B were 0.09557 and 0.05238, with 0.43166 in the near exterior. Its independent PDE/Robin norms were 0.18533 / 2.58e-8 and minimum ψ was 1.00000063. Incremental train plus score times were 11.40 s (A) and 13.45 s (B), with trainer peak RSS 534 and 606 MiB. Final hashes A `ce096209035b9923c9f4316305a9d23875816778303fff560a18407f3727389a`, B `fd05275b6fbc3355651412e35ba3ad0da536595bc488e0a5958cb7bb397b304b`. Source/flux at 72 and 144 for B were 0.039858 / 0.021581 and 0.039860 / 0.021576. The exterior remains the limiting region.

Both focused feature-map tests passed. Full suite `"$PY" -m pytest -q` yielded 199 passes and three failures in 182.56 s. Independent inspection by inputs traced both C build fixtures to obsolete reference-solver directory names and the NRPy provenance check to an untracked, ignored release.txt. These paths, tests and vendor tree match the branch baseline at 15f4f14. The three failures remain open for repository maintenance. Independent reviewer spatialreview found 7–8 ball centers inside the respective half-mass radii and prioritized a single equation-derived source/flux moment over further geometry changes. Test collocation sensitivity before attributing the remaining error to the objective.

## GWJ-008 — Refine the collocation rule at fixed architecture

Opened 15:17 UTC, pin `a03d1a176f174565ddb9067ea1dd228f27cd4ad1`. Repeat GWJ-007B exactly from the same GWJ-006 parent, with development scoring unchanged, output `GWJ-008`, and add `--Nxx0 72 --Nxx1 24 --Nxx2 16` to its training command. This changes only the training/audit cell-center counts on the same three charts. Any field difference larger than the 96/128 scoring drift quantifies sensitivity to collocation. Record off-grid residual, wall time, and RSS. Use that evidence to select the grid for subsequent tests.

GWJ-008 completed 15:18 UTC. Inner field error rose to 0.71601 from 0.39789 in GWJ-007B. PDE norm 0.18880, Robin 3.86e-8, minimum ψ 1.00000053. Incremental cold time 17.31 s, peak RSS 670 MiB, SHA-256 `3e1876a6db4873d1ecceaf8f86544aea9cdac5a66b7ebf820918e09ea5117a5f`. More collocation points at fixed Adam length did not fix the exterior error. The new grid also changes stochastic batches. This test cannot distinguish sampling from the hidden features learned along that trajectory. Retain the original grid and GWJ-007B for the same-parent conservation test.

## GWJ-009 — Cold two-stage run from zero

Opened 15:18 UTC. Pin `b36723bb8f25086b57ed7613f7e78cb6cbf7a76c`. Starting from zero as specified in the roadmap, train two puncture-centered neural stages from scratch, using the accepted GWJ-007B architecture and original grid. Both get 2000 Adam steps and up to five equation-only readout refinements. GWJ-003 through GWJ-008 used the historical small random field for their first stage and zero for appended stages. This first cold run consolidates several selected changes and provides stagewise errors and an end-to-end time. Run the GWJ-003 train and score commands without a parent, with `GWJ05_cold.toml` and `OUT="$RUN/GWJ-009"`. Compile jax_config.py, jax_train.py and tests/test_gwj_two_center.py and run `"$PY" -m pytest -q tests/test_gwj_{neural,two_center}.py`. Inspect stage monotonicity, regional/off-grid diagnostics and agreement with the 128 inner and full-domain checks.

GWJ-009 completed 15:19 UTC. Compilation and five configuration/training/reload tests passed in 3.33 s. Stage 1 reached 0.21641 at 8.54 s trainer time. Stage 2 reached 0.22780 at 17.06 s, or 18.31 s cold through scoring both stages, with 570 MiB peak trainer RSS. At 128 the inner errors were 0.21642 and 0.22780, full-domain errors 0.23116 and 0.22116. PDE norms fell from 0.14865 to 0.14526, Robin norms were 4.97e-8 and 5.24e-8, and minimum ψ exceeded 1 on both. Retain stage one, SHA-256 `4c7fcff7e10e4772926b47d8f8de6684596dd7706ccfc364d0d6db24337fcb18`. Reject stage two for the primary inner target, SHA-256 `798e8c3e6bf2d86c5e507548c6d9bdc7c57d114cdba8e7c6b746517ef4b5f7cd`. Next, isolate the physical monopole defect in GWJ-007B on its already-converged last-stage readout, following the fresh review.

## GWJ-010 — One physical integral constraint on the same readout

Opened 15:20 UTC. Pin `15c8639b1b6145f2b9fb27a98b493ec9c84bf6e6`. Start from the stationary GWJ-007B third-stage readout. Preserve all hidden parameters, branch and prior stages. Add one residual row, 100 times [integrated nonlinear source plus outward flux] divided by 4π, to the same pointwise/Robin objective during the readout fit only. Use physical volume once across the charts and directly differentiate the finite-radius outer flux. No field labels enter. Run the GWJ-003 procedures with `GWJ06_moment.toml`, output `GWJ-010`, and `--resume-checkpoint "$RUN/GWJ-007B/checkpoint_final.npz"`. Compile jax_config.py, jax_readout.py, jax_moment.py, tests/test_gwj_moment.py and run `"$PY" -m pytest -q tests/test_gwj_{moment,readout,flux}.py`. Repeat 128-grid and refined flux checks from GWJ-007B. Require ≥90% independent defect reduction on both refinements and a field improvement on both grids, then inspect regional tradeoffs.

GWJ-010 completed 15:21 UTC. Compilation and six focused tests passed in 5.91 s. The integral defect on the training grid fell from 0.018486 to 1.06e-6. Independently it fell from about 0.01828 to −0.000181 and −0.000170 on the two refinements, a 99% reduction. Inner field error fell from 0.39789 to 0.13061 (0.13057 at 128). Full-domain error fell from 0.45785 to 0.007864. Core 0 and 1 errors rose to 0.2234 and 0.1170, while near-exterior error fell to 0.1227. PDE norm 0.18597, Robin 3.31e-8, minimum ψ 1.00000066. The exterior improvement is real but it does not resolve the inner field. Incremental cold 9.18 s, peak RSS 534 MiB, final `47860e7e3ae4cddc6a693213afce8bcb5fd652cc362c2ae45e7b495fe555517d`. Next apply the same moment in the from-zero fit. Compare width 24 and 64 at fixed schedule to test whether limited trained spatial features explain the remaining regional error.

## GWJ-011 — Cold conservation fit and neural width

Opened 15:21 UTC. Pin `ba6283b90b8e0a1bbe706521a7a81509ab695c0b`. Use GWJ-009 cold commands, same zero field, original grid, seed and schedule. A uses `GWJ07_cold_moment.toml` (`OUT="$RUN/GWJ-011A"`) and the same active readout moment as GWJ-010 in each stage. B uses `GWJ08_wide.toml` (`OUT="$RUN/GWJ-011B"`) and changes width from 24 to 64 at fixed depth and branch rank. Run serially, score both stages and verify the stronger run on the 128 inner and full grid. Require improvement in the held-out inner field and document separate error changes for each stage. Compare A against GWJ-009, then B against A.

GWJ-011A finished before the campaign resumed at 15:23 UTC. Cold elapsed through both scores was 19.87 s, peak trainer RSS 576 MiB. At the two stages the 96-grid field errors were 0.050323 and 0.067193. The corresponding 128-grid inner values were 0.050306 and 0.067171, full-domain values 0.0014129 and 0.0012363. Stage one is the best verified checkpoint. Retain `runs/gwj/GWJ-011A/checkpoint_stage_01.npz`, SHA-256 `06603bf4e49dd35893b1d05bb28cb64374b7ae68f3a7b091a5e5f89f46b9e6d6`. Reject stage two for the inner target (`108cb331f1d50b09d82bf7e62e8aec788bf8b22fe6072d2a54c1f8033b6b0a6e`). GWJ-011B had no process or output at resumption and was deferred before launch at the user's direction to prioritize angular structure.

| GWJ-011A stage | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | PDE norm | Robin norm | Refined flux / source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | .02977 | .09955 | .04189 | .02343 | .04897 | .14897 | 4.52e-8 | .0398533 / .0396808 |
| 2 | .02895 | .06321 | .06234 | .09716 | .06451 | .14556 | 5.24e-8 | .0398455 / .0396714 |

The independent flux check used GWJ-006's command for each stage file at both refinements; the stage-one 72-grid flux/source was .0398613/.0396781. Independent shell projection on the earlier GWJ-010 by capacity identified a largely axisymmetric axial dipole in the near exterior at radii 8–14. That result motivates reporting radial/flux and regional errors alongside the azimuthal test; it predates the stronger GWJ-011A parent. Next compare a single Cartesian correction with an explicit regular Fourier-output correction from this same stage-one file. Then compare optimizer schedules on the winning representation from that same parent.

## GWJ-012 — Matched angular representation

Baseline confirmation opened 15:25 UTC. Use the detached GWJ-011 code `ba6283b90b8e0a1bbe706521a7a81509ab695c0b`. Evaluate the accepted stage-one checkpoint from GWJ-011A on the historical 256 × 256 × 64 C06 grid inside radius 15 against authenticated TP72 and TP60. Use the scoring command from GWJ-003, pass only the accepted checkpoint, and write `runs/gwj/GWJ-011A/c06_parent.tsv`. This grid checks a checkpoint selected on the development grid. Continue selecting on the development grid. Also check all source paths and the evaluator's documented CLI. The upcoming arms start from the same frozen prefix, each with one zero correction, width 24 and rank 12. The Fourier candidate uses m=0,1,2 on the common azimuth and will be checked for analytic regularity before timing.

Baseline confirmation passed, 0.04950372 on 925,440 retained points, TP60–72 difference 6.30e-11, elapsed 4.72 s. All three CLI help checks passed. Independent reviewer auditangles verified bit-identical C06 and current spatial grid coordinates/weights and a maximum same-file corrected-Python versus historical C-reader difference of 5.56e-17 on 92 probes. Historical C06 used a different TP60 file (`runs/twopunctures_reference_c04/tp_60x60x28.bin`); include it as a second reference in the final check.

A/B opened at 15:27 UTC. Pin `485510e3d8ad4c522974110a0290a8cff2e4928e`. Use `GWJ09_cartesian.toml` for `GWJ-012A` and `GWJ09_fourier.toml` for `GWJ-012B`, GWJ-003 train/score commands plus `--resume-checkpoint "$RUN/GWJ-011A/checkpoint_stage_01.npz"`. Use serial cold processes, same seed, same zero trunk head, 2000 Adam updates and up to five nonlinear readout updates, squared moment coefficient 10000, identical sampling and batch size. Adam uses the pointwise and Robin rows, readout uses both and the global moment. The two-center angular trunk inputs are replaced by smooth radial/polar inputs and a real Fourier output on the shared global phi. Every nonconstant channel has a factor vanishing as cylindrical radius to power m, with an additional decay toward infinity. The 24 Fourier units split 8/4/4/4/4 across 1/cos1/sin1/cos2/sin2. Trainable scalars are 5088/5160, effective readout columns 75/87. This gives Fourier 1.4% more model weights and 16% more readout columns. Compare actual cold times, held-out regions, 128-grid inner/full scores and 72/144 flux. Compile changed modules, run `"$PY" -m pytest -q tests/test_gwj_*.py tests/test_punctures_3d_multipatch.py`, and verify the prefix bytes, parent SHA and fresh public evaluator. Test an equal-time or equal-readout-capacity sensitivity if either mismatch could reverse the choice.

GWJ-012A/B completed at 15:29 UTC. All 34 operator, neural, optimizer and historical multipatch checks passed in 20.94 s. The frozen prefix's 12 float64 arrays were byte-identical to the accepted parent in each saved checkpoint. Fresh public evaluator results at 4096 Cartesian points (including centers, axis, both annuli and infinity-scale radius) matched independent sums of stage outputs exactly. Peak trainer RSS was 538/636 MiB. Trainer process CPU/wall ratios were 2.38/2.48 on the local CPU; these measure mean concurrency over training. The outer timing includes startup and held-out scoring. Strong-form audit norms A/B were .14616/.14530, Robin norms 5.89e-8/4.24e-8 and minimum ψ >1 in both.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-012A | 0.0811824 | 0.0387954 | 0.0709434 | 0.0720683 | 0.120099 | 0.0779553 | 0.0811549 | 0.000863838 | 0.0398291/0.0396548 | 12.716 |
| GWJ-012B | 0.0402533 | 0.0143657 | 0.0499515 | 0.040197 | 0.037384 | 0.0403405 | 0.0402398 | 0.00140896 | 0.0398534/0.0396798 | 15.637 |

Fourier reduced the parent's inner error by 20%, Cartesian worsened it by 61%. The C06-grid confirmation for Fourier was 0.039647 (parent 0.049504); both the historical and current TP60 files differed from TP72 by less than 6.31e-11 on that grid. The 128-grid full-domain metric favors Cartesian, which underlines the importance of choosing by the specified inner aperture. Both restored the monopole to within 0.5% on the independent fine grid. Checkpoint SHA-256 A `e6d945121ddb17a1a42fb11776493532fe0646c9edf1524bbf80ad94075ec197`; B `da95e71a27f90e59ec47e9f6763c9d83c960083441eebf5134083e3fe9c40eff`. Run a 75-column Fourier arm and a longer Cartesian control using the same parent to check the advantages in parameter count and runtime before comparing optimizers.

C/D opened 15:30 UTC, pinned `0c39bc621fd86ed0122fcd2ab69d7a54bbdf03d3`. Both use the A/B commands and GWJ-011A stage-one parent. C uses `GWJ09_fourier_w20.toml` in `GWJ-012C`, reducing active width to 20 to match Cartesian's 75 readout columns. D uses `GWJ09_cartesian.toml` in `GWJ-012D` and adds `--adam-steps 3300`; its extra 1300 steps target the measured 2.92 s cold difference at the steady training rate. Record the achieved times. These are sensitivity controls for the comparison, and the original A/B keep the optimizer schedule identical. Use stage-two flux, regional/inner and full-domain scores for both.

C/D completed 15:31 UTC. With 75 readout columns each, the narrower Fourier stage still beat Cartesian A but narrowly missed the parent. Giving Cartesian 3300 Adam updates yielded a 14.49 s cold pair against Fourier B's 15.64 s (7.4% shorter). It still lost to Fourier by a wide margin. These controls support selecting width-24 Fourier on the primary metric at this seed. Reducing Fourier width changes the random feature realization as well as capacity. C SHA-256 `d6511aa8bddb606dbb23312f8a12a7891fc8e80b19b87326fb51830297b863c1`, D `b00a97389fac37fdea18fcc09b11030ea1c25b0aa0c4fc623f8271d1c6f6551d`.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-012C | 0.050648 | 0.0355755 | 0.10393 | 0.0314642 | 0.0167073 | 0.0495325 | 0.0506314 | 0.00224252 | 0.0398865/0.0397136 | 14.757 |
| GWJ-012D | 0.0687783 | 0.0272186 | 0.0483152 | 0.0682185 | 0.114389 | 0.0640628 | 0.068755 | 0.000710508 | 0.0398235/0.0396494 | 14.487 |

The next test compares Adam/readout and profiled LM on exactly B's representation, prefix, initial stage, physics and quadrature. Reuse the GWJ-012B result and rerun its command under the optimizer revision. Then test a frozen-hidden readout-only stage on both resulting prefixes. An azimuthal Parseval audit will partition the independent field error into measured m=0,1,2,>2 power. This evaluation-only diagnostic shares the scorer's region masks. Its three synthetic tests and CLI/compile checks passed during development; rerun from the pin.

## GWJ-013 — Compare the two optimizer schedules on Fourier outputs

Opened 15:32 UTC. Pin `8fc955ea14a6e9142aeef3ab6cbc28a597e77ca1`. Start A and B from the accepted GWJ-011A stage-one checkpoint with the identical width-24 Fourier stage, nonzero branch and zero trunk head. Run the GWJ-012B train/score command for `GWJ-013A` with `GWJ09_fourier.toml` and `GWJ-013B` with `GWJ10_fourier_lm.toml`. A repeats 2000 Adam updates on minibatched pointwise/Robin rows plus the five-step full nonlinear readout schedule including the moment. B replaces Adam with full-grid hidden-feature LM and readout reoptimization before and at each trial. Freeze the branch and all earlier stages in B; only the active trunk hidden features and readouts can move. Use three outer iterations, eight hidden directions (the full reduced-gradient direction plus seeded orthogonal directions), damping .01, four trials per iteration and a 600 s safety budget. T008 originally fitted its readout first and applied joint scaled LM. The local implementation projects out the readouts throughout and restricts each hidden step. This compares complete schedules, including when they apply the moment. Run numerical Jacobian, rank-deficiency, frozen-prefix, flux, analytic modes, TP scorer and public CLI checks from the pin. Run a third, readout-only stage with `GWJ11_fourier_readout.toml` from each A/B checkpoint in separate timed processes; record each stage before promotion. Diagnose modal and radial error separately.

GWJ-013 completed 15:35 UTC. All 39 focused tests passed in 29.20 s, including reduced LM versus a joint linearized step, full-grid nonlinear projection, Gauss law, angular reconstruction and independent TP authentication. A reproduced every parameter of GWJ-012B bitwise. A's 128-grid and flux entries below reuse that verified identical network. B's three LM iterations each lowered the training objective, from .021262 after initial profiling to .020823. The inner field was poorer and the LM run took 2.13 times the Adam/readout time. Coarse-grid final raw PDE audit norms for A/B/C/D were .14530/.14548/.14480/.14518. Minimum ψ exceeded 1 in every case. RSS was 634/710/578/580 MiB. The independent refined Gauss errors remain about 0.44% of the source. Absolute double-checks of parent weights and fresh-process evaluation at 4096 points passed for B/C/D, including both full frozen stages of C/D. These are training schedules, with all reported fields evaluated by a forward pass.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-013A | 0.0402533 | 0.0143657 | 0.0499515 | 0.040197 | 0.037384 | 0.0403405 | 0.0402398 | 0.00140896 | 0.0398534/0.0396798 | 15.433 |
| GWJ-013B | 0.101943 | 0.0582543 | 0.13653 | 0.0713097 | 0.116205 | 0.100433 | 0.10191 | 0.00127586 | 0.0398451/0.0396709 | 32.844 |
| GWJ-013C | 0.0448695 | 0.0107965 | 0.0461573 | 0.0500886 | 0.0542748 | 0.0438796 | 0.0448544 | 0.000764241 | 0.0398272/0.0396536 | 9.796 |
| GWJ-013D | 0.0992694 | 0.0533888 | 0.127061 | 0.0743604 | 0.122235 | 0.0969387 | 0.099237 | 0.00103949 | 0.0398352/0.039661 | 9.630 |

The readout-only correction C worsened the accepted Adam field, while D improved the LM field slightly but remained worse than the parent. Do not promote either. SHA-256 for A/B/C/D respectively: `99d44a68918ac2a117145c739a4525e395dc1a86a94cba84ff33b5ec974bac6e`, `1efd37b36a548770df31bf116988976b9db12692e3b5cc52ac7628f07d8a5632`, `cc2758e33b75819eca5f18e73897c84111bbcc3f2146b0aeb2335f8b6bbc420a`, `d74bb3d4f597deb487cb0f6fd52b0a5493dbcac505e741fccc34244ce825e39f`. C and D used the public train/score commands with `GWJ11_fourier_readout.toml` and each corresponding A/B final checkpoint. They add 9.80/9.63 s to those schedules.

For the modal audit run `"$PY" -m pinndorama.solvers.punctures_3d_multipatch.jax_angular_audit --config "$CFG" --checkpoint "$CKPT" --tp-binary "$RUN/references/mp01_72x72x32.bin" --tp-reference-config "$RUN/references/mp01_72x72x32.tp_reference.toml" --Nxx0 96 --Nxx1 96 --Nxx2 24 --radius 15 --output "$OUT/angular.json"`. The squared inner field error fractions at m=0 were 90.84% for the parent, 96.79% for the Cartesian correction, 94.38% for the Fourier winner, 98.10% for LM and 93.50%/97.84% after the respective Adam/LM readout-only follow-ups. These fractions include all polar and radial variation of the azimuthal mean. Fourier reduced the absolute m=0, m=1 and m=2 errors from the parent. Higher modes account for only 0.93% of the winner's error energy. After three unsuccessful changes, obtain an independent decision review and run its most informative bounded diagnostic. In parallel, verify the selected recipe from a cold process and compare same-time continuation of its first stage.

## GWJ-014 — Cold replay, equal-time control and independent stall review

Opened 15:35 UTC, pin `ecc343cd025b97e37fc2a3ef5210b8e7693b3ed4`. Run GWJ-003 train/score commands from scratch with `GWJ09_fourier.toml` in `GWJ-014A` (seed 507) to reproduce both selected stages in one cold process. Repeat with seed 508 in `GWJ-014B` using `--seed 508` to measure sensitivity. Confirm inner error on the C06 grid for the best development result and give both full-domain scores. In `GWJ-014C` continue the accepted GWJ-011A first stage using `GWJ12_equal_time.toml` and its stage-one checkpoint. Match B of the angular trial's incremental 15.64 s via up to 9.8 s of Adam plus the readout and scoring. Record actual end-to-end time.

Independent decisionreview confirmed the repeated stage-two weights, timings and the three failed attempts to beat the incumbent. The m>2 component of the frozen Cartesian prefix has root-relative error 0.003884 on the development grid. With axisymmetric amplitudes, blend and envelope, any added m≤2 stages leave that component unchanged even under nonlinear training. This is a measured lower bound for this fixed prefix and correction family. An audit of shell Legendre coefficients for radii 8,10,12,14 will distinguish radial monopole, axial dipole and remaining polar error. The review requests testing whether the frozen model's nonlinear source independently predicts the missing low-mode amplitude through the physical Green integral. Require a single l to carry ≥50% of shell error energy, ≥50% removal of its shell error with the equation-only prediction on both refinements and refinement drift <10% of the correction norm before trying a targeted equation constraint. TP is used only to score those predictions.

GWJ-014A/B/C completed 15:38 UTC. A reproduced the accepted parent and correction weights bit for bit from zero at seed 507, reaching 0.050323 then 0.040253 in 22.74 s cold for both stages and development scores. Its final SHA-256 is `bc01893b650ff2d0e5618383a69d58d0192527db07bbc998694144137d767e92`. Its per-stage regions/full/flux match the identical GWJ-011A stage one and GWJ-012B stage two. At seed 508 the error increased from 0.093456 to 0.096602 in 22.26 s. The accuracy advantage of staging is seed-dependent. In C the same first-stage network as GWJ-011A received 4574 additional Adam updates and a full nonlinear readout, in 14.87 s through independent scoring, compared to 15.64 s for the selected Fourier correction. It reached 0.067083. On this matched parent the added Fourier stage beat continuing the first-stage network. B/C final hashes `5590ab044241f562c7ba182051e3bfbb05a1c9318a423cb5e45f413da82da71a` and `e8937479d7adb923faea556007f6a640317e8a0f942642ba94899c12325966e7`.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-014B stage 1 | .093456 | .056714 | .166916 | .048911 | .054919 | .093497 | .093425 | .00172572 | .0398643/.0396913 | included below |
| GWJ-014B | 0.0966021 | 0.0546535 | 0.126813 | 0.0664798 | 0.100157 | 0.0965564 | 0.0965693 | 0.00131775 | 0.0398473/0.0396733 | 22.264 |
| GWJ-014C | 0.0670829 | 0.032411 | 0.10265 | 0.0488087 | 0.0624861 | 0.0665258 | 0.0670605 | 0.00157076 | 0.0398591/0.0396862 | 14.867 |

Use A, the one-command cold reproduction of the accepted Fourier model, for the reviewer's shell diagnostic. For a field with the stated first-order Robin condition at outer radius L, the Green kernel for degree l is `min(r,R)^l/max(r,R)^(l+1) + [l/(l+1)](rR)^l/L^(2l+1)`. The source integral is computed without TP data. Inspect it against the frozen network field before comparing both to independent TP shell projections.

## GWJ-015 — Shell diagnostic deferred

The diagnostic code and manufactured checks were pinned at `16dd5733f683f747174e310dc3fd95a9411b5044`. No shell scoring or fit had started when the campaign was redirected. The requested C06-derived from-zero baseline takes precedence. GWJ-014A remains the previous neural comparator.

## GWJ-016 — Reconstruct the original C06 stage-one control

Opened 15:41 UTC. Pin `16dd5733f683f747174e310dc3fd95a9411b5044`. Use the original saved C06 seed-503 stage-one and final fields solely for evaluation. The historical trainer numbers stages from zero. Time a fresh local stage-one-only replay of the original C06 training config. In an ignored copy of `configs/punctures_3d/C06_multistage_3d.toml` remove only the second through fifth `[[architecture.stages]]` blocks. Retain all global physics, geometry, grid, optimizer and initialization settings. Run `"$PY" -m pinndorama.solvers.punctures_3d.train --config "$RUN/GWJ-016/C06_stage1.toml" --output-dir "$RUN/GWJ-016/replay"` and compare its parameters to the archived stage-one checkpoint. Measure process launch through checkpoint write separately from all evaluation. Re-evaluate the original checkpoints on common Cartesian points with authenticated TP72, including stage-one and final. Neither field enters the new neural trainer. The new solve must start at exact zero and first fit a branch-conditioned readout on frozen C06-derived spatial features.

The original first stage replayed in 5.98 s of stage training, 6.19 s trainer time including its final audit, 6.52 s total cold process time. Its two numerical leaves match the archived stage_00 arrays bit for bit. The historical checkpoint metadata records 5.972 s for stage one and 299.41 s for the five-stage trainer; it does not record the hardware or original Git revision. The new replay supplies a like-machine stage-one timing. Archived controls are `runs/punctures_3d_benchmarks/C06_seed503/checkpoint_stage_00.npz` and `checkpoint_final.npz`. The paired scorer uses the original fixed-3D model to evaluate those weights, and uses the common Cartesian weights/region masks for every pair. A small compile, CLI help, synthetic pair test and small real scoring smoke succeeded during development; rerun the test and the full comparison from the pin.

Fixed-control scoring revision `531a329b5cf6b2b0b9f8944679e70c63f8c66ba9`. Run `"$PY" -m pytest -q tests/test_gwj_c06_control.py tests/test_gwj_shell_audit.py`, compile their two source and test files, check `jax_c06_control --help`, and run the following on the original 925,440 retained points.

```bash
H="$RUN/../punctures_3d_benchmarks/C06_seed503"
"$PY" -m pinndorama.solvers.punctures_3d_multipatch.jax_c06_control \
  --config configs/punctures_3d_multipatch/GWJ09_fourier.toml \
  --c06-config configs/punctures_3d/C06_multistage_3d.toml \
  --c06-checkpoint "$H/checkpoint_stage_00.npz" --c06-checkpoint "$H/checkpoint_final.npz" \
  --tp-binary "$RUN/references/mp01_72x72x32.bin" \
  --tp-reference-config "$RUN/references/mp01_72x72x32.tp_reference.toml" \
  --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 15 --output "$RUN/GWJ-016/archived_control.tsv"
```

The pinned control and finite-Robin shell unit checks passed (three tests, 0.38 s). The common-grid C06 first/final scores against TP72 were 0.001973622190 and 7.548071430e-7. Both use 925,440 points. Their core-0/overlap-0/core-1/overlap-1/near-exterior errors were .00128910/.00163298/.00226447/.00204778/.00197814 and 2.58609e-7/3.06183e-7/1.00892e-6/1.20201e-6/7.03970e-7. Full original checkpoint hashes and comparison-grid provenance are recorded in `runs/gwj/GWJ-016/archived_control.tsv`. This confirms the benchmark independently of the new trainer.

## GWJ-017 — From-zero three-patch C06 representation

The two arms use C06 stage one's 14 core and 10 outer overlapping even tanh features, unit radial column, polar cos(kθ) support through 12/24, real azimuth m≤4, ω=36 and core_max=.14. Higher polar orders receive only the core radial subset, following C06's m-dependent layout (3825 coefficients per chart). The global SinhSymTP radial/polar pair is replaced by two puncture-centered and one exterior inverse-SinhSpherical coordinates. The original overlap initializer runs with deterministic chart sub-seeds from seed 503. Each polar order k becomes a regularized solid Chebyshev factor `[r_a/sqrt(L_a²+r_a²)]^k cos(kθ_a)`; powers of `(x+iy)/sqrt(L_a²+r_a²)` enforce common-azimuth phase and cylindrical-axis regularity. An extra reciprocal radius on nonconstant angular terms permits an isotropic leading tail. The fixed physical branch contracts learned rank-four chart readouts. The partition of unity, the global smooth inverse-radius output, the nonlinear source, the strong blended Hamiltonian residual and the first-order Robin operator use the established MP01 definitions. No reference is in the objective; the Gauss moment is diagnostic-only for this comparison.

C06 used 96 × 72 × 32 on one global native chart. The new first-stage grid uses 40 × 36 in each ball, 72 × 44 in the exterior and 24 shared φ cell centers. The total before removal of inactive chart rows is 145,152 points. The objective uses the MP01 chart coverage/physical weights, which differ from the original C06 axis-balanced weighting. For each nonlinear iteration, solve one equilibrated meridian least-squares problem per m with common cosine/sine matrices and azimuth-averaged source derivative. Accept only decreases of the full nonlinear three-dimensional merit with positive ψ. The trainable arm takes one backtracked full radial-gradient update between readout solves; both arms allow four readout fits. Record actual fit/cold times and effective radial displacement. These choices change coordinates, approximation space and quadrature together; the frozen arm measures how much field accuracy this port retains.

GWJ-017A/B opened 15:47 UTC, pin `33467c2955b553051f9371e3c5f94eec78d2b9fe`. Run `"$PY" -m pytest -q tests/test_gwj_*.py tests/test_punctures_3d_multipatch.py`, compile changed Python files and verify train/score CLI help. Cold, serial A/B invocations follow GWJ-003 with `OUT="$RUN/GWJ-017A"`, `GWJ13_c06_frozen.toml` or `OUT="$RUN/GWJ-017B"`, `GWJ13_c06_trainable.toml`, without a resume argument. Each starts from zero with exactly the same branch and radial features; no C06 or TP file is opened by training. The meridian evaluator is algebraically equivalent to the saved network on tensor-product query grids. Compare on 96, 128 and C06 grids, record both fields over the full domain, diagnostics, readout/hidden update counts, times and memory. The 11,475 effective coefficients (3 × 3825) and 46,504 stored float64 parameters are identical in capacity between the arms. Confirm actual radial changes and frozen prefixes by comparing arrays; the number of effectively excited modes may differ from the nominal capacity.

GWJ-017A/B ended 15:49 UTC. Compilation and 47 focused checks passed. Frozen A took 17.24 s to fit and 25.25 s cold through the score (peak trainer RSS 2302 MiB). Trainable B took 39.86 s to fit and 43.52 s cold (2896 MiB). The line search rejected its radial update; every resulting numerical parameter is identical to A. This is an attempted comparison. A genuinely trained trunk remains to be tested. A/B primary field error .85803, core 0 1.9664, overlap 0 1.2980, core 1 .45100, overlap 1 .50330, near exterior .82951, maximum absolute error 16.75. The train merit 4.13e-8 hides a shifted audit PDE norm of 1606.75. No prefix is promoted. A/B SHA-256 `609c472edcbfb107864676af70b299db5c5cf6832412d131b1e421be3b666c34` and `06ae9f8d6a8eeb26e5c2e62909256e8f61a9040ba88689133825177fdf76a001`.

Independent reviewer c06review traced 72.54% and 27.46% of the squared shifted residual to the two balls, with the worst rings at local radii .01195 and .02138. Direct Cartesian versus reconstructed values agreed to 8.9e-12 and weighted residuals to 3.6e-8 on 24 probes. The largest learned effective coefficient exceeded 2e11. The radial sampling misses cancellations between near-dependent tanh functions. The original C06 trainer also chose regularization using a second meridian grid. The first port omitted that guard. Test radial refinement alone, then restore a physics-only guard and compare frozen vs trainable again on the supported space.

## GWJ-018 — Radial resolution and independent regional checks

Opened 15:50 UTC, training/scoring pin `0dfd6c230f9fd4f829ceeb10f42a54880e576ab5`. Repeat GWJ-017A as GWJ-018A with `--Nxx0 144` only, doubling each ball's radial count from 40 to 80 and the exterior's from 72 to 144. Keep all widths, angular resolution and the readout cutoff unchanged. Test the regional hypothesis without fitting to either reference. Before timing this run, score the identical GWJ-017 fields on the 128-grid inner/full apertures, modal error audit and 72/144 flux checks, and compare them directly to both C06 checkpoints on the common development grid. The optimized ring evaluator and flux/Green diagnostics have five passing developer smokes including directed-JVP parity; repeat from this pin.

GWJ-018A completed 15:51 UTC. Doubling radial resolution alone reduced inner field error from .85803 to .0300632, the shifted PDE norm from 1606.75 to .0014455 and the worst absolute field error from 16.75 to .0002454. The new train and disjoint audit merits agreed (2.077e-6 / 2.090e-6). Trainer/cold times were 29.09/32.00 s; peak trainer RSS 3292 MiB. Retain this from-zero checkpoint `4bd245041956421e4e95ad65d1893c6bbd35f3e8215769e991e946913c89546e` as the port control. On C06's grid it scored .0302806 against TP72, .0285425 versus the original C06 first stage, and .0302807 versus the original final solution. Its first-stage field error is 15.3 times C06's and its stage fit took 23.65 s versus 5.98 s for original C06. The grid-refined solution now improves upon the earlier GWJ-014A neural incumbent; it still misses the target.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-017A | 0.858027 | 1.96643 | 1.29797 | 0.451002 | 0.503303 | 0.829508 | 0.857164 | 0.818126 | 0.0723553/0.0341165 | 25.245 |
| GWJ-018A | 0.0300632 | 0.0160478 | 0.0286884 | 0.00479257 | 0.0125596 | 0.0324874 | 0.0300649 | 0.0327991 | 0.0410994/0.0397758 | 31.996 |

The initial frozen and attempted trainable fields are byte-identical; use the A diagnostics for B. Five bounded-ring and direct-flux tests passed. The radial-only and angular-only displacement probes independently isolated the original defect: shifting only radius made max physical residual exceed 5e5, shifting just θ or φ left it below .005. At the doubled radial resolution 99.9944% of squared field error is m=0. The independent shell audit at R=8,10,12,14 identified the polar monopole as 88.39% of shell error. Using the frozen source in the Robin Green integral removed 99.96% and 99.98% of monopole error on its two quadratures, with correction-norm drift .56%. This is evaluation evidence for a radial correction and a possible physical moment if the same deficit persists. The subsequent stage will use only equation and boundary data.

## GWJ-019 — Restore C06's staggered residual guard

Keep the successful doubled radial counts, seed, model width and mode layout. Restore a staggered meridian grid to select numerical regularization and step size by physical residual/Robin rows. Use the historical C06 relative column-norm floor 1e-10 and ridge ladder; each trial must improve both the primary cell-centered objective and the staggered check with positive ψ. The third-cell-offset audit remains independent. The guard can change accepted weights; it is distinct from the TP evaluation. Compare a frozen readout with the same representation and initialized branch in a trainable run. Verify accepted radial motion, field accuracy and elapsed time before selecting a prefix.

GWJ-019A/B opened 15:53 UTC. Pin `09f3f12eca2e083a20b6b5dbe7afeccab51175b4`; run `"$PY" -m pytest -q tests/test_gwj_c06_fit.py tests/test_gwj_c06_basis.py` and compile the changed code. Use the GWJ-003 training and dev scoring commands with `GWJ14_c06_guard_frozen.toml` in `GWJ-019A`, followed by `GWJ14_c06_guard_trainable.toml` in `GWJ-019B`. Start both at zero, use four readout cycles and no reference data. In B the full 144-parameter radial gradient proposes one joint training/guard descent step, backtracked against the nonlinear residuals. Verify movement from initialization and check whether a shorter readout/hidden schedule is needed to match cold time. Score regions/flux/full aperture and confirm the best on the original C06 grid.

GWJ-019A/B complete. On the original C06 grid the frozen network scored .030270504 and the trainable network .030270518, versus .001973622 for C06 stage one. Fit times were 36.61 and 63.30 s, cold trainer process times 42.64 and 65.39 s. The accepted B gradient displacement was only 1.20e-12 in the scaled radial parameters. The fixed-readout gradient has negligible leverage in this ill-conditioned basis. Frozen A is the less costly reproducible prefix. Its public arbitrary-point forward evaluator agreed with the separate meridian contraction to 6.94e-14 on 208 points including the charts' axes and punctures. SHA-256 A `719fe196049aba52cd2cc2c855adbd4e849ce76882bf97cf53a7707986c9611f`, B `164b7ba1db69248d8c1ee8c5aea01d16880489654931d1891dd28517a24ffa02`. Six guarded-fitter/basis tests passed on the pin. Cold seconds below sum the trainer and the standard development scorer.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-019A | 0.0300533 | 0.0160436 | 0.02868 | 0.00479129 | 0.0125566 | 0.0324765 | 0.030055 | 0.0327867 | 0.0410989/0.0397758 | 44.849 |
| GWJ-019B | 0.0300533 | 0.0160436 | 0.02868 | 0.0047913 | 0.0125566 | 0.0324765 | 0.030055 | 0.0327868 | 0.0410989/0.0397758 | 67.616 |

Radial undersampling accounted for most of the coarse-grid failure. Residual weighting (C06's cylindrical-axis-balanced loss versus MP01's weighted chart coverage), the change from global SinhSymTP to the three chart radii, and regularization of spatial modes at chart centers change the approximation and training problem even at identical angular bandwidth. The refined field error has not been attributed to one of these differences. The small guarded A/B difference is below the change with independent scoring resolution. Compare a finite profiled hidden update and the cost of additional unchanged readout cycles, then constrain the dominant radial component with additive fits.

GWJ-019D opened as a timed eight-cycle frozen control on pin `e4113a0ead58026d506f4d78c430a46f1c05c9a4`. Cold-start `GWJ15_c06_frozen_eight_sweeps.toml` using the GWJ-003 commands. Compare with the four-cycle frozen and trained-radial fits. The finite hidden-motion arm GWJ-019C will re-solve the readouts at each radial trial to allow meaningful displacements.

## GWJ-020 — Isolate what a radial correction and the integrated equation recover

Use the stronger verified stage-one prefix after the profiled comparison. The default frozen parent is GWJ-019A. From that one saved prefix, append an independently initialized zero-head chartwise monopole with 8 inner and 18 outer tanh features, one constant per chart, and core_max=.30 for better coverage of the observed R=8–14 shell deficit. This supplies 81 independently fitted effective coefficients. Hold seed, grid, four guarded cycles, earlier weights and the full nonlinear PDE and Robin loss fixed. In B include the squared global Gauss defect with unit coefficient. On the prefix the squared physical defect is about 1.75e-6, comparable to the strong equation loss of 2.09e-6. Fit only to the equation. Use `GWJ15_c06_radial.toml` (A) and `GWJ15_c06_radial_moment.toml` (B) and the explicit `--resume-checkpoint "$RUN/GWJ-019A/checkpoint_final.npz"` if A remains the selected stage-one prefix. Verify each retained parent array and repeat the source/flux integration at both independent resolutions. Config pin `e4113a0ead58026d506f4d78c430a46f1c05c9a4`.

GWJ-019D ended after 70.28 s of trainer process time, 72.52 s through scoring, within 4.91 s of the trained-radial B total. Doubling the readout budget leaves field error unchanged within quadrature variation.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-019D | 0.0300562 | 0.0160451 | 0.0286831 | 0.00479155 | 0.0125571 | 0.0324797 | 0.0300579 | 0.0327899 | 0.041099/0.0397758 | 72.522 |

GWJ-019C opened at pin `67d58bbe66f779999f3c2d65dcc5cbe33a0cfa52`. Use the standard from-zero command and `GWJ14_c06_profile.toml`. In one hidden search try log radial dilation ±.005 about the identical initialized trunk. Solve one full guarded readout cycle at each candidate, with the same initial zero heads, plus the unchanged control. Accept according to both training and guard physics losses and a fresh contraction of the actual saved heads. Complete the remaining three readout sweeps using the winning spatial features. Eight focused tests passed. Compare actual displacement, accuracy and cost with A/B/D before selecting a correction parent.

GWJ-019C accepted a +.005 log dilation, changing every radial slope by +.50125% with exactly unchanged initial biases and branch. Fit time 63.29 s, cold through scoring 67.05 s, versus 72.52 s for the eight-readout frozen arm. C scored .02966045 on the historical C06 grid (.02795083 versus the C06 first-stage field), .0317655 on the full 128 grid and .0294624 on development. Frozen A was .03027050 on the historical grid. The profile improves accuracy by 2.0%; the reference grids agree on the ordering. The exterior and second puncture improve, the first core/overlap regress slightly. The actual saved C06-derived network matches the public Cartesian evaluator on 208 probes within 4.33e-14. Its pure forward checkpoint SHA-256 is `7e40c2c600c9f851a39299b01a0d12786b11ce5b0c9dd9fdd7ecc2a0c5c2dd9b`. The learned displacement is one shared scalar in this arm. It establishes a finite trainable-feature comparison at similar elapsed time. Absolute error remains about fifteen times the original C06 first stage.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-019C | 0.0294624 | 0.0161748 | 0.0288112 | 0.00434846 | 0.0117701 | 0.0318208 | 0.0294638 | 0.0317655 | 0.0410583/0.0397766 | 67.051 |

## GWJ-021 — Three-patch sampling before further objective or optimizer changes

Per research direction, defer the queued GWJ-020 corrections and any change in objective until grid selection. Start with the same GWJ-019C trained-stage recipe, including seed, features, hidden dilation search, physical weights and guard. Record counts of active points after chart coverage, radial spacing near each puncture, through each overlap and in the r=8–14 exterior shell. Score fields on the existing independent grids. A pure sampling change must leave the pointwise network, PDE, physical weight q, Robin condition and reference grids invariant. GWJ-021A pin `67d58bbe66f779999f3c2d65dcc5cbe33a0cfa52` starts from zero with `GWJ14_c06_profile.toml --Nxx2 16`, reducing only azimuth resolution from 24. This isolates point-budget savings while retaining the m≤4 bandwidth. Compare against GWJ-019C. Follow with collocation-only sinh reallocation on the same point budget; test a leaner grid if supported. The original C06 first stage used 221,184 primary interior points. Train and separate guard costs will be reported.

GWJ-021A completed. Reducing azimuth from 24 to 16 cut the primary interior from 288,960 to 192,640 active points. The relative field error differed by 1.7e-9 on development. Fit time was 61.46 s versus 63.29 s for GWJ-019C. The meridian factorizations still have the same number of rows and columns. SHA-256 `5e83e0e5f42cc0d04d58a19657c93be4cb4f09be2caddbd7204694649e7dd432`.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-021A | 0.0294624 | 0.0161748 | 0.0288112 | 0.00434846 | 0.0117701 | 0.0318208 | 0.0294638 | 0.0317655 | 0.0410583/0.0397766 | 65.334 |

GWJ-021B/C pin `e1f370d0b1ea58c91e29bf503f5e41e4fbaeb928`. Run GWJ-003 from zero serially using `GWJ17_grid_reallocated.toml` then `GWJ17_grid_sinh.toml`. Both have 64 × 36 in each ball, 170 × 44 exterior and 16 azimuths, versus A's 80 × 36 and 144 × 44. The 192,320 points in B reallocate chart coverage at nearly constant cost. C changes only the ball sampling widths from .22/.20 to .20/.18 (exterior .065). All three use the original physical maps for the trunk, coverage, PDE and Robin weights, held-out TP grids and flux checks. Independent radial-slice analysis predicted largest shifted/train norm ratios of 1.27 (A), 2.18 (B), 1.01 (C), with the coarse failed GWJ-017 above 4e7. Check this prediction against the full coupled field. The optional C06-weight and finite-Robin shell-moment implementations at this pin remain off in GWJ-021. They passed native C06 parity, manufactured moment and held-out-grid tests in development. Compile the changed modules and run focused sampling/weight/shell tests at the pin.

GWJ-021B's cold error was .0292276 in 64.48 s. Its unchanged split (training/third-cell audit) gave strong residual norms consistent to about one percent. The development gain over A is small. Complete the regional and refined scoring before selecting a grid. Thirteen tests passed at the sampling implementation pin. The independent coverage diagnostic and its two specific tests are pinned at `65aa7d3cd148817cae7c5b2258d6d0c82690bdcd`. It reports stored/active PDE and Robin points for primary, guard and audit separately, distinct radial positions, physical gaps and exactly integrable compact probes around both punctures. The inherited staggered guard repeats its final radial shell; the third-offset audit is disjoint. Compact-probe agreement tests the rule's physical volume and does not measure PDE solution accuracy.

GWJ-021D is a one-factor exterior map check following C. Use `GWJ17_grid_exterior.toml` and the same from-zero trained-stage recipe. The exterior sample-only sinh width .073 increases physical radial sampling density around the binary and the 8–14 shell relative to .065. Check the resulting shell locations and field error. Training physics, pointwise mapping of the branch–trunk field, objective and readout settings stay shared across these comparisons.

GWJ-021C concentrated more ball samples near each center. Each ball gained three radial positions inside its half-mass radius, going from 27 to 30; each lost one overlap ring. The held-out strong/Robin merit agreed more closely with training, but the field slightly regressed relative to B (.0294811 versus .0292276). B reached .02942454 on the historical C06 grid. Near-term field selection therefore favors B over C.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-021B | 0.0292276 | 0.016023 | 0.0285342 | 0.00433261 | 0.0117106 | 0.0315685 | 0.029229 | 0.0315265 | 0.0410488/0.0397768 | 64.481 |
| GWJ-021C | 0.0294811 | 0.0161016 | 0.0286791 | 0.00442962 | 0.011891 | 0.0318448 | 0.0294826 | 0.0318809 | 0.0410629/0.0397765 | 65.309 |

The flux/source columns above used each config's proportional ball counts at matched exterior counts. B/C are directly comparable to each other. Independent reviewer gridreview detected that the 144-ring diagnostics used 54 ball shells on B/C and 80 on A. Repeat all finalist flux and shell comparisons with one fixed integration grid and record actual counts.

GWJ-021D runs at `5299c28cae206a2850da7782df3bcd7f4ac8efab`. The widest gap inside r=8–14 falls from 1.212 to 1.024, although the number of exterior centers strictly inside that band changes from seven to six. GWJ-021E will hold B's radial maps, counts, phi, architecture and four-sweep fit fixed and reduce the polar counts from 36/44 to 29/36. Use `GWJ17_grid_lean.toml` and compare its true primary, guard, near-core quadrature and field errors to B. This changes the factorization row count and probes the additional economy available from the multipatch grid.

GWJ-021D widened only the exterior sampling map to .073. The first exterior radius moved from .01885 to .09060 and the number of exterior shells below 15 fell from 47 to 32. Inner field error rose to .0371725 and overlap 0 rose to .05090, even though the separate full-domain error fell to .01623. Reject for the primary aperture. GWJ-021E removed polar rings and reached .0293679 development error with 156,416 primary interior points in 55.46 s. B reached .0292276 with 192,320 in 64.48 s. E is a useful lower-cost control; choose B for accuracy. Independent review recommends ranking on matched regional and historical scores and verified this same polar control and the finite radial displacement in GWJ-019C.

GWJ-021F opens at implementation pin `ceadea04cb284f41ac8405c3b42bc34ec722d052`. Repeat B from zero using `GWJ17_grid_reallocated.toml --Nxx0 255`, increasing ball/exterior radial counts 64/170 → 96/255 with fixed angles, model, weights and fitting. This checks whether B resolves the present field or still changes materially on radial refinement. Run the coverage command on F with the same override. Recheck all finalists using `--grid-config configs/punctures_3d_multipatch/GWJ14_c06_profile.toml` on the 72/144 flux and shell CLIs. On the fine grid that fixes 80 × 52 in each ball and 144 × 64 in the exterior with 24 azimuths. The accepted grid then governs the additive correction comparison.

GWJ-021F completed in 95.18 s with 288,480 primary interior points and .0294255 development error. The 50% radial refinement had ten exterior shells in 8–14 versus seven for B; agreement of training and guard improved. Field error changed by .000198 absolute and stayed near 3%. This resolves the present first-stage field to roughly one percent of its error across these two training grids; it does not establish precision at 1e-5. B is better on the primary metric and costs 64.48 s cold. Retain its 192,320 primary PDE and 704 Robin rows, with separate 192,352/704 on the selection guard. B saves 33.4% versus the original refined three-patch run and 13.0% versus C06 stage one's 221,184 primary interior points. C06 still has a substantially faster and more accurate stage one. E saved 29.3% of C06's primary points, with a small repeatable penalty on the historical field score (.0295672 versus B's .0294245).

### GWJ-020 resumed on the selected grid

Start all three matched stage-two corrections from the saved GWJ-021B SHA-256 `30a2d0377289034e9f5e9ed9c3bbaea213c3b27c5b05535e8f44c765861ea074`. The current GWJ15 radial, radial_moment and radial_shell configs reproduce the selected grid and the profiled first stage from zero. Compare equation/Robin readout (A), plus the unit global Gauss constraint (B), plus unit mean-squared nonlinear finite-Robin monopole constraints at radii 8, 11 and 14 (C). All append the identical 81-coefficient zero-head radial stage. Use the GWJ-003 commands with `--resume-checkpoint "$RUN/GWJ-021B/checkpoint_final.npz"`. Score at intermediate radii 10 and 12 as an independent shell check. No labels enter any fit. The separate GWJ-022 from-zero control uses `GWJ18_grid_c06_weight.toml`, changing only the interior residual density versus GWJ-021B. Both retain the same outer physical boundary weights; this isolates one algorithmic difference from C06. Confirm the matched maps, all stages and held-out regions before choosing a subsequent correction.

### Closeout at user request

GWJ-020A/B/C and GWJ-022 finished at tested revision `65a8dab0c383120c35728bf904e2b057424b013d`. The three stage-two arms preserved all 24 arrays of the GWJ-021B first stage byte for byte. Their times below include the resumed correction and its development score. The final column for the one-stage GWJ-022 run includes the entire cold solve and development score.

| Arm | Inner | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Inner 128 | Full 128 | Flux/source 144 | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GWJ-020A | 0.0266245 | 0.0136187 | 0.0250623 | 0.00361115 | 0.0098657 | 0.0288486 | 0.0266254 | 0.0283938 | 0.0409278/0.0397798 | 12.493 |
| GWJ-020B | 0.0127917 | 0.00246879 | 0.00801055 | 0.00281855 | 0.00660478 | 0.0139706 | 0.0127875 | 0.00660763 | 0.0400646/0.0398016 | 12.776 |
| GWJ-020C | 0.0111839 | 0.000317726 | 0.00462347 | 0.00407084 | 0.00815387 | 0.0121173 | 0.0111795 | 0.00372425 | 0.0399498/0.0398065 | 13.811 |
| GWJ-022 | 0.00105722 | 0.00177424 | 0.00165928 | 0.00105842 | 0.000846485 | 0.00100761 | — | — | — | 63.083 |

On the historical C06 grid the best two-stage arm, GWJ-020C, reached .0110757 inside radius 15, with full-domain error .00372425 on the separate 128 grid. Its independent fine-grid flux/source defect fell from .001272 to .0001432. At held-out radii 10 and 12 the absolute monopole errors fell from .0001192 and .0001025 to .00002243 and .00001641. The saved two-stage network agreed with the separate ring evaluator within 8.3e-13 on 208 Cartesian points. The checkpoint SHA-256 is `d11dfe67c2ba153b5c0c7e43865c72e64f84a6c4657ea0286fb565a39b804414`.

GWJ-022 finished before the stop request. From zero on GWJ-021B's 192,320-point grid, changing only the physical density of the interior residual to C06's cylindrical-axis-balanced density reduced the development field error from .0292276 to .00105722, a factor of 27.6. The stage fit took 59.47 s, the trainer process 61.00 s, and the trainer plus development scoring 63.08 s. The local checkpoint is `runs/gwj/GWJ-022/checkpoint_final.npz`, SHA-256 `c305b8098b86e12d2cefc9faaa0d9eccd68b09d2ee13d7782e289b68e52e700b`. The last run only completed its standard TwoPunctures development evaluation. Its historical-grid, full-domain, common-grid flux, separate forward-reload and second-seed checks remain open. The roadmap's two-run 1e-5 target remains open.

The proposed GWJ19 low-polar config is an unrun experiment on the older two-stage prefix. The shared Green-kernel refactor and draft shell-degree settings were saved during wrap-up. Training supports the monopole only and rejects higher-degree settings. No additional training, scoring or tests were launched after the stop request.

### GWJ-022 verification on the historical grid and full domain

Completed 2026-12-10 at 16:28 UTC using the original training and evaluation revision `65a8dab0c383120c35728bf904e2b057424b013d`. The checkpoint and stage-one file have the same SHA-256, `c305b8098b86e12d2cefc9faaa0d9eccd68b09d2ee13d7782e289b68e52e700b`. Fresh evaluation processes loaded those saved weights. Each entry below is a physical-volume-weighted relative L2 error in the regular field u, using the authenticated TP72 field norm on the indicated aperture as its denominator.

| Aperture on the 256 × 256 × 64 C06 grid | Retained points | GWJ-022, one stage | Original C06, one stage | Original C06, five stages |
|---|---:|---:|---:|---:|
| r < 15 | 925,440 | 1.04401118e-3 | 1.97362219e-3 | 7.54807143e-7 |
| r < 1,000,000 | 4,194,304 | 5.42741278e-4 | 2.08184215e-3 | 3.30310387e-6 |

The standard 128 × 128 × 32 full-domain check gave 5.42665538e-4 on 524,288 points. The refined full-domain result differs by 0.014% relative. TP60 and TP72 differ by 2.82e-10 on the standard full-domain grid. On the historical inner grid, the weighting-only change from GWJ-021B (2.94245407e-2) reduces field error by 28.2×. GWJ-022 also improves on original C06 stage one in the aggregate, with a larger error in core 0 (1.78190e-3 versus 1.28910e-3). Its overlap-0, core-1, overlap-1 and near-exterior errors are 1.65580e-3, 1.06246e-3, 8.48412e-4 and 9.92259e-4, respectively. The maximum absolute error is 6.49012e-5. The inner error is still about 104 times the roadmap target. Independent review confirmed checkpoint/reference identity and the historical and standard full-domain comparisons.

To reproduce, use the pinned checkout with `PYTHONPATH=src`, the GWJ-003 Python environment and absolute run directory `$RUN`.

```bash
OUT="$RUN/GWJ-022"
CFG=configs/punctures_3d_multipatch/GWJ18_grid_c06_weight.toml
H="$RUN/../punctures_3d_benchmarks/C06_seed503"
TP="$RUN/references/mp01_72x72x32"
for r in 15 1000000; do
  file=archived_control.tsv
  if [ "$r" = 1000000 ]; then file=archived_control_full.tsv; fi
  "$PY" -m pinndorama.solvers.punctures_3d_multipatch.jax_c06_control \
    --config "$CFG" --checkpoint "$OUT/checkpoint_stage_01.npz" \
    --c06-config configs/punctures_3d/C06_multistage_3d.toml \
    --c06-checkpoint "$H/checkpoint_stage_00.npz" --c06-checkpoint "$H/checkpoint_final.npz" \
    --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
    --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius "$r" --output "$OUT/$file"
  "$PY" -m pinndorama.solvers.punctures_3d_multipatch.relative_l2_twopunctures \
    "$OUT/checkpoint_stage_01.npz" --config "$CFG" --tp-binary "$TP.bin" \
    --tp-reference-config "$TP.tp_reference.toml" --other-tp-binary "$RUN/references/mp01_60x60x28.bin" \
    --python-cancellation-free-tp --Nxx0 128 --Nxx1 128 --Nxx2 32 \
    --radius "$r" --output "$OUT/dev128_r${r}.tsv"
done
```

## GWJ-023 — Repeat the GWJ-020 additive correction from GWJ-022

Opened 2026-12-10 at 16:32 UTC. Use the explicit parent `$RUN/GWJ-022/checkpoint_final.npz` (SHA-256 `c305b8098b86e12d2cefc9faaa0d9eccd68b09d2ee13d7782e289b68e52e700b`). Three separate continuations each append one zero-initialized chartwise monopole stage to the same frozen first stage. The 81 effective radial coefficients, stage-two seed 504, four guarded readouts, branch inputs, cell centers, full nonlinear Hamiltonian residual, scaled Robin condition and C06 interior weighting are shared. A uses the equation and boundary alone, B adds the unit squared global Gauss defect, and C also adds the unit mean-squared shell defects at radii 8, 11 and 14. The three correction definitions match GWJ-020A/B/C. Neither reference field enters fitting. Select the arm with lowest development relative L2 inside r<15, retain its prefix if it regresses and report every arm on the common historical grid. Compare against the original two-stage checkpoint as well as stage one and the five-stage benchmark. Count training time from restart separately from parent training time.

Run the normal train and dev score commands from GWJ-003 with `--resume-checkpoint "$RUN/GWJ-022/checkpoint_final.npz"`, outputs `GWJ-023A/B/C`, and configs `GWJ20_c06_weight_radial.toml`, `GWJ20_c06_weight_radial_moment.toml`, `GWJ20_c06_weight_radial_shell.toml`, respectively. For each child, run the GWJ-022 historical comparison at 256 × 256 × 64 over the full domain, with `checkpoint_stage_02.npz` as the neural model, and add `--c06-checkpoint "$H/checkpoint_stage_01.npz"` for the original second stage. Use the explicit r_lt_15 and all masks on that grid for the two aperture scores. Verify saved parent arrays, regional scores and physical flux using the GWJ-021 common quadratures.

Production pin `5f0148df622508581d14a5a894a19025167ef64d`. Stage-two dev field errors A/B/C were .0010207470 / .0010168162 / .0010152585 versus GWJ-022's .00105722. Select C on development before inspecting the reserved-grid ordering. Check the full two-stage solve from zero with `GWJ20_c06_weight_radial_shell.toml` in `$RUN/GWJ-023-replay` and compare the numeric leaves with the continuation. Time a cold replay of the original C06 first two stages using `pinndorama.solvers.punctures_3d.train` and the original C06 TOML truncated to its first two stage tables, retaining every global setting and seed. Verify the replay's weights against archived `checkpoint_stage_01.npz` (metadata step 2). Use separate training processes and report comparable process wall seconds through checkpoint write, excluding reference scoring.

GWJ-023A/B/C completed from GWJ-022. All 24 float64 leaves of the first stage are byte-identical in every child, and each checkpoint records the exact GWJ-022 parent digest. The direct public forward evaluator reloaded the selected child and agreed with independent meridian reconstruction to 1.87e-13 or better in absolute field value across 208 Cartesian probes, including the axes, punctures, overlaps and far exterior.

| Field | Inner r<15 | Full r<10⁶ | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior |
|---|---:|---:|---:|---:|---:|---:|---:|
| GWJ-022 parent | 1.044011e-3 | 5.427413e-4 | 1.78190e-3 | 1.65580e-3 | 1.06246e-3 | 8.48412e-4 | 9.92259e-4 |
| GWJ-023A radial | 1.008547e-3 | 4.536119e-4 | 1.33540e-3 | 1.61921e-3 | 6.93275e-4 | 8.14663e-4 | 9.88697e-4 |
| GWJ-023B radial + Gauss | 1.004518e-3 | 3.407140e-4 | 1.32961e-3 | 1.61183e-3 | 6.96004e-4 | 8.16935e-4 | 9.84167e-4 |
| GWJ-023C radial + Gauss + shells | 1.002940e-3 | 3.390298e-4 | 1.32702e-3 | 1.60860e-3 | 6.97225e-4 | 8.17940e-4 | 9.82418e-4 |
| Original C06 stage 1 | 1.973622e-3 | 2.081842e-3 | 1.28910e-3 | 1.63298e-3 | 2.26447e-3 | 2.04778e-3 | 1.97814e-3 |
| Original C06 stage 2 | 6.747302e-5 | 6.450163e-5 | 5.47231e-5 | 6.06631e-5 | 1.25569e-4 | 8.46595e-5 | 6.09979e-5 |
| Original C06 stage 5 | 7.548071e-7 | 3.303104e-6 | 2.58609e-7 | 3.06183e-7 | 1.00892e-6 | 1.20201e-6 | 7.03970e-7 |

All cells are physical-volume-weighted relative L2 errors in u against the authenticated TP72 field evaluated on the same 256 × 256 × 64 SinhSymTP grid (925,440 inner and 4,194,304 full-domain points). Reference and region definitions match GWJ-022. The independent TP60 field differs by 6.62e-11 on the development aperture. Full paired tables, exact digests and region sample counts are in `$RUN/GWJ-023{A,B,C}/archived_control_full.tsv`. C06's second checkpoint is `$H/checkpoint_stage_01.npz`, SHA-256 `17892cae0290ab24cecd2f509e328fb46ee6045573d81233c6d258d321b10fd4`.

The second-stage fits took 8.46 / 8.64 / 10.50 s (A/B/C). Resumed trainer process times were 10.33 / 10.43 / 12.26 s; development scoring added 2.29 / 2.29 / 2.28 s. Child SHA-256 values are `98dc67ba166ebb9c097e335683b06da7dbf01567ff3080b09568811958ad6e81`, `6bd07c70b49e469ff416da1b96fe5b1fc8dc258aadff7a6b8a11b69421db1427` and `f0022b12dd860e8c1086464f19b693107740b724eb3522b82161f23f4d0e91cd`.

Retain `$RUN/GWJ-023C/checkpoint_final.npz` for this fixed-seed comparison. It reduces inner error 3.93% and full-domain error 37.53% relative to GWJ-022. All five regional errors improve over the parent. Adding shell constraints to B yields a small further aggregate gain; A has the smallest second-core and second-overlap errors of the three. On the fine common Gauss check the outward flux magnitude/source integral was .03981019/.03979957, compared with .03981591/.03980025 for the parent; the signed source-minus-flux defect was −1.06e-5 on the fine rule and −2.38e-5 on the coarse rule. At held-out R=10 and 12 the absolute monopole errors decreased from 2.053e-6 and 1.651e-6 to 1.960e-6 and 1.555e-6.

The independent review reproduced the paired errors and checked the frozen arrays, regional reference denominators, C06 indexing, and the use of physical volume for the moments. After the correction, the polar dipole accounts for 74.7% of the squared error on the four exterior shells. This GWJ-020-style correction fits 81 chart-centered monopole coefficients. Original C06 stage two also refines its radial and polar basis and includes azimuthal modes through m=6. C06 has 14.86× lower inner relative L2 and 5.26× lower full-domain relative L2 at equal stage count. The experiments do not determine how much of that gap each design difference explains. A direct follow-up would fit a polar-enriched correction from the same GWJ-022 parent at matched time. The roadmap's two-run 1e-5 accuracy gate remains open.

Same-machine cold timing check, completed at 16:37 UTC. The neural run from zero took 79.21 s through the trainer's checkpoint write and a further 2.75 s to score both stages on the development grid. Stage-one and stage-two checkpoints reproduced all 24 and 31 numerical arrays from the original parent and selected continuation byte for byte. The cold final file SHA-256 is `3f87908e18f2b7311799a32016dfc2c2324ce1261e5d2ebd39c1556718d30022`; checkpoint metadata records its own timing and lineage. Original C06 took 19.26 s through its two-stage trainer and checkpoint write on this machine. The replay's two and four numerical arrays were byte-identical to the archived one- and two-stage weights. Both timings include interpreter startup, trainer audits and writes. Independent TwoPunctures scoring is excluded from both trainer times. These are single-launch measurements.

The two-stage C06 replay used `$RUN/GWJ-023-c06-replay/C06_stage2.toml`, created by omitting the third through fifth `[[architecture.stages]]` tables and preserving the remaining sections of `configs/punctures_3d/C06_multistage_3d.toml`. The parsed result was checked against a copy of the original parsed config with its stage list sliced to the first two entries. Run `"$PY" -m pinndorama.solvers.punctures_3d.train --config "$RUN/GWJ-023-c06-replay/C06_stage2.toml" --output-dir "$RUN/GWJ-023-c06-replay"`. Training input and checkpoint artifacts for this comparison remain local under `$RUN`.

## GWJ-024 — Five-stage GWJ-022 cascade

Opened 2026-12-10 at 16:50 UTC. Start from the exact saved GWJ-022 first stage, SHA-256 `c305b8098b86e12d2cefc9faaa0d9eccd68b09d2ee13d7782e289b68e52e700b`. Train four additive stages in sequence under one explicit configuration, `configs/punctures_3d_multipatch/GWJ21_c06_weight_five_stage.toml`. Every stage starts from zero correction and freezes all earlier weights. Reproduce the accepted GWJ-023C radial stage at step 2; compare its numeric leaves with the archived two-stage checkpoint. The residual weighting, 192,320-point primary grid, guard, seed 503, physical case and shared branch–trunk convention match GWJ-022. All corrections fit equation and boundary data only.

The five-stage schedule is fixed before evaluation. Stage 3 introduces polar orders through k=6 (full radial features through k=4), keeping m=0, the outer Gauss constraint and monopole shell constraints at R=8,11,14. The previous stage's four-shell angular audit found 74.7% of squared shell error at polar degree one. Stages 4 and 5 fit new radial/polar features, broadening k_full/k_max to 10/18 and 14/26 and real azimuth modes to m≤2 and m≤4. They retain the unit Gauss term. Interior shell constraints use the existing m=0-only fitter and apply at stages 2 and 3. The widths ω=50,60,72 and the increasingly concentrated radial features are explicit in TOML. A previously measured m=2 component alone contributed 1.23e-5 relative error; pure axisymmetric corrections cannot reduce it. Compare every cumulative field even if a correction lowers its training loss and worsens held-out field error.

Use the normal train command with the five-stage config, `--resume-checkpoint "$RUN/GWJ-022/checkpoint_final.npz"` and `--output-dir "$RUN/GWJ-024"`. Run the GWJ-003 development scorer and the GWJ-022 C06 full-aperture control on the parent and each saved correction, using all five original C06 stage checkpoints (zero-based files 00–04). Report the common-grid r<15 and full-domain volume-weighted relative L2 errors, regional diagnostics, timing and frozen-prefix checks. Identify the best stage on development separately from the stage-five output. For diagnostics use the fixed flux quadratures of GWJ-021.

GWJ-024 completed at 16:54 UTC on tested revision `289e76c5cf6b915007fea38270503abd53ca0adc`, config SHA-256 `aa3929d072246ce536dfd260b63189f0fb58d24da23a5da0ae60f17ab0c238a9`. One continuation from the exact GWJ-022 stage-one checkpoint produced stages 2–5. The recomputed second stage matched GWJ-023C in all 31 parameter arrays. Across the complete sequence, the five checkpoints held 24, 31, 39, 55 and 79 float64 arrays. Every earlier array remained byte-identical in the next checkpoint. The NPZ final file equals the stage-five file byte for byte.

The following errors use each cumulative field u, the same Cartesian points, physical-volume weights and authenticated TP72 denominator on the named aperture. The common 256 × 256 × 64 C06 evaluation grid contains 925,440 points at r<15 and 4,194,304 at r<10⁶. The C06 column at stage k uses original checkpoint number k−1. Stage-one fit time was taken from the verified parent history; the subsequent fit times were measured in this run.

| Stage | GWJ inner | GWJ full | C06 inner | C06 full | Fit s |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0440112e-03 | 5.4274128e-04 | 1.9736222e-03 | 2.0818421e-03 | 59.47 |
| 2 | 1.0029400e-03 | 3.3902977e-04 | 6.7473024e-05 | 6.4501631e-05 | 11.15 |
| 3 | 8.3126085e-04 | 2.6084104e-04 | 1.7479329e-06 | 3.6237658e-06 | 4.14 |
| 4 | 8.1740406e-04 | 9.9432264e-05 | 1.0055880e-06 | 3.4770951e-06 | 16.24 |
| 5 | 8.5163289e-04 | 9.8310336e-05 | 7.5480714e-07 | 3.3031039e-06 | 49.19 |

| Stage | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Fine source minus flux |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.781898e-03 | 1.655800e-03 | 1.062459e-03 | 8.484121e-04 | 9.922593e-04 | -1.566178e-05 |
| 2 | 1.327024e-03 | 1.608597e-03 | 6.972247e-04 | 8.179396e-04 | 9.824178e-04 | -1.062161e-05 |
| 3 | 1.125822e-03 | 1.266643e-03 | 6.136866e-04 | 7.511303e-04 | 8.114103e-04 | -7.030721e-06 |
| 4 | 1.157790e-03 | 1.226072e-03 | 8.398841e-04 | 9.702261e-04 | 7.600943e-04 | 1.150975e-06 |
| 5 | 1.218683e-03 | 1.296959e-03 | 9.025704e-04 | 1.033278e-03 | 7.850587e-04 | 1.321702e-06 |

The inner development errors were 1.05722e-3, 1.01526e-3, 8.42949e-4, 8.31213e-4 and 8.66034e-4. Stage 4 was selected on development and confirmed on the historical grid. Relative to each preceding checkpoint, stages 2–4 lowered historical inner error by 3.93%, 17.12% and 1.67%. Stage 5 raised it by 4.19%, with an increase in every inner region. Full-domain error fell after each correction: 37.53%, 23.06%, 61.88% and 1.13%. The separate 128 × 128 × 32 full-grid check also ranked stage 5 first (9.83155e-5 versus 9.94368e-5 at stage 4). Five-stage C06 has 1,128× lower inner error and 29.8× lower full-domain error than the five-stage GWJ checkpoint. The best GWJ inner error still exceeds the 1e-5 roadmap target by a factor of 81.7.

The independent third-offset weighted PDE norm fell from 2.97539e-3 to 2.93904e-3 between stages 4 and 5. Over the same transition, the m=0 contribution to squared relative development error rose from 6.908e-7 to 7.499e-7, accounting for essentially all of the field regression. The fine outer flux magnitude/source at stage 5 was .03979893/.03980026. The coarser signed source-minus-flux discrepancy was −1.18536e-5 versus +1.32170e-6 on the fine integration rule. These values bound the interpretation of the absolute balance. The public forward evaluator agreed with independent meridian reconstruction within 1.87e-13 over 208 probes for both the fourth and fifth saved stages. Independent review checked the ten scored checkpoint hashes, original stage numbering, TP72 identity, aperture counts and stage ordering.

The resumed trainer took 95.37 s through checkpoint write, with another 4.91 s for development scores. This timing covers stages 2–5. The parent trainer previously took 61.00 s in its own process. Peak trainer RSS for the continuation was 5.16 GiB. The retained inner solution is `$RUN/GWJ-024/checkpoint_stage_04.npz`, SHA-256 `45731d12af0372e2b22a915a4657158d776a78d4e871eb09807dd65be6f987cc`; the completed five-stage solution is `$RUN/GWJ-024/checkpoint_final.npz`, SHA-256 `4c1c58e945ebdd0ccb466e86862e43521d7d8356cb50fc9d4a80b86827dfafb9`. The full stage and regional table, maximum errors and input digests are in `$RUN/GWJ-024/archived_control_full.tsv`.

```bash
CFG=configs/punctures_3d_multipatch/GWJ21_c06_weight_five_stage.toml
OUT="$RUN/GWJ-024"
H="$RUN/../punctures_3d_benchmarks/C06_seed503"
"$PY" -m pinndorama.solvers.punctures_3d_multipatch.train \
  --config "$CFG" --output-dir "$OUT" --resume-checkpoint "$RUN/GWJ-022/checkpoint_final.npz"
"$PY" -m pinndorama.solvers.punctures_3d_multipatch.jax_c06_control \
  --config "$CFG" --c06-config configs/punctures_3d/C06_multistage_3d.toml \
  --c06-checkpoint "$H/checkpoint_stage_00.npz" --c06-checkpoint "$H/checkpoint_stage_01.npz" \
  --c06-checkpoint "$H/checkpoint_stage_02.npz" --c06-checkpoint "$H/checkpoint_stage_03.npz" \
  --c06-checkpoint "$H/checkpoint_stage_04.npz" --checkpoint "$RUN/GWJ-022/checkpoint_final.npz" \
  --checkpoint "$OUT/checkpoint_stage_02.npz" --checkpoint "$OUT/checkpoint_stage_03.npz" \
  --checkpoint "$OUT/checkpoint_stage_04.npz" --checkpoint "$OUT/checkpoint_stage_05.npz" \
  --tp-binary "$RUN/references/mp01_72x72x32.bin" \
  --tp-reference-config "$RUN/references/mp01_72x72x32.tp_reference.toml" \
  --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 --output "$OUT/archived_control_full.tsv"
```

## GWJ-025 — Recover the global C06 correction strategy and isolate sampling

Opened 2026-12-10 at 17:04 UTC, following GWJ-024. Start every arm from zero on GW150914. Freeze the original C06 tanh/Fourier trunk, fit the identifiable readout of a rank-four physical-input branch from the nonlinear equation and native outer Robin rows, and freeze each prefix. Fit and inference use JAX x64 kernels. The equilibrated blocked QR and reduced SVD use host LAPACK. Reserve TwoPunctures and the three archived C06 checkpoints for evaluation.

G01 uses the original first three C06 stages with the native collocation and staggered guard. The first gate is the C06-like stagewise error drop and stage-three inner relative L2 at most 1e-5. G02 changes the interior sampling and guard to three spherical charts, with matched active counts. G03 uses the same three charts at about 70% of native counts. Both transport the same loss density into the spherical charts and keep native outer Robin nodes. All use the same native field coordinates, branch width 16 and rank 4, seed 503, stage resolutions in azimuth, bandwidths, stage scales and readout schedule. Counts were chosen before field scoring. Use sequential cold processes, include development scoring in the 900 s gate, and separately report full-domain and inner reserved scores. Repeat a passing configuration from zero. The G04 control lets one native stage continue its readout sweeps subject to the same guard. Output under `runs/gwj/GWJ-025*`.

The first branch/save/reload test passed, including scattered and ring fields against independent NumPy contractions, a physical-input perturbation, and rejection of incompatible checkpoint physics. Stage numbering in the new files starts at 01. Historical C06 numbers its first file 00.

The numerical pin is `c75bb28b6b20b47c023fe41389390a1d69a7175d`. An isolated archive of that commit drives the production runs. Thirty focused configuration, checkpoint, sampling, assessment and multistage tests passed in 16.84 s. Two further tests of the fitter compare JAX field, Hamiltonian and Robin columns after a meridian permutation with native C06 and repeat a small historical optimization sweep. A zero-field scorer smoke returned relative error one in all seven regions.

G01 completed from zero. Its native C06 field matched the three archived C06 partial sums to inner relative differences of 9.93e-13, 1.96e-12 and 6.70e-13 respectively. Against TP72 its reserved inner errors were 1.97362219e-3, 6.74730236e-5 and 1.74793294e-6. The third-stage full-domain error was 3.62376643e-6. Cold trainer time was 44.12 s, development scoring took 2.87 s, and the reserved evaluation with archived controls and fine flux took 17.29 s. Proceed with the matched and reduced sampling arms.

Repeat selection uses the development results. Among spherical samplers meeting the inner gate, repeat the faster one from zero with independent seed 504. If both miss, repeat the recovered native control and diagnose the spherical sampling limits. All arms retain native spectrum sampling to compute the stage scale. Active point savings refer to the interior fit and guard. Scattered evaluations in the spherical sampler have a different arithmetic cost per point than native tensor-grid prefix evaluation.

Matched-budget G02 finished. Stage 3 reached 2.175825e-6 inside r<15 and 2.274635e-6 full domain, in 52.90 s cold through development scoring. Use the actual elapsed times to compare speed. For the native G04 single-stage control, allow up to 100 sweeps and finish the current sweep when its fit time exceeds 44 s, close to the native three-stage training interval. An earlier stop on exhausted guarded updates is recorded.

The reduced G03 sampler met the development gate in 42.23 s at seed 503, reaching 3.27898e-6. Repeat G03 from zero as GWJ-025D using seed 504 on the original numerical pin. G05 (GWJ-025E) is its same-sampling, single-stage time control, using only the original first-stage grid and basis, up to 100 sweeps, and a 40 s fit budget. Also measure the native single-stage control G04 as GWJ-025F. New fit time caps apply only to the controls. Readout convergence may shorten either control.
All metrics below use the regular field and the physical-volume-weighted relative L2 norm against the authenticated TP72 field. Development uses 96 × 96 × 24 inside r<15. The reserved 256 × 256 × 64 grid has 925,440 inner points and 4,194,304 full-domain points to r<10⁶. Cold time is a fresh trainer process through checkpoint write plus the separate development scoring process. Reserved verification includes all stages, direct archived controls, a pointwise forward check and the fine flux quadrature.

| Run / sampling | Seed | Stage 1 inner | Stage 2 inner | Stage 3 inner | Final full | Train s | Dev s | Cold s | Reserved s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · native | 503 | 0.001973622 | 6.747302e-05 | 1.747933e-06 | 3.623766e-06 | 44.12 | 2.87 | 46.99 | 17.29 |
| B · matched spherical | 503 | 0.001754344 | 5.578569e-05 | 2.175825e-06 | 2.274634e-06 | 50.09 | 2.81 | 52.90 | 17.24 |
| C · reduced spherical | 503 | 0.001918046 | 5.443227e-05 | 3.255327e-06 | 8.17246e-06 | 39.52 | 2.71 | 42.23 | 17.41 |
| D · reduced spherical repeat | 504 | 0.001902548 | 5.478854e-05 | 3.673866e-06 | 1.204507e-05 | 38.92 | 2.66 | 41.58 | 18.09 |
| E · reduced spherical single stage | 503 | 0.001918042 | — | — | 0.002008704 | 42.04 | 1.02 | 43.06 | 12.62 |
| F · native single stage | 503 | 0.001973622 | — | — | 0.002081842 | 4.83 | 0.89 | 5.72 | 12.24 |

Per-stage held-out results follow. The PDE and scaled outer Robin columns are RMS values from the independent native audit. Source minus flux uses the one-third-cell-offset 80 × 52 ball / 144 × 64 exterior fine grid with 24 azimuths and both quantities normalized by 4π. Each run’s reserved.tsv includes regional maximum absolute errors, input hashes and point counts.

| Run.stage | Full | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | Off-grid PDE | Robin | Source − flux |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A.1 | 0.002082 | 0.001289 | 0.001633 | 0.002264 | 0.002048 | 0.001978 | 0.03092 | 5.232e-07 | -8.662e-05 |
| A.2 | 6.45e-05 | 5.472e-05 | 6.066e-05 | 0.0001256 | 8.466e-05 | 6.1e-05 | 0.004089 | 4.452e-07 | -1.133e-06 |
| A.3 | 3.624e-06 | 1.958e-06 | 2.006e-06 | 4.646e-06 | 2.984e-06 | 1.149e-06 | 0.0003182 | 4.45e-07 | 1.675e-06 |
| B.1 | 0.001844 | 0.001186 | 0.001494 | 0.00209 | 0.001802 | 0.001752 | 0.03087 | 8.012e-07 | -7.536e-05 |
| B.2 | 4.788e-05 | 5.19e-05 | 5.511e-05 | 0.000117 | 7.255e-05 | 4.788e-05 | 0.004078 | 8.034e-07 | -6.761e-07 |
| B.3 | 2.275e-06 | 2.076e-06 | 2.584e-06 | 4.826e-06 | 3.467e-06 | 1.683e-06 | 0.000324 | 8.03e-07 | 1.389e-06 |
| C.1 | 0.002009 | 0.001252 | 0.001649 | 0.002141 | 0.002002 | 0.001922 | 0.03097 | 1.29e-06 | -8.202e-05 |
| C.2 | 5.708e-05 | 5.059e-05 | 5.316e-05 | 0.0001175 | 7.179e-05 | 4.612e-05 | 0.004084 | 1.297e-06 | -8.3e-07 |
| C.3 | 8.172e-06 | 2.517e-06 | 3.535e-06 | 5.104e-06 | 4.505e-06 | 2.955e-06 | 0.0003549 | 1.297e-06 | 1.434e-06 |
| D.1 | 0.001984 | 0.001245 | 0.001633 | 0.002136 | 0.001988 | 0.001906 | 0.03097 | 9.789e-07 | -8.142e-05 |
| D.2 | 4.23e-05 | 5.06e-05 | 5.331e-05 | 0.000118 | 7.278e-05 | 4.641e-05 | 0.00409 | 9.915e-07 | -5.819e-07 |
| D.3 | 1.205e-05 | 2.307e-06 | 3.56e-06 | 5.31e-06 | 5.165e-06 | 3.403e-06 | 0.0004012 | 9.92e-07 | 1.553e-06 |
| E.1 | 0.002009 | 0.001252 | 0.001649 | 0.002141 | 0.002002 | 0.001922 | 0.03097 | 1.295e-06 | -8.202e-05 |
| F.1 | 0.002082 | 0.001289 | 0.001633 | 0.002264 | 0.002048 | 0.001978 | 0.03092 | 5.232e-07 | -8.662e-05 |

Final checkpoint hashes in the explicit run directories are listed here. Stage files, console logs, dev.tsv, reserved.tsv, flux.json and timing.json are stored alongside them.

- `runs/gwj/GWJ-025A/checkpoint_final.npz` · `04348211aaacb688a9214118a224b15961ad0b5cd56dd53fe6172765fad21e4b`
- `runs/gwj/GWJ-025B/checkpoint_final.npz` · `0aeb6da214f228dec406a9e8c22f73105d061fae4709fa18bd9071f358afed7e`
- `runs/gwj/GWJ-025C/checkpoint_final.npz` · `981c2cbb23c020d6fae0c7c4a92d67c4367c327f4ff4a6b0cb14cc67e388926f`
- `runs/gwj/GWJ-025D/checkpoint_final.npz` · `7ee6da82bbed5014860700894b0a4e0567430c36705b43b434c8b0c44d703806`
- `runs/gwj/GWJ-025E/checkpoint_final.npz` · `b72b04742e89ec56d298294f8ac9882eb451ee4c814a46684f4462664c116307`
- `runs/gwj/GWJ-025F/checkpoint_final.npz` · `6686915740bbf05a07f08f32cbdc805d828713adf72ffca33d692465b5827de4`


The matched-grid stagewise interior counts were 221,312 / 644,160 / 1,473,072 against 221,184 / 645,120 / 1,474,560 native. G03 used 154,624 / 451,040 / 1,034,208. This removes 29.95% of primary fit points in aggregate. Its separate guards used 154,560 / 450,880 / 1,034,112 points, with unchanged native outer Robin rows and native spectrum and diagnostic grids. G03 seed 503 was 10.1% faster than the native run through development scoring on this machine. Three-patch sampling at comparable counts took 5.91 s longer than native. Seed 503’s native solution was the most accurate of the three inside r<15. The matched three-patch solution was the most accurate on the full aperture.

E completed 77 accepted readout sweeps in 40.03 s of fitting. Its single-stage inner error was 589 times the three-stage error at essentially the same cold time. F exhausted guard-accepted improvements after three sweeps and stopped early. Both controls used unchanged first-stage capacity and resolution. Staging here combines new features, higher resolution and additive fitting. This comparison tests the combined schedule.

The 128 × 128 × 32 check on both saved final G03 checkpoints gave 3.27521e-6 / 3.63275e-6 inside r<15 and 8.15972e-6 / 1.20214e-5 over the full domain. TP60 vs TP72 differed by 6.50e-11 and 2.82e-10 on those apertures. The two-seed accuracy gate applies inside r<15. Seed 504 exceeds 1e-5 over the full domain. The fine flux and source agree to about four parts in 100,000 at stage three. Public forward-only reload in fresh processes evaluated 208 held-out points per checkpoint including focal, polar and outer-boundary points. The maximum differences versus independent NumPy contractions were 4.32e-14 and 1.73e-12. The supplementary tables are under `runs/gwj/GWJ-025-checks/`.

Independent review traced the same nonlinear Hamiltonian and physical density through both samplers, checked C06 checkpoint numbering and hashes, verified finite float64 leaves, parent SHA-256 values and byte-identical frozen prefixes, and reproduced the regional, timing and control conclusions. At one binary each fitted effective readout has a minimum-norm lift into the branch-conditioned head. Physics variation in this branch has yet to be learned. Retain GWJ-025C from the reduced grid for the single-case milestone and keep A as the native reproduction baseline. Stop here with the local two-cold-run inner gate satisfied. The next campaign can vary raw Bowen–York S0_y around GW150914 with all other binary inputs fixed, train a shared parameter-dependent branch on those binaries, and evaluate held-out spin values with forward-only inference. The five-stage original C06 result remains the fixed-case accuracy benchmark.

For reproduction, run in a checkout at the numerical revision with the repository environment active and `PYTHONPATH=src`. G01/G02/G03 use `c75bb28b6b20b47c023fe41389390a1d69a7175d`. G04/G05 use `2372550a3e3a9ac6648584175dc733e323b06f23`. The configuration inherits C06 seed 503. Pass 504 only for the reduced-grid repeat. Set `RUN` to the absolute `runs/gwj` directory and `H` to the absolute archived `runs/punctures_3d_benchmarks/C06_seed503` directory. This example reproduces C. A and B use G01 and G02 above. D uses the C config. For E and F use G05 and G04 respectively, and only the first stage/first C06 control when scoring. The checkpoint load and reference identity are verified by the scorer.

```bash
CFG=configs/punctures_3d/G03_global_c06_patch_lean.toml
REG=configs/punctures_3d_multipatch/GWJ14_c06_profile.toml
OUT="$RUN/GWJ-025C"
TP="$RUN/references/mp01_72x72x32"
python -m pinndorama.solvers.punctures_3d.train \
  --config "$CFG" --seed 503 --output-dir "$OUT"
score025() {
  python -m pinndorama.solvers.punctures_3d.global_score \
    --config "$CFG" --region-config "$REG" \
    --checkpoint "$OUT/checkpoint_stage_01.npz" \
    --checkpoint "$OUT/checkpoint_stage_02.npz" \
    --checkpoint "$OUT/checkpoint_stage_03.npz" \
    --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" "$@"
}
score025 --Nxx0 96 --Nxx1 96 --Nxx2 24 --radius 15 --output "$OUT/dev.tsv"
score025 --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 \
  --c06-config configs/punctures_3d/C06_multistage_3d.toml \
  --c06-checkpoint "$H/checkpoint_stage_00.npz" \
  --c06-checkpoint "$H/checkpoint_stage_01.npz" \
  --c06-checkpoint "$H/checkpoint_stage_02.npz" \
  --output "$OUT/reserved.tsv" --flux-output "$OUT/flux.json"
```

The retained config is `configs/punctures_3d/G03_global_c06_patch_lean.toml` (SHA-256 `f2ae0f49d97a46399a4243bf3ca4d3594abb18fedcf0c92244aaab4e4408e3f5`). The evaluation references are `$RUN/references/mp01_72x72x32.bin` (`62e2f391126c81b759d0b4a65df48d0137f18f800abe69113836a1b1a4ff3060`) and its `.tp_reference.toml` (`8fb1a993c7a02f1585d5b849f77e56cde0c2beef45e7765055f5b401ed0935a9`), plus `mp01_60x60x28.bin` (`441204821d4957ed86f2747f2c69c5787f641d07650594835811b5980c7f18aa`) and its sidecar (`ed50db887610ad23764f603c6dfe2f5da0c5e7fdec47b2c284d2624e19c60072`) in the same directory.

Final validation on local arm64 Python 3.12.15, JAX/jaxlib 0.6.2 and NumPy 2.5.5. With the saved C final checkpoint reloaded in a fresh process, the first synchronized JAX forward on 512 meridians × 64 azimuths took 0.417 s including compilation. Three warm evaluations of the entire historical grid (4,194,304 points, same-size batches, arrays returned to host) took 0.378 / 0.372 / 0.370 s. This timing excludes checkpoint I/O, reference evaluation and plotting. No equation solve or runtime correction was used.

Full repository pytest returned 250 passed and three failed in 228.23 s. Both NRPy build fixtures point to historical directory names absent on the parent revision. The actual checked-in symmetricID and 3D applications each built with `make -j2`, passed their executable help check, and cleaned in the isolated checkout. The vendor integrity failure counted ignored Python bytecode in the working tree; it passed on a clean pinned archive with `PYTHONDONTWRITEBYTECODE=1`. All experiment tests passed. Full output and build logs are in `$RUN/GWJ-025-checks`.

## GWJ-026 — Does extending C06's last native-grid sweep recover more digits?

Opened 2026-12-10 at 17:45 UTC. Resume the original C06 four-stage checkpoint `runs/punctures_3d_benchmarks/C06_seed503/checkpoint_stage_03.npz`, SHA-256 `67f3b33044d668990355a1edac8750ebdc526078def8f30e54ac829576ade92a`. The reference fifth-stage weights are in `checkpoint_stage_04.npz` (`c16c41efaff129ab4b8e5d62f4d37737b98f4bb9b892adb53ac193e4a3278205`). A replays one sweep using the original native C06 solver, config and seed 503 at `f7098ca46feb95600bc5bc8c6ef3a4fb6c80ea76`. B allows ten sweeps from the same parent and zero fifth-stage head. Keep all trunk features, bandwidths, stage scaling, loss, guard and grid identical. Record actual accepted sweeps, checkpoints, training time and field error on both apertures. Reference fields are evaluation-only. Use the common historical inner grid as the primary comparison. An inner gain under 5% with no sustained downward trend would make additional sweeps a weak explanation for the slow convergence. In that case test an m=0-only radial–polar enrichment from the same parent. Use output directories `runs/gwj/GWJ-026{A,B}`.

A completed in 140.39 s wall time, with 139.23 s inside the fifth-stage fit. Its ten float64 arrays and all five accepted-stage descriptors are exactly equal to the archived five-stage result. The stage-four prefix was preserved. B launched from the same parent on training pin `690d6a4fd580c80a73e51ca88d4fe5ae8790de29`. Its parsed TOML differs from C06 only in the final sweep cap and diagnostic snapshot flag. The callback writes a portable snapshot after each accepted sweep and leaves the numerical update unchanged. A focused test verified exact enabled/disabled agreement and evaluation-only snapshot handling. Common-grid scoring pin `8c3814de18efdde6e606abc6087c2b1ac45db75c` uses the physical volume weights and a finite-grid Parseval decomposition. Three odd/even/zero-error tests passed, as did a small two-checkpoint smoke. The macOS timing wrapper printed wall, user and system times; its extra hardware-statistics query was denied after successful checkpoint creation. Verify completion from end-of-training output and authenticated weights.

B's first saved sweep is bit-identical to A in all ten numerical arrays. Sweep 2 slightly reduced both merits; on the development grid (96 × 96 × 24, r<15), its relative L2 was 7.79392e-7 against 7.74921e-7 after sweep 1. The training process continued independently. If the reserved comparison meets the weak-gain condition above, test a single specified enrichment against A. In C, stage five will make one sweep with all original radial features available in m=0 for polar orders k=19–26. The original stage assigned only the core radial features to these orders. This adds 128 axisymmetric readout coefficients while leaving the radial slopes and centers, all nonzero-m spaces, initial field and fit/guard points identical. Compare C against A at one sweep each. This tests the radial support of these eight polar orders.

Stopped at the user's request after seven accepted sweeps on 2026-12-10 at 18:04 UTC. The trainer and watcher exited. The last observed output is a diagnostic snapshot, and the proposed enrichment was deferred. Every completed sweep, the stage-four parent and the one-sweep replay were scored in a fresh process. The reserved C06 evaluation grid has 925,440 points inside r<15 and 4,194,304 inside r<10⁶. The reference is the authenticated TP72 field and the field-error norm is the physical-volume-weighted relative L2.

| Stage-five sweep | Inner r<15 | Full r<10⁶ | Training merit | Guard merit | m=0 share of squared inner error | Fit time to snapshot (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.54807143e-07 | 3.30310387e-06 | 0.000262342613 | 0.000264878931 | 91.547% | 134.34 |
| 2 | 7.58822902e-07 | 3.26877205e-06 | 0.000262281296 | 0.000264864864 | 91.636% | 261.25 |
| 3 | 7.58835602e-07 | 3.26874686e-06 | 0.000262281273 | 0.00026486483 | 91.637% | 393.97 |
| 4 | 7.58840835e-07 | 3.26873923e-06 | 0.00026228125 | 0.000264864808 | 91.637% | 516.25 |
| 5 | 7.588451e-07 | 3.26873737e-06 | 0.000262281227 | 0.000264864792 | 91.637% | 667.48 |
| 6 | 7.58848677e-07 | 3.2687377e-06 | 0.000262281204 | 0.000264864779 | 91.637% | 822.85 |
| 7 | 7.5885179e-07 | 3.26873856e-06 | 0.000262281181 | 0.000264864767 | 91.637% | 964.66 |

The inner error rose 0.536% from sweep 1 to 7; the full-domain error fell 1.040%. Almost all the full-domain gain occurred at sweep 2. The four-stage parent had inner/full errors of 1.00558797e-6 / 3.47709513e-6. Retain the original one-sweep C06 fifth stage for the primary inner metric. Refitting this readout gave diminishing returns. The remaining axisymmetric error's origin is unresolved.

Independent review verified all nine scored checkpoint hashes, both aperture counts, the eight frozen prefix arrays and identical fifth-stage radial features. B stopped at 971.98 s wall time. Sweep 7 was saved at 964.66 s. Reserved scoring took 19.50 s. All seven regional errors and their maxima, per-mode squared errors, fit metadata and reference hashes are in `runs/gwj/GWJ-026B/reserved.json`. A's replay is `runs/gwj/GWJ-026A/checkpoint_final.npz` (SHA-256 `26ed6869916311e24004ff4e77cc9923200e35cfe78660989b521b50c226eb12`). The last diagnostic is `runs/gwj/GWJ-026B/sweeps/stage_04_sweep_07.npz` (SHA-256 `841b944a9ae1308d3a9c58182f2b28d6dc8fd3583fbc62855732890795b91452`).

For reproduction set `H` to the absolute archive directory `runs/punctures_3d_benchmarks/C06_seed503` and `RUN` to the absolute `runs/gwj` directory. Set `PYTHONPATH=src` in the pinned checkout and use the repository Python environment. The B command retains its original ten-sweep cap. The observed run was stopped after its seventh snapshot. The training processes have no TwoPunctures input. Physical reference: `$RUN/references/mp01_72x72x32.bin` (SHA-256 `62e2f391126c81b759d0b4a65df48d0137f18f800abe69113836a1b1a4ff3060`), with the matching `mp01_72x72x32.tp_reference.toml` (SHA-256 `8fb1a993c7a02f1585d5b849f77e56cde0c2beef45e7765055f5b401ed0935a9`).

```bash
C06=configs/punctures_3d/C06_multistage_3d.toml
TEN=configs/punctures_3d/C06_stage5_ten_sweeps.toml
TP="$RUN/references/mp01_72x72x32"
parent="$H/checkpoint_stage_03.npz"
python -m pinndorama.solvers.punctures_3d.train --config "$C06" \
  --resume-checkpoint "$parent" --output-dir "$RUN/GWJ-026A"
python -m pinndorama.solvers.punctures_3d.train --config "$TEN" \
  --resume-checkpoint "$parent" --output-dir "$RUN/GWJ-026B"
(
  set -- --checkpoint "$parent" --checkpoint "$RUN/GWJ-026A/checkpoint_final.npz"
  for sweep in "$RUN"/GWJ-026B/sweeps/stage_04_sweep_*.npz; do
    set -- "$@" --checkpoint "$sweep"
  done
  python -m pinndorama.solvers.punctures_3d.c06_sweep_score --config "$TEN" \
    --region-config configs/punctures_3d_multipatch/GWJ14_c06_profile.toml \
    --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
    --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 "$@" \
    --output "$RUN/GWJ-026B/reserved.json"
)
```

### Azimuth-averaged field error after each C06 stage

Evaluated the five archived C06 seed-503 cumulative checkpoints against the authenticated TwoPunctures 72 × 72 × 32 reference above. Each pixel gives the mean of `abs(u_stage - u_TP)` at 128 equispaced, cell-centered azimuths on one physical ring. The inner grid has 160 cylindrical-radius cells and 320 axial cells, with ring centers inside the sphere of radius 15. The exterior has 240 logarithmic radius bins from 15 to 10⁶ and 144 uniform polar-angle cells. Both fields are evaluated directly at each ring. Each figure shares one logarithmic error color scale across its five stages. The plotted quantity has the units of the regular field correction and uses no volume weighting.

| Largest sampled ring-mean absolute error | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Stage 5 |
|---|---:|---:|---:|---:|---:|
| Inner | 9.50e-4 | 9.87e-5 | 3.11e-6 | 2.45e-7 | 2.07e-7 |
| Exterior | 6.37e-6 | 2.66e-7 | 5.05e-8 | 6.12e-8 | 4.69e-8 |

An independent stage-five probe reproduced 9.16048e-10 at cylindrical radius 2 and z = 0 with 128 azimuths. Doubling the azimuth count gives 9.15774e-10 at that ring. A synthetic sign-changing field test checks the order of the absolute value and the average and the physical-to-native coordinate mapping.

From the repository root, using the repository Python environment:

```bash
H=runs/punctures_3d_benchmarks/C06_seed503
RUN=runs/gwj
TP="$RUN/references/mp01_72x72x32"
(
  set --
  for stage in 00 01 02 03 04; do
    set -- "$@" --checkpoint "$H/checkpoint_stage_$stage.npz"
  done
  PYTHONPATH=src python -m pinndorama.solvers.punctures_3d.plot_azimuthal_error \
    --config configs/punctures_3d/C06_multistage_3d.toml "$@" \
    --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
    --inner-output "$RUN/C06-stage-error-maps/inner.png" \
    --outer-output "$RUN/C06-stage-error-maps/outer.png"
)
```

## GWJ-027 — Can a physics-only field-error estimate guide stage-six feature placement?

Opened 2026-12-10 18:32 UTC on the original five-stage C06 seed-503 checkpoint `runs/punctures_3d_benchmarks/C06_seed503/checkpoint_stage_04.npz` (SHA-256 `c16c41efaff129ab4b8e5d62f4d37737b98f4bb9b892adb53ac193e4a3278205`). A and B append 96 frozen, axis-regular, axisymmetric tanh ridge features plus the common constant readout. Both use identical slopes, zero new readouts, the C06 stage-five 264 × 248 × 48 native cell-centered fit grid, midpoint guard, seed 503, full nonlinear 3D Hamiltonian, scaled Robin condition and one variable-projection update. Their center offsets differ. A samples uniformly in the native meridional grid. B retains the same 24 globally placed ridges as A and assigns the remaining 72 centers according to physical cell volume times the squared pilot field correction inside r < 15. The pilot solves a coarse, axisymmetric, linearized defect equation and inhomogeneous Robin condition on the 144 × 112 × 32 spectrum grid. Its field is used only to choose centers. Both checkpoints use ordinary forward-only C06 evaluation.

The primary comparison is historical-grid volume-weighted relative L2 inside r < 15, with the parent and A as controls. For this single-seed test, call a gain material if B beats both by at least 1% and the full-domain error stays within 1% of the parent. Inspect both cores, both overlaps, near exterior, m=0 share, outer flux, source and forward reload. The cutoff is a practical decision threshold. Time each cold process, including the pilot for B. Evaluate TwoPunctures only after the fits.

A/B trained sequentially at `12c968b566c9486d77dae8a7d32d5d9c635ef57a`; cold process times were 5.67 and 5.92 seconds. The historical scorer and post-training pilot audit were pinned at `09526c3406aabde3d3cba8072270661a02d28365`. Both fits accepted one update by the nonlinear merit and shifted-grid guard. Historical inner errors rose from 7.54807e-7 to 7.76829e-7 (A) and 3.02975e-6 (B); full-domain errors fell to 3.29067e-6 (A) and 3.05216e-6 (B). All five original stage descriptors and all ten prefix arrays are identical. All 192 new slope parameters and 24 of 96 centers are shared. A placed 22 centers inside radius 15 and B placed 78. A/B maximum difference between independent ring inference and public forward reload on 208 probes was 4.17e-17 or less.

On the common historical inner grid, define the signed target as mean over phi of TP minus the parent. Rank its 14,460 rings by pilot squared field correction times ring volume. The 1,446 top-ranked rings contained 50.975% of true squared m=0 error using the 144 × 112 × 32 pilot. Volume-only ranking captured 22.398%; the maximum possible share was 91.129%. The signed weighted cosine was 0.429 and the predicted norm was 2.722 times the true norm. The independent 288 × 224 × 32 pilot reached 91.082%, cosine 0.9990 and norm ratio 0.9872. These measurements used the reference only after both arms finished.

**C follow-up, opened 18:37 UTC.** Test whether improving the estimator alone recovers inner accuracy. Keep all original A/B controls, the 144 × 112 candidate-cell grid, 24 fixed global centers, same random draws and stage scale. Sum the finer pilot's inner error mass in each 2 × 2 block before drawing the remaining centers. This follow-up was chosen after the reference audit. Inspect the historical metrics and check inner field error on a separate 320 × 320 × 80 grid. The fine pilot remains a training-only estimate from the equation and Robin condition.

**Closed, retain C06 stage five.** C trained at `2a91ae6007ab9c2cc39d5a57672bafb392e08b9b` and took 6.73 s cold, including 0.80 s in the pilot. B's pilot took 0.16 s. C ran during repository validation, so its time is indicative. The table reports historical-grid physical-volume-weighted relative L2 error of the saved forward field versus TP72. Core and overlap indices follow the regional scoring configuration.

| Checkpoint | r < 15 | Full domain | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior |
|---|---:|---:|---:|---:|---:|---:|---:|
| C06 stage 5 | 7.54807e-7 | 3.30310e-6 | 2.58609e-7 | 3.06183e-7 | 1.00892e-6 | 1.20201e-6 | 7.03970e-7 |
| A uniform | 7.76829e-7 | 3.29067e-6 | 3.13581e-7 | 4.04883e-7 | 1.00859e-6 | 1.20064e-6 | 7.30075e-7 |
| B coarse pilot | 3.02975e-6 | 3.05216e-6 | 2.82061e-7 | 3.43444e-7 | 2.27758e-6 | 4.26942e-6 | 3.03950e-6 |
| C refined pilot | 1.46344e-6 | 4.44189e-6 | 4.48742e-7 | 6.86481e-7 | 1.48291e-6 | 2.11675e-6 | 1.43051e-6 |

The separate 320 × 320 × 80 check inside radius 15 gave 7.58325e-7 for the parent and 1.46233e-6 for C on 1,805,920 retained points. Fine-grid integrated source minus outward-flux magnitude, both normalized by 4π, was +1.69690e-6 (parent), +1.69658e-6 (A), +1.82730e-6 (B) and +1.63379e-6 (C). The source integral was about 0.0397993 in every case. Independent physical-radius differentiation agreed with the scored flux to 2.1e-8 relative. A fresh-process forward check for C agreed with the ring evaluator to 2.78e-17. The A, B, C final NPZ SHA-256 values respectively are `1a6e00a3a4a2b4623ad7eb15c5cc42b6906887626bcbb6958875867d029915c2`, `005aaa93f50636b8757f7a18facac396e36263353bf428a6acac1c48a8088f5e` and `ad82fb167e92cb69806accad384981f5955e96995982be59d6a46088b08cef63`.

The signed cosine of each learned correction with the true missing 3D field inside r < 15 was +0.067 (A), −0.070 (B) and +0.084 (C). C's increment was 1.75 times the norm of the missing field. Its PDE-trained direction gives little scope for improvement from scalar rescaling. The three arms met their residual and grid guards; each missed the primary field threshold. C produced 89 distinct center cells, 77 of the 96 centers inside the aperture. Ridge centers specify where gradients are steepest; individual ridges extend away from their centers.

To separate feature capacity from readout fitting, we projected the signed 288 × 224 pilot correction onto each saved 97-column stage-six field basis on half the inner pilot cells, weighted by physical volume. Checkerboard validation on the other 7,114 cells gave relative field mismatch 0.892 (A), 0.899 (B) and 0.722 (C), with column-normalized SVD cutoff 1e-12. This diagnostic uses only the physics-derived pilot and leaves every checkpoint unchanged. It measures capacity only inside r < 15. The archived probe is `runs/gwj/GWJ-027-checks/probe_span.py`; its orthogonal projection neither enforces outer Robin nor certifies a full-domain result. Independent review recommends trying the signed pilot correction as a readout target or regularizer alongside the full nonlinear residual and Robin guard. This is a new training objective for a future comparison.

Reproduce A/B at the training pin; C and all scorers can use the C pin. From the repo root with the repository Python environment:

```bash
export PYTHONPATH=src JAX_ENABLE_X64=1
RUN=runs/gwj
CHECK="$RUN/GWJ-027-checks"
PARENT=runs/punctures_3d_benchmarks/C06_seed503/checkpoint_stage_04.npz
TP="$RUN/references/mp01_72x72x32"
mkdir -p "$CHECK"
for arm in A B C; do
  case "$arm" in
    A) policy=uniform ;;
    B) policy=defect ;;
    C) policy=defect_fine ;;
  esac
  cfg="configs/punctures_3d/C06_stage6_${policy}.toml"
  out="$RUN/GWJ-027${arm}"
  python -m pinndorama.solvers.punctures_3d.train --config "$cfg" \
    --resume-checkpoint "$PARENT" --output-dir "$out"
  set -- --checkpoint "$out/checkpoint_final.npz"
  if [ "$arm" = A ]; then set -- --checkpoint "$PARENT" "$@"; fi
  python -m pinndorama.solvers.punctures_3d.c06_sweep_score \
    --config "$cfg" --region-config configs/punctures_3d_multipatch/GWJ14_c06_profile.toml \
    --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
    --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 "$@" \
    --output "$CHECK/$arm.json" --flux-output "$CHECK/flux_$arm.json"
done
python -m pinndorama.solvers.punctures_3d.c06_sweep_score --config "$cfg" \
  --region-config configs/punctures_3d_multipatch/GWJ14_c06_profile.toml \
  --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
  --Nxx0 320 --Nxx1 320 --Nxx2 80 --radius 15 --checkpoint "$PARENT" \
  --checkpoint "$RUN/GWJ-027C/checkpoint_final.npz" --output "$CHECK/C_grid_check.json"
python -m pinndorama.solvers.punctures_3d.defect_pilot_audit \
  --config configs/punctures_3d/C06_multistage_3d.toml --checkpoint "$PARENT" \
  --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
  --output "$CHECK/pilot_localization.json"
```

Validation included an analytic manufactured defect with second-order convergence, agreement between explicit 3D and compressed m=0 least squares, default and refined placement compatibility, mixed-stage inference, cold forward reloads and numerical flux checks. The final focused suite, including the 3D float64 Adam-to-SSBroyden smoke, passed all 25 tests in 33.81 s. The full-suite run begun on the A/B scoring pin returned 266 passes and three unrelated failures. Both C build tests expect absent directories; both failed on clean exports before and after this experiment. The vendor-integrity test picked up local Python bytecode and passed on both clean exports. The inputs, outputs and complete test logs remain under `runs/gwj/GWJ-027-checks`. The same runs confirmed both arms' exact frozen prefix, matched slopes and globally reserved centers. This fixed-case result does not measure performance across binaries.

## GWJ-028 — Fit the stage-six readout to the signed physics-derived correction

Opened 2026-12-10 at 18:47 UTC. Resume the original five-stage GW150914 checkpoint `runs/punctures_3d_benchmarks/C06_seed503/checkpoint_stage_04.npz` (SHA-256 `c16c41efaff129ab4b8e5d62f4d37737b98f4bb9b892adb53ac193e4a3278205`). The matched residual-only control is GWJ-027C, `runs/gwj/GWJ-027C/checkpoint_final.npz` (`ad82fb167e92cb69806accad384981f5955e96995982be59d6a46088b08cef63`). The new single update uses the same 96 frozen axisymmetric ridge features plus a constant, seed 503, original stage scale, 264 × 248 × 48 full nonlinear fit and shifted guard, and 288 × 224 × 32 physics-only pilot. The scientific change is a signed auxiliary readout target inside radius 15. The same pilot both selects centers and supplies the signed field correction. Its estimate and all target rows are training-only.

Fit the sum of the squared nonlinear physics merit (interior Hamiltonian plus scaled outer Robin) and the squared volume-weighted mismatch between the stage increment and pilot field. Fix the two blocks to equal squared norm at the zero readout. Physics-only merit must still improve on train and guard grids, the combined objective must improve, and the signed target mismatch must decrease for the signed update. The zero readout preserves the parent if a candidate is rejected. If needed, a bounded line search may interpolate toward the physics-only direction from the same linearization; all step decisions are reference-free. There is one cold training run and no reference-based weight sweep.

Use the GWJ-027 promotion gate: at least 1% lower volume-weighted relative L2 field error than the parent inside r < 15 with full-domain error at most 1% above the parent. Check the archived control, each core, overlap and near exterior, off-grid residual, Robin, source versus flux, signed direction, and an independent 320 × 320 × 80 inner grid. Fresh public forward evaluation must reproduce stored-weight inference and the five-stage prefix and sixth-stage trunk must match the controls exactly. TwoPunctures is evaluation-only. The previously archived 0.722 checkerboard mismatch for a field-only projection used inner cells exclusively; it is a capacity comparison for the pilot, not an expected full-domain result.

Reproduce from the repository root with the repository Python environment. Run the trainer from the original stage-five checkpoint. Both scorers start a new process that evaluates saved weights.

```bash
export PYTHONPATH=src JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
out=runs/gwj/GWJ-028
check=runs/gwj/GWJ-028-checks
cfg=configs/punctures_3d/C06_stage6_signed_pilot.toml
parent=runs/punctures_3d_benchmarks/C06_seed503/checkpoint_stage_04.npz
tp=runs/gwj/references/mp01_72x72x32
region=configs/punctures_3d_multipatch/GWJ14_c06_profile.toml
mkdir -p "$out" "$check"
python -m pinndorama.solvers.punctures_3d.train --config "$cfg" \
  --resume-checkpoint "$parent" --output-dir "$out"
for grid in historical refined; do
  case "$grid" in
    historical) set -- --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 --flux-output "$check/flux.json" ;;
    refined) set -- --Nxx0 320 --Nxx1 320 --Nxx2 80 --radius 15 ;;
  esac
  python -m pinndorama.solvers.punctures_3d.c06_sweep_score --config "$cfg" \
    --region-config "$region" --tp-binary "$tp.bin" --tp-reference-config "$tp.tp_reference.toml" \
    --checkpoint "$parent" --checkpoint "$out/checkpoint_final.npz" "$@" --output "$check/$grid.json"
done
```

**Closed. Accept GWJ-028 as the new inner-accuracy prefix for this fixed binary.** The cold process completed in 6.43 s (4.62 s for the stage fit including 0.79 s to compute the pilot). Training and scoring used `604edf447487a0554a0e4adc32ca2e1275a2545b`. The final checkpoint is `runs/gwj/GWJ-028/checkpoint_final.npz`, SHA-256 `e1e56aa2cfe432b1e2fdb6946796d033516f2975b4cef79ff79530d822eaf4cd`. The 256 × 256 × 64 historical score used 925,440 points inside radius 15 and 4,194,304 in the full domain. The table uses volume-weighted relative L2 field error against the authenticated TP72 reference.

| Checkpoint | r < 15 | Full domain | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior |
|---|---:|---:|---:|---:|---:|---:|---:|
| C06 stage 5 | 7.54807e-7 | 3.30310e-6 | 2.58609e-7 | 3.06183e-7 | 1.00892e-6 | 1.20201e-6 | 7.03970e-7 |
| GWJ-027C residual-only | 1.46344e-6 | 4.44189e-6 | 4.48742e-7 | 6.86481e-7 | 1.48291e-6 | 2.11675e-6 | 1.43051e-6 |
| GWJ-028 signed pilot | 7.41522e-7 | 3.30512e-6 | 2.58455e-7 | 3.04210e-7 | 1.00864e-6 | 1.19738e-6 | 6.87178e-7 |

The historical inner error improved 1.760% versus stage five. Full-domain error rose 0.0611%, within the prespecified 1% tolerance. Both cores, both overlaps and the near exterior improved. On the separate 320 × 320 × 80 grid inside radius 15, the parent scored 7.58325e-7 and the new field scored 7.44752e-7, a 1.790% improvement on 1,805,920 points. This is one deterministic continuation from the original seed-503 prefix.

The accepted update used the joint signed direction at one-quarter amplitude. The full and half steps failed the nonlinear training merit check. The signed target's relative physical-volume mismatch went from 1 to 0.98108 over 14,228 pilot rings. Weighted physics merit improved from 2.62343e-4 to 2.62225e-4, the shifted-grid merit from 2.64879e-4 to 2.64761e-4, and the combined norm from 3.71008e-4 to 3.67431e-4. On the independent physics audit, RMS JR_H went from 1.30073e-4 to 1.30018e-4 and outer Robin RMS rose from 4.44292e-7 to 4.45101e-7. The normalized source integral and outward-flux magnitude were 0.03979927906 and 0.03979758437, respectively. Their difference improved from +1.69690e-6 to +1.69468e-6.

Independent review reproduced the historical inner score, verified the ten frozen prefix arrays and five descriptors, and confirmed all 288 sixth-stage trunk values and the residual scaling are identical to GWJ-027C. A fresh public reload agreed with the ring evaluator within 4.17e-17 on 208 inputs. The signed cosine between the actual stage increment and the missing field rose from 0.084 for GWJ-027C to 0.379 for GWJ-028. The accepted increment has only 4.92% of the norm of the missing field. The stage retained useful directional information, while the physics guard limited its amplitude. A future comparison could retain the signed objective and give the stage features with local support in radius and polar angle to improve the joint field/physics fit. No inference-time correction or pilot solve is required by the saved model.

All 33 focused tests passed, including signed-row agreement with the forward field, normalization and fallback direction tests, configuration and resume validation, existing C06 multistage tests and the 3D float64 Adam-to-SSBroyden smoke. A separate small 15 × 16 × 10 integration check exercised the blended fallback under both physics guards. Changed Python modules compiled and the Git whitespace check passed. Historical evaluation with flux took 16.17 s; the separate inner-grid check took 6.52 s. The public-forward, alignment and independent flux audits are in `runs/gwj/GWJ-028-checks`.

## GWJ-029 — Can a physics-only pilot recover tenfold field accuracy without selecting harmonics by hand?

Opened 2026-12-10 at 19:01 UTC. The accepted six-stage GWJ-028 network, SHA-256 `e1e56aa2cfe432b1e2fdb6946796d033516f2975b4cef79ff79530d822eaf4cd`, is the parent. It scored 7.41522e-7 inside r < 15 and 3.30512e-6 over the full historical domain. Keep its direct forward field and compute one signed Newton correction to the regularized full nonlinear Hamiltonian and scaled outer Robin condition in native SinhSymTP coordinates. Use every real Fourier harmonic from zero through eight, matching the maximum bandwidth already present in the frozen model. The unknowns include both quadratures of every nonzero mode. Full nonlinear source/derivative on azimuthal rings supplies the cross-mode interaction. The pilot has no TwoPunctures input.

Predeclare two meridional/azimuthal grid sizes, 288 × 224 × 48 and 432 × 336 × 64, with the same modal bandwidth. Save and check both corrections before reference scoring. Compare the parent and parent plus each unscaled direct pilot on historical 256 × 256 × 64 and independent 320 × 320 × 80 inner grids. Target an inner relative L2 at most one tenth of the same-grid parent with at most 1% full-domain regression. Check source/flux, independent nonlinear and outer Robin defects, both cores, both overlaps and near exterior. Inspect correction power by mode and compare it with the reference only after solving. Keep the physics-only grid artifact separate from the forward network checkpoint. This experiment tests the attainable correction before neural fitting.

**Closed. Both direct pilots clear the tenfold target on both evaluation grids.** The solve revision is `5b61e23b1e6d2dfa993799535c3aad0e790f161d`. Before opening the TP binary, both completed corrections were saved to `runs/gwj/GWJ-029`. Outer ghost and all raw real-Fourier coefficients are retained in `base.npz` (SHA-256 `04f53ee1fed85ed8246d11915521326bb09b265ccffb39539c5f16337e6df7d7`) and `fine.npz` (SHA-256 `b4c5bb7c1c51633f92f3392c9629b6ccf24c1eb06e094a9e141b8af169dc17a6`). Evaluation revision `186499909387db571e1dc617a8bd997ca8a77c89` scores the unscaled sum of the parent and the interpolated signed correction against the authenticated TP72 field. These are numerical pilot artifacts. GWJ-028 remains the accepted forward neural checkpoint.

| Field | Historical inner r < 15 | Independent inner r < 15 | Historical full domain | Cold pilot time |
|---|---:|---:|---:|---:|
| GWJ-028 network | 7.41522e-7 | 7.44752e-7 | 3.30512e-6 | — |
| Network + base pilot | 3.30131e-8 | 3.29533e-8 | 1.67556e-7 | 8.58 s |
| Network + fine pilot | 9.08221e-9 | 9.12424e-9 | 1.49906e-7 | 22.25 s |

Historical inner improvements were 22.46× and 81.65×, with 19.73× and 22.05× full-domain improvements. The 320 × 320 × 80 inner grid yielded 22.60× and 81.62×. The historical score contains 925,440 inner and 4,194,304 full-domain points. Five historical regional errors follow in the order core 0, overlap 0, core 1, overlap 1, near exterior. Parent: 2.58455e-7, 3.04210e-7, 1.00864e-6, 1.19738e-6, 6.87178e-7. Base: 1.27043e-8, 2.62909e-8, 3.40295e-8, 4.21025e-8, 3.25982e-8. Fine: 4.59684e-9, 7.13330e-9, 1.36435e-8, 1.27960e-8, 8.46178e-9. The largest sampled absolute inner errors fell from 2.08e-7 (parent) to 3.13e-8 (base) and 1.02e-8 (fine).

The solve used the full azimuth-dependent derivative of the nonlinear source and projected the coupled linearization onto 17 real channels. The mode-diagonal meridional systems were preconditioners. Each iteration reconstructed complete rings and applied the cross-mode terms. The normalized projected algebraic residual reached 1.13e-11 (base) and 1.19e-11 (fine). Fine-grid correction energy reported by the solver itself concentrated in m=0 (91.28%), m=2 (8.68%) and m=4 (0.0366%). On the historical inner grid the corresponding fractions were 91.19%, 8.77%, and 0.0366%. Every odd mode and both phases were available. Which modes dominate remains a property of this binary and frozen field.

The independent 129 × 127 × 49 audit differentiated cubic splines of the raw amplitudes and applied the fully nonlinear equation to the combined physical field. Parent/base/fine RMS JR_H was 1.472e-4 / 6.700e-6 / 3.412e-6. Inner RMS was 6.870e-5 / 9.023e-6 / 2.986e-6. Outer scaled Robin RMS was 4.170e-7 / 1.891e-10 / 9.196e-11. All minimum conformal factors exceeded one. In the fine case the independent dimensionless source and outward-flux magnitude (each divided by 4π) were 0.03979927894 and 0.03979775265. Their difference decreased from 1.695e-6 to 1.526e-6. The flux integral has its own quadrature error. Historical and refined field scoring took 13.52 and 6.10 seconds. Physics audits took 7.06 and 8.09 seconds.

Independent review reconstructed a third 195 × 179 × 39 grid with 300,183 retained inner points, its physical volume and cylindrical map, independent parity-aware four-point Lagrange interpolation and complex-exponential Fourier synthesis. Parent/base/fine inner errors were 7.60128e-7 / 3.26727e-8 / 9.03992e-9. The independent script and metrics are archived at `runs/gwj/GWJ-029/review_inner.py` and `runs/gwj/GWJ-029/review_inner.json`. Thirty-two focused tests passed, including manufactured coupled cosine/sine fields with a nonzero odd mode, second-order meridional convergence, duplicate-free angular channels and phases, the axisymmetric limit, interpolation/derivative/flux fixtures, native frozen-prefix equivalence, artifact compatibility, and the 3D float64 Adam-to-SSBroyden smoke. Changed Python modules compiled and Git whitespace checks passed.

**Next neural benchmark.** Freeze GWJ-028 and fit the fine pilot's full signed modal field with a JAX three-patch branch–trunk correction. Its input features and output bandwidth can stay common to future binaries. On the historical inner grid, keeping the volume-weighted neural mismatch below 8.7% of the fine correction's norm is sufficient by the triangle inequality to retain at least a tenfold gain, even with unfavorable error alignment. Measure that mismatch on independent points, then verify the saved network against the nonlinear PDE, Robin, flux and the held-out TP field, including the full domain. Only the pilot feasibility test was run here.

From the repo root with the repository Python environment:

```bash
export PYTHONPATH=src JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
out=runs/gwj/GWJ-029
cfg=configs/punctures_3d/C06_stage6_signed_pilot.toml
parent=runs/gwj/GWJ-028/checkpoint_final.npz
settings=configs/punctures_3d/GWJ029_fourier_pilot.toml
region=configs/punctures_3d_multipatch/GWJ14_c06_profile.toml
tp=runs/gwj/references/mp01_72x72x32
mkdir -p "$out"
for level in base fine; do
  python -m pinndorama.solvers.punctures_3d.fourier_pilot_run \
    --config "$cfg" --checkpoint "$parent" --settings "$settings" \
    --resolution "$level" --output "$out/$level.npz"
done
for level in base fine; do
  python -m pinndorama.solvers.punctures_3d.fourier_pilot_physics \
    --config "$cfg" --checkpoint "$parent" --region-config "$region" \
    --pilot "$out/$level.npz" --output "$out/physics_$level.json"
done
for grid in historical refined; do
  case "$grid" in
    historical) set -- --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 ;;
    refined) set -- --Nxx0 320 --Nxx1 320 --Nxx2 80 --radius 15 ;;
  esac
  python -m pinndorama.solvers.punctures_3d.fourier_pilot_score \
    --config "$cfg" --checkpoint "$parent" --region-config "$region" \
    --tp-binary "$tp.bin" --tp-reference-config "$tp.tp_reference.toml" \
    --pilot "$out/base.npz" --pilot "$out/fine.npz" "$@" --output "$out/$grid.json"
done
```

## GWJ-030 — Training the DeepONet branch and spatial readout on GW150914

Opened 2026-12-10 at 19:27 UTC from revision `e4379723be04098499b91c3b24d83efd3830e0b4`. Start each run from zero and use only the GW150914 Hamiltonian residual and scaled outer Robin condition for training. In GWJ-025C/D, the rank-four head was constructed after fitting the effective coefficient vector with a fixed random branch. Here each new stage first trains the physical branch against the equation, then fits its spatial readout conditional on that branch. Freeze the completed stages. Keep the C06 radial tanh features, polar basis and shared real Fourier modes fixed. The model represents one global SinhSymTP field, sampled on two puncture-centered balls and the exterior chart. No reference solutions, numerical correction fields or warm-start checkpoints enter the training command.

Use G06 at seeds 503 (A) and 504 (B), with the same grid counts, width, rank, loss and three stage resolutions as GWJ-025C/D. Compare with the original C06 stage 1–3 fields and its five-stage fixed-case benchmark of 7.55e-7. G07 (C) gives the first stage up to 100 readout sweeps and 45 s of local fitting as a single-stage time control. Run cold processes sequentially. Record branch-only changes to the physical merit, as well as the error after the spatial readout. The target is two cold runs reaching inner volume-weighted relative L2 at most 1e-5 within 900 seconds including development scoring. Verify the saved weights on the historical 256 × 256 × 64 grid against TP72, with full-domain, regional and flux results and public evaluator reloads. A single binary identifies the output at that physical input only.

From the repository root with the repository Python environment active:

```bash
export PYTHONPATH=src JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
REG=configs/punctures_3d_multipatch/GWJ14_c06_profile.toml
TP=runs/gwj/references/mp01_72x72x32
cold_deeponet() {
  local cfg="$1" out="$2" seed="$3" count="$4" i
  local -a stages=()
  mkdir -p "$out"
  python -m pinndorama.solvers.punctures_3d.train \
    --config "$cfg" --output-dir "$out" --seed "$seed"
  for ((i=1; i<=count; ++i)); do
    stages+=(--checkpoint "$out/checkpoint_stage_$(printf '%02d' "$i").npz")
  done
  python -m pinndorama.solvers.punctures_3d.global_score \
    --config "$cfg" --region-config "$REG" "${stages[@]}" \
    --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
    --Nxx0 96 --Nxx1 96 --Nxx2 24 --radius 15 --output "$out/dev.tsv"
}
cfg=configs/punctures_3d/G06_multistage_deeponet.toml
cold_deeponet "$cfg" runs/gwj/GWJ-030A 503 3
cold_deeponet "$cfg" runs/gwj/GWJ-030B 504 3
cold_deeponet configs/punctures_3d/G07_deeponet_single.toml runs/gwj/GWJ-030C 503 1
```

**A–C trained at `b3fe144dca98157d896d679bf8bc0b7e974fa383`.** Both multistage runs passed the development gate in about 46 s. Independent inspection found that the hidden weights of the physical-input branch stayed exactly at initialization in all six stages. Five branch output layers changed. The initial output projection was zero and every stage accepted at most one branch update, so the input-to-hidden gradient was zero on the only accepted update. The spatial readout accounted for over 99.7% of the weighted merit reduction. This limits what A/B demonstrate about training the network.

**D–F follow-up, opened before launching D.** Change only the branch initialization to give the hidden weights a physical-field derivative at the first step. Matched hidden neurons with opposite output weights preserve the exact zero starting field. Repeat the same three-stage cold runs and single-stage time control. Check the physical residual before and after the branch fit, and measure changes in both the input-to-hidden weights and the output projection against each stage’s actual seeded initialization. Score the full trained network and frozen prefixes as above. Stop after the reserved checks and two repetitions of the fixed-case target.

```bash
cfg=configs/punctures_3d/G08_deeponet_hidden.toml
cold_deeponet "$cfg" runs/gwj/GWJ-030D 503 3
cold_deeponet "$cfg" runs/gwj/GWJ-030E 504 3
cold_deeponet configs/punctures_3d/G09_deeponet_hidden_single.toml runs/gwj/GWJ-030F 503 1
```

D–F use numerical revision `7a19ab3936016828292984458482598f17705bb8`. This changes the branch initialization and retains the full nonlinear Hamiltonian, shifted sample guard, outer Robin condition, stage rescaling, global field ansatz and readout optimizer from A–C. At each stage the branch can first adjust the amplitudes of three independent radial monopole features. Each accepted Gauss–Newton update must reduce both the training and shifted-grid physics norm. Then the branch is fixed and all angular channels in the rank-by-feature spatial readout can train. The tanh slopes and centers of the spatial trunk remain those drawn at initialization. Inference evaluates the saved branch, contracts it with the learned readout, and sums the scaled stage fields.

The following example reproduces the reserved-grid comparison and public forward evaluation for D. Repeat with the matching config and checkpoint paths for the other arms. The independent refined inner check uses `320 320 80` at radius 15, and the lower-resolution reference check uses `128 128 32`, radius 1000000 and the authenticated TP60 binary and sidecar.

```bash
out=runs/gwj/GWJ-030D
cfg=configs/punctures_3d/G08_deeponet_hidden.toml
H=runs/punctures_3d_benchmarks/C06_seed503
python -m pinndorama.solvers.punctures_3d.global_score \
  --config "$cfg" --region-config "$REG" \
  --tp-binary "$TP.bin" --tp-reference-config "$TP.tp_reference.toml" \
  --checkpoint "$out/checkpoint_stage_01.npz" --checkpoint "$out/checkpoint_stage_02.npz" \
  --checkpoint "$out/checkpoint_stage_03.npz" --c06-config configs/punctures_3d/C06_multistage_3d.toml \
  --c06-checkpoint "$H/checkpoint_stage_00.npz" --c06-checkpoint "$H/checkpoint_stage_01.npz" \
  --c06-checkpoint "$H/checkpoint_stage_02.npz" --Nxx0 256 --Nxx1 256 --Nxx2 64 --radius 1000000 \
  --output "$out/reserved.tsv" --flux-output "$out/flux.json"
python -m pinndorama.reproducibility.evaluate punctures-3d --config "$cfg" \
  --checkpoint "$out/checkpoint_final.npz" --coords runs/gwj/GWJ-025-checks/probe.txt \
  --output "$out/public_probe.txt"
```

**Measurement conventions.** Inner and full errors use the regular field `u`, with physical-volume-weighted relative L2 against the authenticated TP72 solution. The historical grid has 925,440 points inside radius 15 and 4,194,304 over the full aperture to radius 1,000,000. Core, overlap and near-exterior masks use the common GWJ14 regional TOML. The independent nonlinear and boundary diagnostics use 65 × 65 × 33 native samples. Source and outward flux magnitudes use the fine three-chart quadrature, divided by 4π. Cold time includes a fresh trainer through checkpoint writes and a fresh development scorer. Reserved-grid verification and forward inference are timed separately. All runs used local arm64 Python 3.12.15, JAX 0.6.2 with x64 enabled, and NumPy 2.5.5. The weighted QR and reduced SVD run in host LAPACK.

The three-stage model uses azimuthal bandwidths 4, 6 and 8, with 32, 40 and 48 collocation azimuths. The single-stage controls measure additional training of the original network against the combined effects of residual rescaling, new spatial features and increased resolution in the multistage schedule.

| Run | Stage training and audit times (s) | Accepted readout sweeps | Final development inner | Train (s) | Dev (s) | Cold (s) |
|---|---|---|---:|---:|---:|---:|
| A · seed 503 | 4.87 / 8.07 / 29.23 | 4 / 2 / 2 | 3.285782e-6 | 42.86 | 3.11 | 45.97 |
| B · seed 504 | 4.88 / 8.55 / 29.04 | 4 / 2 / 2 | 3.617663e-6 | 43.11 | 2.75 | 45.86 |
| C · single-stage A control | 46.55 | 93 | 1.917091e-3 | 46.98 | 0.92 | 47.90 |
| D · paired, seed 503 | 4.45 / 8.05 / 27.23 | 4 / 2 / 2 | 3.285782e-6 | 40.31 | 2.83 | 43.14 |
| E · paired, seed 504 | 4.34 / 7.93 / 27.28 | 4 / 2 / 2 | 3.617663e-6 | 40.14 | 2.75 | 42.89 |
| F · single-stage D control | 46.57 | 92 | 1.917091e-3 | 46.99 | 0.86 | 47.85 |

**Which network parameters learned?** Independent reconstruction from the two seeds shows that D changed the branch’s hidden weights and biases in all three stages. The L2 changes were 8.98e-4, 4.56e-5 and 1.28e-6. E changed them by 6.13e-4 and 3.41e-5 in its first two stages. Its third-stage branch proposal failed the guard, and its spatial readout alone trained that correction. Actual hidden activations, branch output parameters and readout weights changed in each of the five accepted prefits. The branch-only fits accounted for at most 0.213% of the reduction of the weighted nonlinear training norm in any D/E stage. Their contribution was largest in stage one. At one binary, different branch parameters and spatial readouts can yield effectively the same field. This explains why enabling hidden updates can change the trained parameters while preserving the fixed-case accuracy observed in A/B.

**Reproduction inputs and output identities.** G08 SHA-256 is `43bcf316d8136b96aabf8150f33c1ee308494a2d37f4d4623411ba41a850ae41`. G09 is `6c7ab59ede001907cda21064d0ca8ff97d64015b4694eac2f9c375d91b8b8661`. The science config `configs/punctures_3d/C06_multistage_3d.toml` is `8b30645560577d427f6728553d09ab30fe9add0f9b398ac4e18417bbaf1a4734`. The authenticated `runs/gwj/references/mp01_72x72x32.bin` and its `.tp_reference.toml` sidecar have hashes `62e2f391126c81b759d0b4a65df48d0137f18f800abe69113836a1b1a4ff3060` and `8fb1a993c7a02f1585d5b849f77e56cde0c2beef45e7765055f5b401ed0935a9`. The independent `mp01_60x60x28.bin` and its sidecar in the same directory are `441204821d4957ed86f2747f2c69c5787f641d07650594835811b5980c7f18aa` and `ed50db887610ad23764f603c6dfe2f5da0c5e7fdec47b2c284d2624e19c60072`.

Final network files are at `runs/gwj/GWJ-030{A,B,C,D,E,F}/checkpoint_final.npz`. The saved stage files, timing and scoring tables are alongside each network. The SHA-256 identifiers are:

| Run | Final file SHA-256 |
|---|---|
| A | `65010f9b233e977d03db87e4f44aa097faca6a54172a57661725be3f410b0634` |
| B | `2224ccc8dc47ccd53ffe759c493378430d07e027de53c3e1c0d9568d421dd783` |
| C | `89112c0154ce368a7e7df8cb0bafb0b3aa1bd3390dc092be417f383e7e0012a7` |
| D | `860ed49e299a0e8ea31d1f961d48115783ee625e8de4575b2a85558663d1d5d8` |
| E | `f220deb3c58cb7b4c276fcf86dfa0add0a38bacf45ab88573b758b269c56495f` |
| F | `3ba17180ed090d9723ebff2b5009f6a18c3a873d85cdc76f4557a97f016586b6` |

**Historical grid and physics checks after each stage.** Each row scores the sum of the frozen prefix and the current stage from the saved network. The corresponding `reserved.tsv` contains the unrounded values, per-region maximum absolute errors, counts and artifact hashes.

| Run.stage | Inner | Full | Core 0 | Overlap 0 | Core 1 | Overlap 1 | Near exterior | RMS JR_H | Robin RMS | Source − flux |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A.1 | 0.00191804 | 0.00200869 | 0.00125196 | 0.00164899 | 0.00214063 | 0.00200215 | 0.00192236 | 0.0309674 | 1.29258e-06 | -8.20218e-05 |
| A.2 | 5.44368e-05 | 5.70975e-05 | 5.05892e-05 | 5.31667e-05 | 0.000117482 | 7.17948e-05 | 4.61276e-05 | 0.00408407 | 1.29974e-06 | -8.30347e-07 |
| A.3 | 3.26187e-06 | 8.23054e-06 | 2.51948e-06 | 3.54206e-06 | 5.10408e-06 | 4.50794e-06 | 2.96331e-06 | 0.000355128 | 1.2993e-06 | 1.43388e-06 |
| B.1 | 0.00190255 | 0.00198439 | 0.00124497 | 0.0016335 | 0.0021359 | 0.00198804 | 0.00190585 | 0.0309666 | 9.78426e-07 | -8.14194e-05 |
| B.2 | 5.47886e-05 | 4.23049e-05 | 5.06018e-05 | 5.33091e-05 | 0.000117956 | 7.27796e-05 | 4.64095e-05 | 0.00409021 | 9.91192e-07 | -5.81892e-07 |
| B.3 | 3.6738e-06 | 1.20437e-05 | 2.30739e-06 | 3.56031e-06 | 5.30974e-06 | 5.16518e-06 | 3.40267e-06 | 0.000401189 | 9.9163e-07 | 1.55273e-06 |
| C.1 | 0.00191804 | 0.0020087 | 0.00125196 | 0.00164898 | 0.00214063 | 0.00200215 | 0.00192235 | 0.0309674 | 1.29815e-06 | -8.20215e-05 |
| D.1 | 0.00191804 | 0.00200869 | 0.00125196 | 0.00164899 | 0.00214063 | 0.00200215 | 0.00192236 | 0.0309674 | 1.29258e-06 | -8.20218e-05 |
| D.2 | 5.44368e-05 | 5.70975e-05 | 5.05892e-05 | 5.31667e-05 | 0.000117482 | 7.17948e-05 | 4.61276e-05 | 0.00408407 | 1.29974e-06 | -8.30347e-07 |
| D.3 | 3.26187e-06 | 8.23054e-06 | 2.51948e-06 | 3.54206e-06 | 5.10408e-06 | 4.50794e-06 | 2.96331e-06 | 0.000355128 | 1.2993e-06 | 1.43388e-06 |
| E.1 | 0.00190255 | 0.00198439 | 0.00124497 | 0.0016335 | 0.0021359 | 0.00198804 | 0.00190585 | 0.0309666 | 9.78426e-07 | -8.14194e-05 |
| E.2 | 5.47886e-05 | 4.23049e-05 | 5.06018e-05 | 5.33091e-05 | 0.000117956 | 7.27796e-05 | 4.64095e-05 | 0.00409021 | 9.91192e-07 | -5.81892e-07 |
| E.3 | 3.6738e-06 | 1.20437e-05 | 2.30739e-06 | 3.56031e-06 | 5.30974e-06 | 5.16518e-06 | 3.40267e-06 | 0.000401189 | 9.9163e-07 | 1.55273e-06 |
| F.1 | 0.00191804 | 0.0020087 | 0.00125196 | 0.00164898 | 0.00214063 | 0.00200215 | 0.00192235 | 0.0309674 | 1.29809e-06 | -8.20215e-05 |

On this grid the original C06 stages 1, 2 and 3 scored 1.97362e-3, 6.74730e-5 and 1.74793e-6 inside radius 15. D’s first two fields had lower inner errors than C06 at the corresponding stages. Its third-stage error was 1.87× the original third-stage error and 4.32× the original five-stage error. With the same reduced three-patch sampling, the older fixed-branch GWJ-025C/D reached 3.25533e-6 and 3.67387e-6. Hence the branch training has no observed fixed-case advantage over those controls. G08’s staged training did have a large advantage over continuing its own first stage for almost five seconds longer. That control finished at 1.91804e-3, 588× the three-stage inner error at seed 503.

For D/E, the final source integral divided by 4π was 0.0397992772 / 0.0397992779 and the outward flux magnitude divided by 4π was 0.0397978433 / 0.0397977252. This recovers 99.9964% / 99.9961% of the source on the fine quadrature. The full-domain seed-504 error is above 1e-5. The repeatability gate applies to the inner aperture.

**Independent verification and decision.** On the refined 320 × 320 × 80 TP72 grid, D/E scored 3.26003e-6 / 3.65925e-6 inside radius 15. On the separate 128 × 128 × 32 TP60 check, inner errors were 3.28191e-6 / 3.63270e-6 and full errors 8.21801e-6 / 1.20198e-5. The historical full-grid verification, including flux, took 17.2 / 16.8 / 12.5 s for D/E/F; the refined and alternate-reference evaluations took 8.77 s and 2.46 s for both networks combined. A/B/C historical verification took 18.1 / 17.2 / 12.2 s separately. The pre-existing TP binaries were reused for all scores.

The public evaluator loaded the D/E final weights in fresh processes. On 208 held-out points, the largest absolute discrepancies from an independently reconstructed NumPy physical-input vector, branch, readout and stage sum were 4.40e-14 / 1.72e-12. Parent hashes, float64 leaves and byte-for-byte frozen stage arrays and histories matched at every checkpoint. Independent review also checked the paired initializer’s zero field, traced each trained layer, and confirmed all A–F decisions from the raw files. The new smoke tests reconstruct branch-only and final nonlinear and Robin merits through a second field evaluation and exercise rejection, reload and config validation. The existing global fitter, gridding, scoring and native float64 Adam-to-SSBroyden checks passed. Test outputs, exact verification commands and timings are in `runs/gwj/GWJ-030-checks` and `runs/gwj/GWJ-030-DEF-checks`.

The retained D checkpoint loaded in 0.005 s. Its first batch of 32,768 values took 0.665 s including JAX compilation. Three subsequent complete evaluations of 4,194,304 field values, with results returned to the host in 512-meridian batches, took 0.919, 0.505 and 0.395 s. These measurements use only the network. They exclude reference interpolation and evaluation metrics.

**Closed, 2026-12-10 at 19:38 UTC.** Retain GWJ-030D and G08 for fixed-case forward inference. Both independent cold seeds cleared the inner 1e-5 target within 44 s of training plus development scoring. C06 remains the fixed-case accuracy benchmark. The later one-parameter campaign can vary raw Bowen–York `S0_y` while keeping the other binary inputs fixed, with shared branch and head weights trained across the selected binaries and a held-out spin. This campaign used only GW150914.

## GWJ-031 — MareNostrum debug reproduction of GWJ-030D

Opened 2026-12-10 at 19:46 UTC. Reproduce the three-stage GW150914 DeepONet from zero at seed 503 using the exact GWJ-030D code revision `7a19ab3936016828292984458482598f17705bb8` and `configs/punctures_3d/G08_deeponet_hidden.toml` (SHA-256 `43bcf316d8136b96aabf8150f33c1ee308494a2d37f4d4623411ba41a850ae41`). Use the authenticated TP72 field for evaluation after training. The primary run uses JAX on one GPU. A separate cold process on the same node runs JAX on CPU with identical physics, initialization, grid and readout schedule. The local seed-503 trainer took 40.31 s.

Use the three stage checkpoints to check a decreasing historical inner error, final inner error ≤1e-5 and agreement with the local stagewise inner and final full-domain errors. Treat a difference above 5% relative to a baseline field-error metric as requiring investigation. Compare the actual predicted fields separately. LAPACK, platform floating-point arithmetic, environment and timing metadata can differ across machines. Recheck forward reload, float64 and the frozen prefix chain. Compare trainer times through checkpoint write independently of queue wait, transfers and field scoring.

The portable trainer invocation for both backends is `python -m pinndorama.solvers.punctures_3d.train --config configs/punctures_3d/G08_deeponet_hidden.toml --seed 503 --output-dir OUTPUT` with `PYTHONPATH=src` and JAX x64 enabled. A source archive from `git archive` has SHA-256 `a16af270a1d46eb0b2726a6e39d35bfdd6a4285374cf282013e26791a332d151`. Run artifacts and launcher provenance are under `runs/gwj/GWJ-031/`.

The first resource request (eight cores and one GPU) was rejected by Slurm before job creation. The accepted allocation requests used one NVIDIA GPU, 20 physical CPU cores, a single task and a 20-minute wall limit on `acc_debug`. Job `49975059` acquired a node but failed both import checks before training. Its scratch Python environment contained JAX directories without package files. The persistent project environment passed a new import check with Python 3.12.1, JAX 0.6.2, NumPy 2.5.4, SciPy 1.18.1 and SymPy 1.14.0. Job `49975091` uses that environment and the original verified archive. Its training wrapper is archived locally at `runs/gwj/GWJ-031/retry/train.sh`, SHA-256 `ce0d2f163005e29ace9bdd81486a700b7ad7b02ea1a9a5ffbfc51ae56a83edcc`. Each backend gets its own process and output directory. JAX x64 is asserted before each training invocation and the linear algebra thread count follows the 20-core request.

**Execution.** Slurm job `49975091` ran from 19:49:58 to 19:52:32 UTC on 2026-12-10. Both processes exited successfully. The Intel Xeon Platinum 8460Y+ node had an NVIDIA H100. Slurm reported 40 allocated logical CPUs for 20 requested CPUs with two hardware threads per core. JAX reported `CudaDevice(id=0)` and `CpuDevice(id=0)` in the respective processes. Both runs used the same extracted source tree and config file. The staged input contained no reference fields or parent checkpoint. The GPU ran first and the CPU second. Each fresh-process time includes backend startup and compilation, fitting, audits and checkpoint writes. The full allocation also includes module setup, extraction and runtime probes.

| Backend | Stage 1 (s) | Stage 2 (s) | Stage 3 (s) | Fresh trainer (s) |
|---|---:|---:|---:|---:|
| Local Mac CPU · GWJ-030D | 4.45 | 8.05 | 27.23 | 40.31 |
| MareNostrum H100 | 13.65 | 16.50 | 36.87 | 68.66 |
| MareNostrum CPU | 9.32 | 12.69 | 37.41 | 61.65 |

Each backend accepted one branch update per stage and 4 / 2 / 2 spatial readout sweeps. At stage 3, all three had off-grid RMS JR_H of 3.55128e-4 and scaled outer Robin RMS of 1.29930e-6. The H100 process includes host LAPACK QR/SVD and host-side data movement; the 68.66 s measurement describes this mixed implementation. At this workload it took 7.01 s longer than the same-node CPU run. A single timed run per backend establishes observed times for reproduction.

All eight transferred network files passed the checksums generated on the compute node. Local results are under `runs/gwj/GWJ-031/job-49975091/`. The final GPU file `gpu/checkpoint_final.npz` has SHA-256 `d8aaf8ef7d238a20f0f34d494bedbc87e39d1c1d8a72b9eab48a41a3e6868b2e`, and `cpu/checkpoint_final.npz` has `7debce02e9348009bb063b5e1a2e1ddc33b81d41a639977c506e724a40b1405f`. Both have the original G08 physical parameters and seed. Checkpoint archives include backend-specific elapsed timings. Scoring uses the checked local evaluator and the same TP72 binary and sidecar identified in GWJ-030.

**Closed. Both backends reproduced GWJ-030D.** Held-out field errors below use the same authenticated TwoPunctures field and historical 256 × 256 × 64 quadrature, with 925,440 points inside radius 15 and 4,194,304 over the full domain.

| Backend | Stage 1 inner | Stage 2 inner | Stage 3 inner | Stage 3 full |
|---|---:|---:|---:|---:|
| GWJ-030D Mac | 1.918041406e-3 | 5.443683771e-5 | 3.261865332e-6 | 8.230538048e-6 |
| MareNostrum H100 | 1.918041405e-3 | 5.443683762e-5 | 3.261865300e-6 | 8.230537929e-6 |
| MareNostrum CPU | 1.918041405e-3 | 5.443683762e-5 | 3.261865299e-6 | 8.230537937e-6 |

Across all three stages and seven regions, the largest fractional change in the TP error metric versus the Mac was below 1.47e-8. Direct volume-weighted relative differences between the actual final fields and the Mac field were 4.36e-13 (GPU) and 4.37e-13 (CPU) inside radius 15, and 3.55e-13 and 3.33e-13 on the full domain. GPU and cluster CPU fields differed by 4.41e-14 in inner relative L2. Both recovered 99.9964% of the integrated source in the outer flux. The 208-point public reloads agreed with an independent NumPy forward pass within 4.40e-14 absolute. Independent verification checked every parent hash, frozen prefix and float64 leaf. The complete region-by-stage tables, direct comparisons and commands are under `job-49975091/audit/` in the run directory. The local historical scores including flux took 16.86 s (GPU weights) and 16.46 s (CPU weights).

The cold trainer time gap from Mac to H100 was 28.35 s. The cluster CPU baseline already accounted for 21.34 s of that difference; choosing the H100 backend on the same node added 7.01 s. The first two stages took 8.14 s longer in total with GPU acceleration than on the cluster CPU, while the largest stage was 0.54 s faster. The Mac NumPy build uses Apple Accelerate and the cluster NumPy build uses scipy-openblas 0.3.34.106.0. The trainer copies the JAX-generated basis into NumPy tiles, computes the blocked QR and reduced SVD on the host, and reads candidate norms into Python during the guarded updates. These stage-level measurements include JIT compilation. Individual contributions from transfers, compilation and linear algebra would require a profile. A future GPU port can use the field agreement above to verify device-resident float64 sweeps and separately time cold and warm execution.

## GWJ-032 — JAX-resident GW150914 training on the Mac and H100

Opened 2026-12-10 at 19:58 UTC. Port the schema-4 global DeepONet fit to device-resident float64 linear algebra and guarded updates. Compare the same three-stage G08 solve from zero at seed 503 to GWJ-031 (control source `95b30fda22dd0b013254cb60e385833b490b0998`). Preserve all physical inputs, grids, stage scales, seeded features, Fourier mode ordering, ridge candidates, amplitude limits, guard rules and checkpoint format. The two-sphere-plus-exterior sampling grid and seeded random features can be prepared on the host. The independent native off-grid audit and file writes occur at stage boundaries. Train against the equation and Robin boundary only.

Benchmark separate fresh processes for each implementation. Each process trains twice from zero to distinct destinations with the same config and seed. The first measurement includes interpreter launch, imports, JIT compilation, all stage fits, audits and checkpoint writes. The second reuses compiled kernels in the same process. Score the saved networks separately on the historical TP72 grid (inner r < 15 and full domain). Check each stage and all regions, final source versus flux, forward-only inference, and direct differences from GWJ-030D. Investigate any relative shift above 5% in a field-error metric or failure to reach 1e-5 inside r < 15. Use one H100 in the debug queue. All generated artifacts are under `runs/gwj/GWJ-032/`.

The numerical revision is `c887711a360e756d3d6b1b7e897e900482f08c69`. The public `punctures_3d.train` entry point now dispatches global-operator schema-4 fits to JAX with the existing G08 TOML. Basis and equation arrays, frozen-prefix fields, spectrum-grid stage scaling, autodifferentiated branch prefit, blocked Householder QR, reduced SVD and nonlinear step selection use device arrays. The readout sweeps retain the sequential mode order and test the original ridge ladder and step fractions with the shifted-grid guard. The branch prefit orthogonally compresses its tall Jacobian and right-hand side before solving the small least-squares problem. Reference NumPy calculations still serve independent audits and numerical regression tests. Stage-end scalar diagnostics and NPZ data pass through explicit host transfers.

The test suite for this change compares tall, underdetermined and rank-deficient least squares, mode acceptance and rejection, physical fields and merits of two three-patch stages, and the exact zero correction when no improvement is possible. The readout test also runs with JAX transfers disallowed. Twenty focused tests, including the native float64 Adam-to-SSBroyden smoke, passed in 22.42 s. Changed Python files compiled and passed whitespace checks. The Mac and Slurm job `49975549` on `acc_debug` use the original `G08_deeponet_hidden.toml` and its SHA-256 `43bcf316d8136b96aabf8150f33c1ee308494a2d37f4d4623411ba41a850ae41`. The new implementation's full timed runs enable `jax_transfer_guard_device_to_host="disallow"` to catch implicit GPU reads. Control and JAX archive SHA-256 values are `dfeefcbfb891f0317eb6ba7f9a5f4234ef2dde1113e7122ff3a0fe3b95e24785` and `2d6460961d576f6ee23343d59b44fbfd060c39644e965c030050013197884e9b`.

For a cold run from the repository root, select the CPU or CUDA JAX backend and use the repository environment:

```bash
export PYTHONPATH=src JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1
python -m pinndorama.solvers.punctures_3d.train \
  --config configs/punctures_3d/G08_deeponet_hidden.toml --seed 503 \
  --output-dir runs/gwj/GWJ-032/reproduction
```

For the matched benchmark, the archived `runs/gwj/GWJ-032/bundle/benchmark.py` takes two arguments, the config path and a fresh output directory. It calls `train.main(["--config", cfg, "--output-dir", out, "--seed", "503"])` twice in the same interpreter. Cold timing begins just before launching the fresh interpreter, warm timing begins immediately before the second three-stage fit, and both end after the final checkpoint is written. Timer, wrapper and source checksums for the cluster are in `bundle/SHA256SUMS`. Both GPU arms have the same environment and hardware allocation. Neither timing includes TP scoring.

The Mac control took 40.36 s cold and 32.87 s warm. The JAX trainer took 38.86 s cold and 28.34 s warm. The seed-503 history retained 4 / 2 / 2 accepted readout sweeps and one accepted branch update in each stage. Independent local comparison with the original saved Mac field gave final relative L2 differences of 1.57e-12 inside radius 15 and 3.22e-12 on the full grid. All cold/warm parameter arrays in the four checkpoint files matched exactly. Across the 21 stage/region TP errors the largest fractional shift was 2.02e-7. Public forward inference agreed with independent NumPy contraction to 4.41e-14 absolute. The cold final file SHA-256 is `bc928226bab3bf9005969a791359bdfb5b8e18724371eeeb9f246877773b7000`.

A separate public trainer run resumed directly from `runs/gwj/GWJ-030D/checkpoint_stage_02.npz`. It retained all 14 prior parameter arrays and both history entries byte-for-byte, linked the original parent hash and completed stage three. Its values on the common 208 probe points differed from the JAX from-zero run by at most 1.86e-13 absolute.

The first H100 job (`49975549`) completed the hybrid control in 74.03 s cold and 37.61 s warm. Its JAX run stopped during grid preparation before stage one. The device-to-host guard caught the legacy source builder converting 4,832 background-field values to NumPy. That builder also copied the five azimuthal samples of the Bowen–York source to the host. The Mac CPU run could not expose this transfer. The retry keeps the guard active, computes the source harmonics on the selected training device, and uses an explicit host boundary for the independent NumPy audit.

The corrected training revision is `e9123bf1d8f1089ad9236749ab4ca3fc768fc196`, source archive SHA-256 `1e026f80752094fe8303de1bf7db61e94319301be98f3e2f442fdb94f0e1c825`. Geometry coefficients, the five-angle source projection, and source reconstruction run in JAX for both three-patch grids and the native spectrum grid used to scale each correction. Chart nodes, constant weights and seeded features are constructed on the host. The independent off-grid audit still evaluates the stored network at each stage boundary. The original checkpoint format and entry point apply. Job `49975674` runs JAX first and the archived hybrid control second on the same H100. The retry manifest is `runs/gwj/GWJ-032/retry/SHA256SUMS`.

The corrected Mac benchmark took 42.70 s cold and 30.38 s warm. Its stage-one, -two and -three inner TP72 errors were 1.918041406e-3, 5.443683791e-5 and 3.261865446e-6, respectively. The final full-domain error was 8.230539708e-6. The final field differed from the original GWJ-030D Mac field by 1.58e-12 inside radius 15 and 3.22e-12 over the full grid. All cold/warm network parameters matched byte-for-byte. The cold final file SHA-256 is `0bde6e858750307f81fb3f4543e0cee4b2c5162a8a5247887528b4ef09c08229`. The stage and region tables, flux integrals, reload checks and direct field differences are in `runs/gwj/GWJ-032/mac-jax-v2/audit/`.

**Closed. The H100 completed a full warm three-stage fit from zero in 5.82 s.** Slurm job `49975674` exited successfully in 3 min 36 s. Both implementations used one NVIDIA H100 (65,247 MiB reported) and 20 requested CPU cores. Both JAX installations were 0.6.2 with float64 enabled. Each table entry is one observation. Trainer time includes grid construction, audits and checkpoint writes. Fresh-process time includes backend startup and JIT compilation. Warm time reuses the compiled kernels in the same process. Both runs initialize the network from the same seed without loading any trained weights.

| Machine | Trainer | Cold (s) | Warm (s) |
|---|---|---:|---:|
| Mac CPU | Hybrid JAX + host NumPy | 40.36 | 32.87 |
| Mac CPU | JAX | 42.70 | 30.38 |
| H100 | Hybrid JAX + host NumPy | 68.57 | 37.50 |
| H100 | JAX | 79.60 | 5.82 |

The warm H100 JAX run was 6.44× faster than the same-node hybrid run and 5.22× faster than Mac JAX. Its warm stage times were 1.08, 1.51 and 3.06 s. The first H100 JAX solve took 11.02 s longer than the same-node hybrid control. Fresh-process and warm timings measure the combined startup and kernel-reuse effect. They do not isolate the compiler's contribution. A follow-up timing experiment could measure cross-process JAX compilation-cache reuse on jobs of the same shape.

| Stage | Mac JAX, r < 15 | H100 JAX, r < 15 | Mac JAX, full | H100 JAX, full |
|---:|---:|---:|---:|---:|
| 1 | 1.918041406e-3 | 1.918041406e-3 | 2.008687629e-3 | 2.008687629e-3 |
| 2 | 5.443683791e-5 | 5.443683767e-5 | 5.709750596e-5 | 5.709750554e-5 |
| 3 | 3.261865446e-6 | 3.261865475e-6 | 8.230539708e-6 | 8.230539434e-6 |

Scoring used the reserved TP72 field on the historical 256 × 256 × 64 native grid. The final Mac and H100 fields differed by 1.60e-12 in volume-weighted relative L2 inside radius 15 and 4.15e-13 over the full domain. All 21 H100 stage/region scores agreed with the original GWJ-030D Mac control to within 1.69e-7 fractionally. Both devices retained one branch update per stage, accepted 4 / 2 / 2 readout sweeps, and recovered 99.9964% of the integrated source in the outer flux. The saved H100 field agreed with an independent NumPy forward pass to 4.40e-14 absolute on 208 probes. The cold and warm GPU networks had identical parameter arrays at every stage. Independent checks verified float64, provenance and frozen prefixes. These scores apply to GW150914 at seed 503, using an initial learned field and two learned corrections in a single forward evaluation.

The GPU final file is `runs/gwj/GWJ-032/job-49975674/jax/cold/checkpoint_final.npz`, SHA-256 `f1b8b7d8dca36eb9fee0dce87e29c574aa49f8939bb26e2f0662db959bc57a37`. The corresponding warm final SHA-256 is `8e7134614b4cf29d42ace97f05926e91b4b68e750a4340f7173461c7bb67dd8e`. Checkpoint metadata includes elapsed time. The adjacent `jax/audit/` directory contains the field and flux by stage, direct field comparison, reload checks and exact scoring commands.

All 16 transferred NPZ files passed the compute-node checksums. Both hybrid control runs reproduced every stored parameter of the previously verified GWJ-031 H100 model. In the grid regression, far-shell cancellation between the opposing puncture momenta produced a maximum CPU backend difference in the source harmonics of 2.09e-11 of the local monopole. The regression allows 5e-11 absolute in these normalized harmonics. Direct source, coordinate, weight and field checks retain their separate tolerances. This test-only adjustment followed the timed runs. All 21 focused operator tests passed. Across the 299-test suite and targeted reruns, 297 passed. Two pre-existing NRPy build tests reference retired source paths and failed identically at the control revision. An independent reviewer built both reference applications in their actual directories and verified their help interfaces.

## GWJ-033 — shared mass-ratio operator on MareNostrum

Opened 2026-12-10 at 20:40 UTC. Baseline source `b486c45f051f1d4d88f47d21ac76736b20064190`. The fixed-case GWJ-032 network reached 3.26e-6 inside radius 15. This campaign varies the bare mass ratio q = m0/m1 from 1 to 2, keeping the GW150914 total bare mass, separation, both momenta and both spin vectors fixed. Puncture 0 remains on the positive z axis. The range and test points are pilot choices. The reference solver is evaluation-only.

Fit shared stage heads over all training binaries from the nonlinear Hamiltonian and outer Robin residuals. Use the global Fourier–tanh trunk, three-patch quadrature, JAX float64 and a smooth branch in mass asymmetry. Frozen hidden features and a joint physics fit provide the first operator baseline. Each stage uses fixed-dimensional JAX inputs and coherent all-case sweeps. Save the shared readout and completed sweep after every update to allow continuation within a stage. The fixed grid and Bowen–York contraction are common across this family. Only the singular background depends on the masses.

G10 starts with nine equally spaced training mass ratios including the endpoints. Development ratios are 1.03, 1.37 and 1.94, with the original GW150914 ratio as an additional control. Keep 1.16 and 1.79 sealed through development. Evaluate relative volume-weighted field error per stage over the historical C06 grid inside radius 15 and over the full domain, and check both cores, both overlaps, near exterior and the integrated source versus outer flux. The pilot target is worst inner error ≤1e-5 across development and final checks with a single forward checkpoint. Compare against the error from always returning the GW field. Check stage progress, checkpoint reload at unseen q, and restart at a sweep boundary. Run a second cold fit to confirm the selected configuration. Continue from the best verified trial if a measured change is warranted. After three successive changes fail to improve the limiting metric beyond observed variation, obtain independent review and test the most informative remaining diagnostic. Use one H100 per `acc_debug` allocation for up to two hours. Extend resources only on an observed accuracy-versus-time trend.

**G10 launched.** Training revision `4efe24a`, source archive SHA-256 `0de44c0a4aa5cbe4c553c34bb179ccb44c9c4d07d9c71ceb35bbd6ab700a6337`. Slurm job `49976611` uses one H100 with 20 CPU cores and a two-hour limit. From the repo root, run `PYTHONPATH=src JAX_ENABLE_X64=true python -m pinndorama.solvers.punctures_3d.train --config configs/punctures_3d/G10_mass_ratio.toml --output-dir OUTPUT`. The launcher also requires the CUDA backend and disallows implicit device-to-host reads. Inputs and checksums are archived in `runs/gwj/GWJ-033/launch/`. An exact resume uses the same invocation with `--resume-checkpoint OUTPUT/checkpoint_stage_01_sweep_001.npz` and a fresh output directory.

The six branch directions are a constant and shifted tanh hidden units on normalized mass asymmetry, expressed in a conditioned basis. Each frozen spatial trunk uses a single trained branch-by-spatial readout matrix. Each mode solves a shared least-squares approximation using the case-mean Hamiltonian derivative and projected multi-case right-hand sides. The guard evaluates the full nonlinear residual and Robin condition of every case. The new stage scale uses the training-batch RMS of the weighted interior residual norms on the current three-patch grid. The local analytic shared-head test recovered known coefficients with maximum absolute error below 1e-13. A two-sweep restart from the first sweep reproduced the uninterrupted parameters exactly. The runtime background matched the pinned source at new mass ratios. Eighteen focused tests including the existing fixed-case regressions passed.

**G10 completed in 84.93 s cold.** Slurm job `49976611` exited 0 after 98 s. All 12 NPZ files verified after transfer. The final SHA-256 is `859a82a678de7e60cd89ed3f1a570020da7c4a3a748ae082512f96260c456bf6`, in `runs/gwj/GWJ-033/job-49976611/output/`. Each stage reduced primary and guard physics norms at each training ratio. The warm modal sweep times were 0.25–0.26, 0.73 and 1.58 s at stages 1–3. At GW150914 the held-out TP72 inner errors were 2.705e-3, 1.0779e-4 and 6.3115e-6, with final full-domain error 1.3730e-5. An independent reviewer verified every frozen prefix, the hash chain, and NumPy forward agreement within 1.00e-12 absolute. The remaining development TP references were still being generated when the next experiment was selected.

**G11 branch refinement.** The G10 stage-three shifted-grid residual norm ranges from 3.56e-4 at q=1 to 5.99e-3 at q=2. On training-only interleaved midpoints, projecting the initial weighted Hamiltonian source onto the G10 branch yielded a worst relative mismatch of 2.16e-3. A 10-direction branch at 13 Lobatto training ratios in normalized mass asymmetry reduced this source discrepancy to 3.96e-7. This is a representation diagnostic, not a solution-field error. G11 keeps the spatial dictionaries, seed, physics, joint fit, quadrature and sweep budget fixed. It changes branch rank from 6 to 10, slope from 0.5 to 0.25, and placement/count of training ratios. A rational cardinal evaluation of the same constant-plus-shifted-tanh span avoids inversion of nearly dependent raw tanh columns. Select using the held-out field errors and record the actual cost. The final two ratios remain sealed during selection.

At q=1.03 G10's independent TP72 inner errors were 1.2896e-3, 1.6518e-4 and 1.2286e-4. The third stage missed the 1e-5 gate. A q-blind forward return of the frozen GWJ-032 field gave 1.1427e-1. G11's pinned revision is `be4e6e8`. Job `49976983` trains once at the prescribed ratios and repeats from zero in the same process with the eleven interior ratios shifted one eighth of the way toward their right neighbors. This second fit measures kernel reuse at new physical inputs and is excluded from model selection. The launcher records synchronized end-to-end times and cache entry counts for the modal solve, full residual and background calculation. The cold reproducibility run on the selected configuration will use independent seed 507 and the original training ratios. All reference fields stay outside the Slurm training inputs.

**G11 training and compile reuse.** The first three-stage fit across 13 binaries took 72.70 s, followed by 7.19 s to train fresh weights on 13 ratios with new interior values in the same Python process on the same H100. The three monitored JIT cache counts stayed at 14 (modal updates), 6 (residual) and 6 (mass background). Job `49976983` completed in 89 s. Its primary checkpoint SHA-256 is `58f0c8b8f62e3647664ac844679602fa11ed1685503ed1ce0f65db1b53588e8a` and all 12 transferred weight files matched their compute-node checksums. Cold timing starts before the JAX import and both trainer clocks stop after the final checkpoint. An independent 70-decimal-digit reference for the shifted tanh branch agreed with the rational form to 3.50e-15. Independent NumPy expansion of all spatial prefixes agreed with the public field to 1.00e-12 absolute. Job `49977286` starts G11 again in a fresh process at seed 507, followed by forward-only timing of the saved network. The timing comparison excludes the independent TP scoring and job queue wait.

**G11 development decision.** At q=1.03 the broader branch reduced final inner error from 1.22865e-4 to 2.79232e-6. At q=1.37 the error fell from 3.15832e-5 to 4.21469e-6. At q=1.94 the three G11 stages reached 5.97846e-3, 2.14107e-4 and 1.21832e-5. The smaller-mass core was the worst region at 2.06e-5. The rank-6 model had reached 5.03752e-5 there inside radius 15. Retain the wider branch and test a fourth spatial correction, since the 17.6-fold stage-three gain at q=1.94 suggests more useful spatial resolution. Independent seed 507 for G11 completed cold in 85.98 s. With its three-stage checkpoint, the H100 evaluated 4,194,304 native points at new mass ratios in 22.60–26.09 ms warm, using 1,024 meridians per tile with inputs and outputs on device. The first such evaluation took 1.80 s.

**G12 spatial refinement.** Keep all 13 mass ratios, branch rank, physical inputs, objective, and first three stage configurations. Add the fourth C06 stage, which concentrates more radial tanh features near the cores and increases polar bandwidth. Sample each ball on 73 × 77 meridians and the exterior on 198 × 116, with 48 shared azimuths. Continue seed 503 from the G11 final SHA-256 and fit seed 507 from zero in a separate process as a cold replication. Compare the parent and correction in both cores, both overlaps, near exterior, the historical inner and full-domain grid, and the flux. Reserve the same two final ratios until after model selection.

G12 trainer/config revision `d9ece22559d63ebf70bce917db6ca1f932e183cd`, source archive SHA-256 `2a542dce65ab41b6b60d58e9947604d6e6d0ea549185558caf69961e03144870`. Job `49977418` verified the G11 parent on the cluster. The fourth-stage continuation took 44.68 s in a fresh process, including restart, JAX startup and file writes. Its final file SHA-256 is `1394e550ff2ac347af834cc1c47b9c6aec42f05bcfcd1348e80f014f458fbdd3`. A shell decomposition of the prior q=1.94 field error found 83.1% of the squared inner error in the half-space of the lighter puncture and 55.0% more than 4 from both punctures. The correction uses the full spatial operator and reference fields remain reserved for evaluation.

The independent from-zero G12 seed-507 process completed all four stages in 101.99 s. Both processes in job `49977418` exited 0 after 2 min 43 s total. SHA-256 of the second final checkpoint is `8a4ce7d24d7feeffeb072f94f89442dc1a2cdd81f96a2ee9e765333afc4fa9ae`. Its first three stages reproduced the independent G11 seed-507 parameter arrays exactly. At q=1.94 the seed-503 correction decreased the inner error from 1.21832e-5 to 8.52246e-6 while the full error changed from 1.47463e-5 to 1.52437e-5. The independent seed reached 6.60e-6 inner. Using 60 × 60 × 28 and 72 × 72 × 32 TwoPunctures references for this same binary gave relative differences of 3.63e-10 inside radius 15 and 1.99e-10 full-domain.

An independent reviewer swept 33 equally spaced q values on a separate 59 × 47 × 37 native grid with offset azimuths. Using the upstream NRPy background and independent NumPy operator, stage four lowered the combined equation and Robin merit at every sampled q to at most 45.1% of the stage-three merit. The minimum total conformal factor was 1.00000049. Independent forward checks and stored lineage are under `runs/gwj/GWJ-033/review/`.

**Frozen for final evaluation, 21:05 UTC.** Both G12 checkpoints passed all four development/GW checks. Worst inner error was 8.52246e-6 (seed 503) and 6.60040e-6 (seed 507), both at q=1.94. Worst full error was 1.80399e-5 and 3.39902e-5 respectively. Select the prespecified primary seed 503 for delivery and retain 507 as the replication. Freeze both four-stage files at the hashes above and release the two sealed mass ratios for one final evaluation. Neither sealed reference field has been consulted when selecting this architecture or checkpoint.

**Final result.** Each four-stage checkpoint reached the 1e-5 inner target at all six untrained ratios. Commit `9062c8e` records the model selection before scoring the two sealed cases. The field errors below use the physical-volume-weighted relative L2 norm against TwoPunctures on the historical C06 grid. Its 256 × 256 × 64 cell centers give 4,194,304 full-domain points out to a radius of 1e6 and 925,440 points inside radius 15.

| Bare mass ratio | Use | Inner, seed 503 | Full, seed 503 | Inner, seed 507 | Full, seed 507 |
|---|---|---:|---:|---:|---:|
| 1.03 | Development | 2.47975e-6 | 1.66823e-5 | 1.95890e-6 | 1.38728e-5 |
| 1.16 | Sealed | 2.66603e-6 | 1.71912e-5 | 2.16056e-6 | 1.48508e-5 |
| 1.3227168687 | GW150914 control | 3.28072e-6 | 1.79255e-5 | 2.72844e-6 | 1.87144e-5 |
| 1.37 | Development | 3.51935e-6 | 1.80399e-5 | 2.93489e-6 | 2.00833e-5 |
| 1.79 | Sealed | 6.72150e-6 | 1.56116e-5 | 5.39211e-6 | 3.14338e-5 |
| 1.94 | Development | 8.52246e-6 | 1.52437e-5 | 6.60040e-6 | 3.39902e-5 |

| Additive stage | Worst inner, seed 503 | Worst full, seed 503 | Worst inner, seed 507 | Worst full, seed 507 |
|---:|---:|---:|---:|---:|
| 1 | 5.97846e-3 | 6.42148e-3 | 5.98579e-3 | 6.43671e-3 |
| 2 | 2.14107e-4 | 2.12330e-4 | 2.12567e-4 | 2.15353e-4 |
| 3 | 1.21832e-5 | 1.62147e-5 | 1.00160e-5 | 3.38776e-5 |
| 4 | 8.52246e-6 | 1.80399e-5 | 6.60040e-6 | 3.39902e-5 |

The fourth stage lowered the worst inner error for both seeds. The worst full-domain error rose for both. Across the six ratios and two seeds, the outer flux recovered 99.99546% to 99.99653% of the integrated source. That level of flux agreement still allows a measurable full-domain field error. At q=1.94, returning a fixed GW field gave 0.231 inner relative error. The learned branch reduced this to 8.52e-6 in the delivered model.

The H100 evaluated the saved primary model at all 4,194,304 native coordinates in 2.585 s on first call and 25.65–28.59 ms on warm calls as q changed. Timings include synchronization with inputs and outputs on the device. They exclude file I/O and host transfers. All four stage contributions are evaluated directly. The cold four-stage training measurement is 101.99 s. The separate three-stage G11 experiment measured 72.70 s cold and 7.19 s for a new parameter batch of the same shape from zero within the same Python process.

Reproduce training and regional scoring with the [schema-5 commands](solvers/punctures_3d.md#parametric-mass-ratio-operator-schema-5). The delivered checkpoint is `runs/gwj/GWJ-033/job-49977418/primary/output/checkpoint_final.npz`. Its sibling `confirmation/output/checkpoint_final.npz` holds seed 507. The two exact hashes are recorded with the training results above. The reference manifest at `runs/gwj/GWJ-033/reference/manifest.json` (SHA-256 `6bb20f6d86f28b4e1555fff3e586d18310196bd706b69d485b0b1ccca2716f4a`) records the authenticated binaries, configuration files, sidecars and generation commands. The combined `runs/gwj/GWJ-033/operator_field_errors.tsv` contains 588 stage-by-region measurements across G10–G12. The G12 release audit is `runs/gwj/GWJ-033/job-49977418/release_audit.json` (SHA-256 `454cea2024300757f7b926f783b2d198069983bec4c024a17f0d481b3759fec4`). Review verified every G12 stage and region, the hashes, disjoint mass ratios and sample counts. The public evaluator also reloaded the primary file and evaluated 208 native points at q=1.6. Validation passed 304 tests outside the two previously recorded NRPy build tests whose fixtures refer to retired paths.

Close GWJ-033 at the one-parameter pilot target. These six field comparisons measure interpolation along bare mass ratio at fixed total bare mass, separation, spin vectors and momenta. C06's 7.55e-7 inner error remains the fixed-GW150914 accuracy benchmark. A follow-on campaign can vary raw Bowen–York spin `S0_y` independently of q, reserve joint mass-and-spin cases before fitting, and track the full-domain field error alongside the inner target.

## GWJ-034 — exploring an independent spin input

Start from GWJ-033 revision `793a994243b29a8c125d6d498911d4768f9743de` and its frozen seed-503 checkpoint. Explore the rectangle of bare mass ratios from 1 to 2 and raw `S0_y` within 0.08 of its GW150914 value, 0.09509112426035504. Retain the original total bare mass, geometry, momenta, and other spin components. Check how much the field changes if G12 receives the right q but has no spin input. Use independent TwoPunctures solutions for this diagnostic at q=1.03 and 1.94 and at both spin endpoints. Keep those cases out of future blind validation. Use the pinned Hamiltonian source separately to test how a joint branch could represent mass–spin interactions and whether a case-dependent source can reuse the same three-patch geometry. This is a design study preceding joint field training.

**Source and branch checks.** Write the normalized spin displacement as $t=(S_{0y}-S_{0y}^{\rm GW})/0.08$. At fixed separation the Bowen–York tensor is affine in $t$, so its contraction is a quadratic. Five real azimuthal coefficients for each of three spin coefficients suffice for the source numerator on each meridian. Direct evaluation at three mass ratios, five off-node spin values and 154,624 offset-azimuth points gave a maximum relative L2 discrepancy of 3.35e-15 in the weighted initial source. The largest relative discrepancy on an individual azimuthal ring was 2.46e-11 at large radius. On the two stage-four grids these coefficients together take 7.78 MiB. In a separate check, the frozen G12 Hamiltonian-plus-Robin norm divided by the zero-field norm at the GW mass ratio was 0.000673 at the original spin, 0.350 at the lower endpoint and 0.491 at the upper endpoint.

For a branch comparison, project the $u=0$ weighted Hamiltonian source onto each candidate branch using the 13 G12 ratios and five spin Lobatto nodes. Probe all 48 combinations of adjacent mass and spin midpoints on the ordinary and shifted three-patch grids, each with 13,536 spatial samples. On the shifted grid the worst per-case relative L2 errors were 1.418 for a spin-blind branch, 0.540 for an additive mass-plus-spin branch, 0.299 for mass features crossed with linear spin, and 5.35e-7 for mass features crossed with quadratic spin. Three spin nodes and the same quadratic branch also achieved 5.35e-7. Crossing the ten mass features with five shifted-tanh spin features at slope 0.0625 achieved 5.60e-7. All these numbers describe the equation at zero field.

**Independent field check.** Generate TwoPunctures solutions at the four explored corners using both 32 × 32 × 16 and 40 × 40 × 20 spectral coefficients and Newton tolerance 2e-11. Compare the frozen G12 field at the correct mass ratio to each field on 96 × 96 × 32 cell centers with physical volume weights. This exploratory grid contains 64,512 points inside radius 15 and 294,912 overall. The relative inner change of reference with resolution was at most 6.42e-6.

| Bare mass ratio | Raw spin offset | G12 inner field error | G12 full-domain field error |
|---:|---:|---:|---:|
| 1.03 | −0.08 | 0.608 | 0.572 |
| 1.03 | +0.08 | 0.424 | 0.397 |
| 1.94 | −0.08 | 0.170 | 0.167 |
| 1.94 | +0.08 | 0.249 | 0.232 |

The change in the spin response between the two mass ratios, $\Delta_q\Delta_t u$, is 78.3% of the high-q spin response in the inner norm. Every field additive in $q$ and $t$ has zero mixed difference. By the triangle inequality, its worst relative error on the four corners is at least $\|\Delta_q\Delta_t u\|/\sum_{\rm corners}\|u\|$. An independent 64 × 64 × 16 evaluation gave 9.37% inner and 8.78% full with this bound. It changed by less than 2.1e-8 in absolute terms between TP32 and TP40 on that grid.

Local scripts and raw outputs are under `runs/gwj/GWJ-034/`. The source reconstruction uses `exploration/spin_source.py`, the frozen residual check `exploration/spin_blind.py`, and the branch comparison `branch_probe/probe.py`. For the independent field comparison run the following from the repository root with the project environment active. The script generates both reference resolutions, authenticates each binary against the physical inputs, and writes all per-case errors to `field_control/summary.json`.

```bash
export PYTHONPATH=src JAX_ENABLE_X64=true
python runs/gwj/GWJ-034/field_control/diagnose.py \
  --output-dir runs/gwj/GWJ-034/field_control \
  --tp-solver runs/gwj/GWJ-033/reference/build/tp_solver \
  --config configs/punctures_3d/G12_mass_ratio.toml \
  --reference-config configs/punctures_3d/C06_multistage_3d.toml \
  --checkpoint runs/gwj/GWJ-033/job-49977418/primary/output/checkpoint_final.npz
```

## GWJ-035 — reconstructing the GW150914 momenta with NRPyPN

Local comparison with NRPyPN `b65359b` and the [C06 binary inputs](../configs/punctures_3d/C06_multistage_3d.toml). The authenticated TP72 reference `runs/gwj/references/mp01_72x72x32.bin` has SHA-256 `62e2f391126c81b759d0b4a65df48d0137f18f800abe69113836a1b1a4ff3060`. Its individual puncture ADM masses are 0.4461538461499086 and 0.5538461538467656. Their sum defines the PN mass unit. The full separation is twice `zPunc`. The PN orbital-frame axes correspond to the directions (−z, −x, +y) in the solver frame, with the lighter hole as PN object 1. Dividing each signed raw spin by its object's squared ADM mass yields longitudinal spins −0.46 and +0.31. The [pinned GW150914ET entry](../vendor/nrpy/nrpy/infrastructures/BHaH/general_relativity/TwoPunctures/bbh_parfile_library.py) independently gives the nominal values $q=36/29$ and $D/M=10$.

| Momentum in units of the summed individual masses | C06 | NRPyPN from TP72 inputs | Relative difference from C06 |
|---|---:|---:|---:|
| Tangential | 0.0953015229701 | 0.0953259307525 | +0.02561% |
| Inward radial | 0.000845415265174 | 0.000993936679206 | +17.56787% |

Reproduce to the displayed relative precision from an NRPyPN environment with `python -m nrpypn.quasicirc 1.2413793103448276 10 0 0 -0.46 0 0 0.31`. This uses the nominal inputs. Both choices agree to within 4e-13 in either predicted momentum. The current PN prescription reproduces the direction of each momentum component and gives a larger inward component. Retain the historical C06 tuple as a distinct control when constructing a family using NRPyPN. This test compares input momenta only.

## GWJ-036 — quasi-circular target-mass operator and independent TwoPunctures comparison

Start at Pinndorama `6ddd578` and NRPyPN `b65359b06c09a0843cfff3ca1738b12dd8ca206f`. G13 conditions on the heavy-to-light *target* puncture ADM mass ratio, full separation in units of the sum of those masses, and both dimensionless spin vectors in the NRPyPN orbital frame. Choose a first training box around the GW150914 target tuple with half widths (0.025, 0.10, 0.01, 0.01, 0.015, 0.01, 0.01, 0.015) in that order. The box limits the first accuracy claim. Fix the sum of individual target masses to one. Use NRPyPN to prepare signed orbital momenta without reference fields or bare masses.

Fit four additive C06 Fourier–tanh stages with JAX float64 and three-patch sampling. All 45 parameter nodes share each spatial trunk. The cardinal parameter branch includes one-dimensional curvature and all pair interactions. Compute both bare masses algebraically from the two values of the predicted physical regular field at the foci and use them in the Hamiltonian residual. Require positive masses, reduction of independent equation residuals and direct inference of both masses and field from a reloaded checkpoint before implementing the TwoPunctures comparison.

Compare the central PN binary and a development binary (1.253, 9.95, 0.003, −0.004, −0.453, 0.004, 0.002, 0.303). Reserve (1.226, 10.063, −0.006, 0.005, −0.469, 0.003, −0.006, 0.318) for final scoring after freezing the model. Evaluate reference field and individual bare masses separately. Seek relative errors of 1e-5 in each bare mass and in physical-volume-weighted field L2 inside radius 15, and report full-domain and regional errors independently. Use independent target-ADM TwoPunctures solves for the same float64 momenta and spins. Historical C06 momenta differ for the central binary. Record reference and neural timings separately.

**Operator verification and production launch.** At `4584796`, a reduced single-stage end-to-end run fitted all 45 nodes and exported a checkpoint through the public trainer. The 45 binaries comprise the center, both single-coordinate displacements on each of eight axes, and one positive mixed displacement for each of 28 distinct axis pairs. The case table SHA-256 is `e65893c0b78c5649b39753ddfe26de1532d1bf69499ce6d71e6af789bebfd21a`. The separate three-case table reproduces the upstream NRPyPN public momenta exactly. A fresh process evaluated the first unseen tuple, giving masses 0.5213074268 and 0.3922020157 and an ADM identity discrepancy of 1.1e-16. On the offset spatial grid the combined weighted residual was 0.24203 versus 0.41946 at zero field. This small network verifies the interface and coupling only. Its 0.577 relative residual is poor convergence.

MareNostrum job `49979538` trains all four stages at the G13 configuration on one H100. Launch archive SHA-256 `d0119b2f50ff79feeef5896aa030241f8693590d27ef83855b194966867190a8`; scripts and the exact environment are under `runs/gwj/GWJ-036/launch/`. Compare all production prefixes against zero on the same independent offset 83 × 73 × 43 native grid with an independent Cartesian Bowen–York source and NumPy trunk evaluation. At the PN center and unseen development binary, the first production stage's residual norms were 0.067232 and 0.064412, 15.60% and 15.45% of their zero-field levels. This agrees in absolute size with historical G12 stage one at its own GW orbit on this grid (0.067238); its historical stage-four norm was 0.00039907. Field error and independent bare-mass error decide acceptance.

**Frozen model, 22:09 UTC.** Job 49979538 completed with exit code zero. Training at `45847969431aefb4e964a15b74e962ace251ab38` took 655.36 s including initialization and JAX compilation. Stages took 67.98, 98.44, 176.77 and 291.39 s and all 45 binaries accepted an update at every stage. The final checkpoint SHA-256 is `8c78dc05bb3015e0929ee76d6bc9595b928e27254891a7890013af3b15579748`. All five checksums verified after transfer to `runs/gwj/GWJ-036/h100/output/`. The first 4,194,304-point field and two-mass evaluation took 4.828 s. Subsequent unseen queries took 0.0370, 0.0333 and 0.0346 s on the H100, timed through device synchronization with resident inputs. These timings exclude field transfers to the host and file I/O. The public pointwise evaluator also passed a separate 180-point, fresh-process CPU test on the development binary. It agreed with the independent NumPy calculation to 1.16e-14 in the field, returned bare masses (0.5215856420450199, 0.3911134940494227), and satisfied the target identities to 1.12e-16. See `h100/timing.json` and `review/h100_final_check.json` under the run.

**Reference integrity.** A check at the foci caught a transposed argument order in the initial TwoPunctures spectral-coefficient export. Those files were rejected. After correcting the writer, an independent fixed-bare solve for the same generic-spin binary at 12 × 12 × 8 agreed to 1.26e-11 maximum absolute field difference and the serialized field reproduced its own mass header to roundoff. The corrected reference executable has SHA-256 `fa6ef7efdf2f459a9917c81473ed2cebf3c6a8dc4418bf5219744fedee7868b4`. Evaluation code is pinned at `f857e3266cc670de5902fe146712efeaa3e4b9c4`, with the independent equation diagnostic added at `628a1a765fbcc59eac59cf93d7748a5c9cec86a0`. The sealed target solve started at 22:10 UTC, after checkpoint verification. None of its data entered the model.

**Following campaign.** Restrict to spins parallel or antiparallel to the initial orbital angular momentum. With fixed total target mass, vary just four coordinates: mass ratio, separation and the two signed longitudinal spins. Keep the same intervals as G13 for the initial control. A 256-case Latin hypercube can give each coordinate 256 distinct values across the training binaries. This leaves most combinations unsampled, so score separate interior and edge binaries against TwoPunctures. G13 ties the number of training binaries to the number of cardinal coefficients. For the aligned campaign, compare a 15-term quadratic branch to the same branch fitted on an overdetermined joint design before increasing training counts or expanding the box. Separate the accuracy of the spatial solve at known parameters from the additional error on unseen binaries.

**First independent field results.** TP48 gives stage-four relative field L2 inside radius 15 of 2.82e-6 at the center and 4.12e-5 on the development binary. Both bare masses meet 1e-5 on both binaries. The final independent equation norms divided by their zero-field values were 8.60e-4 and 8.71e-4 respectively. Comparable residual ratios coexist with over a factor of ten in field error. The candidate remains frozen for TP60 and the reserved binary.

The frozen G13 weights already provide the 15-node aligned-spin control. In the current cardinal branch, setting the four transverse spin components to zero annihilates all 30 rows whose nodes have any transverse spin. On 256 four-dimensional Latin-hypercube queries (SciPy seed 150914), those coefficients were exactly zero, the 15 retained columns had numerical rank 15, and their row sums differed from unity by at most 1.12e-15. These were branch evaluations only. No 256-case training was performed. See `review/aligned_restriction.json`.

**GWJ-036 completed, 22:34 UTC.** The table reports the physical-volume-weighted field error inside radius 15 and across the full domain, in that order, on the historical 256 × 256 × 64 grid. Only the center is a training node. The reference solves took 741 s at the center (TP48), 1448 s on development (TP60), and 1410 s on the reserved binary (TP60), with concurrent local reference jobs. Reference fields, stagewise results for both cores, both annuli and the near exterior, both masses, flux integrals and hashes are under `runs/gwj/GWJ-036/references/` and `runs/gwj/GWJ-036/h100/scores/`. Reproduce with the G13 scoring command in the [solver guide](solvers/punctures_3d.md). The query table is `pn_eval.json`, with indices 0, 1 and 2.

| Frozen prefix | Center inner / full | Development inner / full | Reserved inner / full |
|---|---|---|---|
| 1 | 5.68e-3 / 6.14e-3 | 5.39e-3 / 5.82e-3 | 6.10e-3 / 6.60e-3 |
| 2 | 1.16e-3 / 1.14e-3 | 1.14e-3 / 1.11e-3 | 1.23e-3 / 1.20e-3 |
| 3 | 5.10e-5 / 4.62e-5 | 8.68e-5 / 8.24e-5 | 3.31e-5 / 2.30e-5 |
| 4 | 2.82e-6 / 6.40e-6 | 4.12e-5 / 3.93e-5 | 2.81e-5 / 3.04e-5 |

Stage-four heavy/light relative bare-mass errors were 9.84e-8 / 9.53e-7, 2.54e-6 / 6.47e-6, and 2.98e-6 / 3.07e-6 respectively. On development, refining the independent reference from TP48 to TP60 changed the reference field by 6.23e-8 inside radius 15 and 5.67e-8 over the full domain. The four-stage model passes the bare-mass threshold at all three points but misses the 1e-5 inner field threshold at both unseen binaries. Keep it as a frozen parent.

Independent review on development found a signed amplitude underestimate of 4.10e-5, accounting for 99.26% of the squared inner error on an independent grid. High-order Gauss quadrature measures the outer flux divided by the integrated source as 0.9999667723 for the operator and 0.9999999985 for TP48. A development-only, physics-derived scalar multiplying the field, with the bare masses recomputed, reduced the TP60 inner error from 4.12e-5 to 7.48e-6. At the center the same procedure raised the inner error from 2.82e-6 to 4.73e-6. These are separate per-binary corrections and were excluded from every official result above. The two Gauss grids and a reference-free check of the frozen operator are reproducible at `188881e`. Raw diagnostics are in `review/diagnostic_flux_scale*` and `review/gauss_flux.json`. The repository suite had 315 passes and two unrelated failures for absent legacy NRPyElliptic C source directories. All 16 focused PN tests passed after the aligned code was added.

## GWJ-037 — 256 joint aligned-spin training binaries with a frozen spatial parent

Start after GWJ-036 at tested revision `a727955bf86d2f665fd9b3e13885d822228f830c`. Keep its verified four-stage checkpoint with SHA-256 `8c78dc05bb3015e0929ee76d6bc9595b928e27254891a7890013af3b15579748`. Test whether an additional parameter branch can predict a global field-amplitude correction directly from four quasi-circular inputs. The intervals for mass ratio, separation, light signed spin and heavy signed spin remain the G13 aligned slice. The existing spatial layers stay frozen. Only the newly learned 35 coefficients see the 256 training binaries, each with a distinct value of each physical parameter. The model returns the corrected field and the two bare masses in a forward evaluation.

Train with no reference fields or masses using the integrated Hamiltonian equation on a 48 × 48 × 16 volume rule and its surface flux, accounting for the bare-mass dependence on the scaled field. Fit a degree-three Legendre expansion of the scalar correction on a 256-case Latin hypercube, PCG64 seed 150914. Evaluate scale prediction separately on 32 independent binaries, seed 150915, with an 89 × 89 × 31 rule. For field/mass acceptance use the historical grid and independent TP48 references at the GW center, development (1.253, 9.95, −0.453, 0.303) and a reserved point near the edge (1.219, 10.083, −0.473, 0.322). Neither off-center tuple enters training. Freeze the fit before observing the edge reference. Require relative inner field and both bare-mass errors ≤1e-5 for each of these binaries, and report full-domain errors separately. Keep all measurements should the restricted correction fail. No widening of the parameter box in this experiment. Reproduction commands are in the [solver guide](solvers/punctures_3d.md).

Job `49980835` on one H100 runs the pinned code above with an allocation limit of 30 minutes. Source archive SHA-256 `06467c49adadc4fc82a297d30f0ae248035e25f79052be83bd8101d2507c62b5`; training/validation PN table SHA-256 `7e69267e56f82aca29b2b87fc7c4c3e2407ee31520f2d737bcf00c1519553d24` / `0077c0e2c827a6810e7cf27c13ce3675e16a9b1078a64f7bca9ffc700515f95d`. Inputs and launch checksums are under `runs/gwj/GWJ-037/launch/`. Independent review verified zero parameter overlap among the training, validation and external field-test sets. Only the GW center appears among the older 45 parent nodes. The column rank of the parameter fit is 35 and the measured condition number is 7.62.

**Frozen head, 22:40 UTC.** Job 49980835 completed in 75 s with exit code zero. The 256-binary fit took 21.76 s and the 32-binary validation took 15.52 s inside the JAX process. The parent training, offline PN momentum preparation and independent TwoPunctures solves are additional costs. The aligned head SHA-256 is `0fa83ac53c6561dfeb0e62a7afdb0548244f98522bb8cd81a57f92626657360f`. The parent, head, fit evidence and validation hashes verified after transfer. On 32 independent binaries the scale RMS error relative to the finer-grid physics root fell from 1.96e-5 to 2.45e-7, with worst error 8.61e-7. Stage weights and the learned branch then evaluated 4,194,304 field points and both bare masses in 5.15 s on first use in a fresh H100 process and 0.0396, 0.0331 and 0.0346 s on three subsequent parameter queries, through device synchronization. The trained parameters are frozen for field verification.

**Field comparison and decision.** The following are forward-only errors against independently converged TwoPunctures. Every term in the learned scale depends only on the four inputs at inference. The model does not solve a scalar equation at query time. The development and edge references took 609.75 and 673.71 s locally from zero; the center reference is the exact matching GWJ-036 binary. The corrected code and frozen weights were identical for all three queries. All seven regional metrics after each spatial prefix and the learned correction are in `runs/gwj/GWJ-037/h100/scores/{center48,dev48,edge48}.{json,tsv}`. The physics-only validation uses another 32 binaries with no reference fields.

| Aligned orbit | Parent inner L2 | Corrected inner L2 | Corrected full-domain L2 | Heavy bare relative error | Light bare relative error |
|---|---:|---:|---:|---:|---:|
| GW center | 2.8184e-6 | 4.7467e-6 | 6.4365e-6 | 3.6209e-8 | 1.2531e-6 |
| Unseen interior | 4.2704e-5 | 7.7339e-6 | 8.2847e-6 | 8.1839e-7 | 3.3977e-6 |
| Reserved edge | 1.4891e-5 | 1.4321e-5 | 5.1745e-6 | 2.3571e-6 | 7.4660e-7 |

The 1e-5 joint field-and-mass criterion passed on two of the three binaries. All three passed for both bare masses and full-domain L2. At the reserved edge the relative errors were 3.46e-5 and 2.88e-5 in the heavy and light cores, 2.15e-5 and 2.03e-5 in their overlaps and 1.04e-5 in the near exterior. A post-freeze, evaluation-only best scalar on the same inner grid has an error floor of about 1.43e-5. The spatial form of the correction limits the edge result. Additional binaries fitted with a single uniform amplitude cannot remove this shape error. Retain the learned branch as an amplitude control. A subsequent experiment can allow the four physical parameters to adjust several independent spatial readouts and must reserve new field-test binaries.

Independent review reproduced the fitted coefficients to 9.9e-20 and the public field at 815 points to 4.32e-14 on validation binary 17. The reconstructed bare masses agreed to 3.33e-16. On a third integration grid the flux/source mismatch there fell from −2.81e-5 to −7.88e-8. The shifted-grid Hamiltonian-plus-Robin norm changed from 3.802e-4 to 3.800e-4. A separate fresh-process check at the reserved edge verified the ordinary four-input CLI and focal identities. These checks and the scalar-floor calculation are in `runs/gwj/GWJ-037/review/`.

A direct weighted projection using all 925,312 inner edge points gave an optimal scalar of 0.9999957415706917 and minimum relative L2 of 1.42687162427494e-5, agreeing with the independent two-norm calculation. The full repository test rerun with bytecode kept outside the vendored source passed 321 tests. The same two historical NRPyElliptic build tests failed because their C source directories are absent. An earlier run also detected generated Python bytecode inside the checksum tree; moving that cache outside the tree restored the vendor integrity check. No vendored sources or checksums changed.

## GWJ-038 — wide-domain spatial accuracy and sampling controls

Opened 2026-12-10 23:46 UTC from `7475bb4574d4183e18b9018dcaeb2edb3204ecc3`. The active target is the regular field and both bare masses in a forward pass over the entire aligned-spin family, target ratio 1 to 10 and independent signed spins −0.9 to +0.9, at full separation 10 in units of the summed individual target masses. GWJ-037 supplies a regression control restricted to its original bounds. Start the wide solve from zero and retain its predecessor's verified JAX float64 field representation, ADM mass closure, nonlinear Hamiltonian residual and outer Robin condition.

Compare the original three-patch sampling against changing the two balls' radial stretching at matched resolution. Fit spatial readouts independently at the first four configurations before attributing any error to parameter interpolation. The evaluation rows below give (target ratio, signed light spin, signed heavy spin). Transverse spins are zero.

| Index | Role | Parameters |
|---|---|---|
| 0 | Equal-mass nonspinning control | (1, 0, 0) |
| 1 | Intermediate development | (4, 0.45, −0.6) |
| 2 | Extreme development | (10, 0.9, −0.9) |
| 3 | Extreme development, reversed spins | (10, −0.9, 0.9) |
| 4 | Reserved interior | (2.73, −0.37, 0.58) |
| 5 | Reserved high-ratio edge | (9.37, −0.83, 0.73) |

The six-row NRPyPN table is `runs/gwj/GWJ-038/pn_eval.json`, SHA-256 `9c3c09b888a0b74bc2529f9153d07f3f4db8d1e35daba7264b7e5e280d15f5a8`. Training uses equation data only. Independently converge the TwoPunctures targets from zero, measure reference resolution changes on difficult cases, and verify serialized fields at both foci. Score inner and full-domain volume-weighted L2, both cores and overlaps, near exterior, both bare masses, residual and flux. The shared operator must pass 1e-5 on the inner field and both masses at reserved inputs. A per-binary fit diagnoses spatial capacity and cannot satisfy the operator goal. Keep reserved field values out of development, and freeze a shared checkpoint before unsealing them.

Job `49982632` runs both sampling arms on one H100 from code `0a525afa3af0d1a963b0b3c5a7b3eaf37108dc48`, with launch archive `ad27386c45d3d77a7435da6b866e39b675f453153bc0c39a6a3ccbdb93c52f06`. Use `python -m pinndorama.solvers.punctures_3d.pn_spatial_control --config configs/punctures_3d/GWJ038_spatial_controls.toml --pn-table runs/gwj/GWJ-038/pn_eval.json --case-index 2 0 1 3 --output-dir OUTPUT`. The mass-scaled arm holds the radial chart coordinate of one individual target mass fixed at its GW value for each ball. At q=10 the heavy/light sinh widths change from (0.22, 0.20) to (0.301132, 0.113991), restoring first-stage light-core shells inside one light mass from 8 to 17 with the same chart supports and point counts.

At q=10 with opposing spins, the original alternating cold target reference missed the joint 2e-11 tolerance after 150 steps at TP16. Allowing 177 steps converged. A safeguarded Anderson update at `816c66c` reached the same root in 36 steps. On the historical 4,194,304-point grid their fields differed by 7.44e-11 inside radius 15, and the larger relative bare-mass difference was 1.16e-10. The iterator uses only TwoPunctures' own field/mass proposals and accepts them using the coupled equation. The final references still require independent spectral resolution checks. Raw controls and commands are under `runs/gwj/GWJ-038/ref_control/`.

Both spatial controls completed on the H100 in 3 min 35 s together. All 40 checkpoint checksums verified after retrieval. The independent equal-mass TP48 comparison gave inner relative L2 errors of 1.385e-5, 4.556e-7, 2.709e-7 and 2.600e-7 for the four original-grid stages. The respective full-domain errors were 7.431e-6, 4.029e-6, 4.008e-6 and 3.525e-6. The last mass-scaled stage gave 2.601e-7 inner and 3.536e-6 full-domain. Both were independent spatial fits for this binary.

At the positive-light-spin q=10 corner, the preliminary TP16 comparison gave inner errors of 0.516, 0.384, 0.265 and 0.189 on the original grid, and a final full-domain error of 0.216. The last stage recovered 87.6% of the integrated source in the flux. Increasing the number of samples near the light hole by changing the sinh widths gave worse errors of 0.210 inner and 0.244 full-domain at the same point count. On an independent equation grid the normalized final residual rose from 0.242 to 0.274. Across the two corner spin assignments, 84–87% of the squared interior residual was within one light-hole target mass and 90–95% was in the azimuthal monopole. This motivates testing separate changes to nonlinear convergence and to the local radial representation. Regional score tables, reference provenance and independent equation audits are under `runs/gwj/GWJ-038/review/`. Keep TP16 results provisional pending reference refinement.

**GWJ-038B.** Job `49982856` at `18e3e95` increases within-stage nonlinear sweeps from 4/2/2/2 to 24/12/6/4 on the original grid. The run starts from zero, reuses the GWJ-038 feature seeds and freezes each completed prefix in turn. Run the two q=10 corners and the off-design q=4 case. Use the GWJ-038 spatial command with `GWJ038_long_sweeps.toml` and `--case-index 2 3 1`. Source archive SHA-256 `ec873948d37142291d2d47a1d8720d5133a0914860dc8239d64133d9d26a519e`. Separately test a parameter-conditioned bank of smooth monopole profiles with widths proportional to each target mass against the original-grid equation. The TwoPunctures reference enters only after fitting.

The long sweep job completed in 3 min 48 s with all 15 checkpoint checksums verified. Preliminary q=10 positive-light-spin TP16 inner errors across the four stages were 0.5070, 0.2865, 0.1701 and 0.1129. Full-domain errors were 0.5589, 0.3203, 0.1909 and 0.1278. Flux/source rose from 0.5685 to 0.9099. In the final prefix the heavy/light bare masses differed from the coarse reference by 3.38% and 72.36%. More iterations improved the field substantially and left a large light-hole error. A smooth per-hole monopole-only diagnostic trained on the original three-patch grid from zero gave 0.717 inner error on the same coarse reference. The spatial control with the original Fourier stages remains stronger. An independent review proposed retaining the local quadrupole as well to resolve the anisotropy in the spin source.

## GWJ-039 — shared wide aligned-spin operator

Start from zero at `c8948b8`. Fit all spatial readout coefficients in each of four additive stages using the JAX float64 C06 trunk and the original three-patch grids. The branch is a degree-six total-degree Legendre expansion in log mass ratio and the two signed spins, with 84 coefficients per spatial readout. The physics training design has 27 anchors and 256 Latin-hypercube binaries, seed 150938. Both spins range independently over [−0.9, 0.9] and q over [1, 10] at full separation 10. The training table SHA-256 is `d1e7d6a54eb5389a6dbdfff4cb556a2e497e5d87459ef0af4b2dbc22c2654130` and the source archive SHA-256 is `9eea243d3d7ff16e0c13d93d0d26ef9ff5995ac5b2ec6cc48800ccb7444d5705`. Recheck the nonlinear equation and outer condition on both grids for every binary after projecting the proposals into the shared branch. Each subsequent correction sees the actual projected prefix. Record a rejected stage as a zero update. At inference a new query contracts the branch with the spatial trunk and recovers both bare masses algebraically from the two predicted focus values.

The portable training checkpoint records each completed stage and intermediate node proposals every 16 binaries. A reduced two-stage run reproduced the same weights and field bitwise when resumed in a fresh process. Use the ordinary [training and evaluation commands](solvers/punctures_3d.md#wide-aligned-spin-field-operator). Use rows 0–3 for development and keep the two reserved field tests sealed until a model is frozen. A stage-one leave-one-out field-update diagnostic and direct comparison against independent spatial fits distinguish branch error from the spatial approximation error.

Job `49982914` exited before fitting because the Mac and H100 hosts differed by one float64 rounding unit in regenerated log-spaced interior mass ratios. Spin inputs, separations and the table digest matched. Revision `884907e` verifies the exact endpoints, order, spin coordinates and authenticated table, allows up to four float64 spacing units only in the regenerated interior q check, and uses the actual table values for both physics and branch projection. A regression test rejects permuted rows, modified spins, modified endpoints and a larger mass-ratio discrepancy. Job `49983012` passed this check on a single H100, reporting 283 binaries, rank 84 and float64 enabled. The corrected source archive SHA-256 is `6712fbf59eb9b0e1aaba61bfac41d24f333bb10ced23709bc7175c16a1149a87`.

**First shared checkpoint.** Stage one completed all 283 physical fits in 294.53 s and accepted the full projected update, with normalized train/shifted RMS residuals of 0.409/0.407. SHA-256 `a62e4bdf515aedcb87fdf687fe0e529a1eb01ea796940c2ffd7606669530ec32`. Against TP48 on the historical grid, its inner/full errors were 0.14481/0.14227 at equal masses and zero spin, and 0.02101/0.02145 at the off-design q=4 development binary. Heavy/light bare-mass relative errors were 0.00533/0.01264 and 0.00148/0.00159, respectively. The independently fitted four-stage q=4 controls reached 4.63e-5 inner on the original grid and 4.09e-5 on mass-scaled sampling. Their full errors were 5.11e-5 and 1.19e-5. Independent review found the first shared stage regressed against the zero-field residual at the weak-field equal-mass anchor even while the aggregate improved. On 283 binaries and a separate shifted grid, weighting the saved proposals by inverse field norm reduced the worst residual relative to zero from 1.635 to 0.809. It also increased corner field discrepancies relative to their individual fits. Retain independent physical field checks when choosing a projection.

Stage two fit 283 proposals in 415.35 s, with an accepted full nonlinear update. At the unseen q=4 binary TP48 inner/full field errors fell to 0.006732/0.007998, with heavy/light relative bare-mass errors 0.00161/0.00432. At the equal-mass zero-spin anchor they remained 0.13543/0.13126, and the light bare-mass error increased to 0.01778. The independent spatial audit confirmed two different limits. At q=10 the shared and per-binary C06 corrections have similar field shapes. At the weak-field anchor the shared branch gives a poor field despite an accurate individual fit. At fixed G15 stage-one physics proposals, an offline degree-eight relative-field fit reduced inner disagreement with the individual q=4 fit from 0.797% to 0.129%. The worst leave-one-out interior discrepancy rose from 48.7% to 67.6%, so this does not establish uniform interpolation accuracy. Weights remain frozen while the remaining production stages run.

## GWJ-040 — a mass-scaled spatial bank and a shared branch

Compare with GWJ-039 from zero, using the same 283 inputs and C06 correction grids. Begin with ten widths from 0.03 to 3 individual target masses at each hole and two angular patterns per width. The first is isotropic and the other is a smooth quadrupole about the orbital angular momentum. Its shared azimuth dependence includes both a constant and cos(2φ). The basis contracts against 40 predicted amplitudes. Its raw features equal the physical profiles multiplied by the existing envelope denominator, so its physical field, Laplacian and Robin condition can be evaluated analytically without cancellation. Train the initial stage on the fourth, densest three-patch grid. All stages use the same nonlinear Jacobian-weighted Hamiltonian and outer Robin equation, with bare masses determined from the combined field at both foci.

**Spatial development control.** A cold q=10 fit using the new basis at `3fd9061` reproduced the independent prototype's field and objectives. TP16 and TP24 themselves differ by 11.25% in inner L2, 10.57% full-domain and more than 20% in both bare masses. On TP24 the standard four-stage control, longer-sweep control and local basis alone scored 27.44%, 20.35% and 7.70% inner error, respectively. With the bank frozen, the four successive C06 corrections scored 8.69%, 8.76%, 8.28% and 7.91%. After the last correction the heavy/light bare-mass errors were 17.6%/16.7%. On TP16 the bank alone scored 4.00%. The ranking of the two representations survived that resolution change. Absolute accuracy and the choice of best prefix at the corner require finer independent references. Each stored forward field is scored separately from its training residual. Files are under `runs/gwj/GWJ-038/hybrid_control/` and `runs/gwj/GWJ-038/review/`.

**Shared model.** Pin `500482d`, configuration `configs/punctures_3d/G16_wide_core.toml`, archive SHA-256 `249fbd8696985cd777baf5a1e5b0b8ab3003318c94ab3a0f27a33bbfcfdbc96e`. Start the shared bank from zero. Compare uniform, inverse local-field norm and exact-anchor projections of its 283 independently learned readouts. For each candidate evaluate the actual query-specific field and focal masses, and choose the scale using the nonlinear training and shifted equations. The first stage requires every one of the 27 tensor anchors to retain or improve both objectives. Choose among eligible fits using the larger of the two normalized RMS residuals. The C06 stages then train from the contracted core and each accepted correction. Cross-check the weak-field anchor and extremes after every projected Fourier correction. A compact end-to-end run reproduced all eight final weight arrays bitwise when resumed from either a core or Fourier proposal archive. Use the G15 training and prediction commands with the G16 configuration and a separate output directory. The two reserved development-independent fields remain sealed.

TP48 verifies that the core alone has inner/full errors of 0.07167/0.07864 for q=1 zero spin, and 0.02924/0.02540 for the q=4 development case. The cold high-spin gain comes with weaker spatial accuracy in these two cases. Test both after the Fourier corrections, and retain the better verified prefix per comparison. The independent four-point public evaluator of the reduced model returned the field and both masses and reproduced the two target-mass identities at machine precision.

**Reference refinement.** The q=4 TP48 binary SHA-256 is `161a407722cf5e3c9a75250ba9e28f533e934ca4df6b50f1def8317558f6272d`. The achieved target discrepancy was at most 1.43e-11, with heavy/light bare masses 0.6561124490405728/0.173413834101178. Review independently checked the spin rotation and raw Bowen–York spins against the saved reference. At q=10 an independent two-mass secant solve of the TP24 problem agreed with the original converged field to 1.87e-10 inner and 1.11e-10 full-domain. The tested reference-only option is at `8f3d4af`. The two q=10 TP48 cold solves, the positive-light-spin TP60 refinement, and a q=4 TP60 refinement are running. The 283-case G16 bundle is staged for submission once the single permitted debug job clears. The G15 control job and G16 fit each have a two-hour limit, with rolling restart files.

**Focal equation diagnostic.** On independent native Gauss grids we evaluated Green's identity for the physical Hamiltonian source at each puncture, including the field and its normal derivative on the finite outer sphere. The result measures the consistency of both field values that determine the bare masses without any reference solution. At q=10 the forward heavy/light focal fields minus their source-and-boundary integrals were −0.05187/−0.15603 for the original four-stage control and −0.01892/−0.01901 for the cold quadrupole bank. At equal masses the original control agreed to approximately 8e-11 absolute. A separate q=10 trial fitted two scalings of the already trained bank to the two integral equations using a 90×90×24 rule. Scales 1.01803 and 1.01594 reduced the two defects to 7.2e-11 and 1.0e-7 absolute on a 140×140×24 rule. TP24 inner error decreased from 7.70% to 6.09%, but light bare-mass error increased from 18.9% to 19.7% and the independent local PDE norm increased. Keep this as a diagnostic. The ordinary operator remains forward-only. Running `pn_flux_audit` now also reports both finite-sphere Green estimates, their boundary terms and their differences from the two predicted focus values. Its manufactured Poisson test checks the displaced foci.

**High-spin reference fields and spatial resolution.** Both q=10 development corners converged at TwoPunctures resolution 48×48×24. Their binary SHA-256 digests are `70c0a647a9bbdfecd9a88c5e71497f5d173ac53c5c52baa9349927d310b5d52a` (A) and `326063f35945e3fca0fd8c123ddf3500938ecd68ccd92f6677af80f98007f2f1` (B). The A field changes by 2.35% inside r<15 and 1.51% over the full grid from TP24 to TP48. Its two bare masses change by 6.82% and 41.21% relative to TP48. TP48 is a development reference while the higher-resolution check runs.

With the punctures at z=±5 in units of the sum of the target masses, we estimated each individual marginal surface as a radial graph about its puncture. We evaluated the outgoing expansion using the TP48 conformal factor and the binary Bowen–York extrinsic curvature. We solved for the real spherical harmonics through degree six and checked the resulting expansion on an independent 24×48 angular rule. Across the two opposite-spin corners, the heavy surface radius spans 0.1662–0.1672 and the light surface spans 0.0140–0.0149 (rounded out). The corresponding area radii are about 1.486 and 0.148. The angular mean coordinate radii change by less than 3e-7 between degrees four and six at this reference resolution. An independent coordinate-sphere calculation returns mean-expansion zeros of 0.16668 and 0.01441 in corner A. On the original 30-shell grids, 10 heavy and two light shells lie inside their respective mean radii. Adjusting the sinh widths at fixed patch radius and point count gives five and eleven. At 73 shells the counts change from 24/4 to 13/27. These counts diagnose spatial coverage. The calculation sought individual surfaces only. Repeating the identical surface solve for corner A at TP24 gives heavy/light mean radii of 0.1553/0.02065, compared with 0.1667/0.01440 at TP48. The light-hole coordinate radius still needs reference-resolution confirmation.

### GWJ-041, short-scale spatial profiles and a finer light-puncture grid

The cold spatial controls motivated a 116-channel bank with mass-scaled widths, regular dipoles and degree-four angular structure. Hold the 283 binaries, parameter branch, Fourier correction schedule, three patch boundaries, and number of collocation points fixed relative to G16. Apply the same case-specific sinh widths to cold core fitting, shared-stage acceptance and subsequent Fourier corrections. The core schema and checkpoint layout distinguish this trial from the 40-channel G16 control.

Using the development reference, the new cold core gives inner/full relative errors of 0.002844/0.002040 and 0.003100/0.002140 at the two q=10 high-spin corners. At q=4 it gives 0.003072/0.002626. These numbers come from independent per-binary equation fits. The A corner's successive four Fourier corrections give inner errors of 0.002022, 0.002266, 0.003023 and 0.002993 and full-domain errors of 0.000378, 0.001144, 0.002065 and 0.002204. The first correction is the best field checkpoint in this trial. The light bare-mass error stays above 3%. Shared-operator training and reference convergence are separate outstanding checks.

**G15 shared control.** On the independently drawn 96-binary physics panel, the normalized RMS residual at zero and after the first three stages is 1, 0.4351, 0.3384, and 0.2439. The corresponding worst case is 1, 1.3386, 1.2977, and 0.8193. Stage three gives RMS values of 0.1593 in the interior, 0.2338 on the q=1 face, and 0.3137 on the q=10 face. Eight of the 96 forward fields still have negative regular-field samples. This panel evaluates the equation only.

**283-binary grid audit and H100 bundle.** We reconstructed the actual per-case grids from all 283 authenticated training rows using the shared trainer. G15 and G16 each produce a single pair of core sinh widths, (0.22, 0.20), across the full design. G17 produces 259 distinct pairs for 259 distinct mass ratios. With 30 radial cells per puncture, G17 keeps 17 shells within one individual target mass on each patch for every binary. At q=10 the corresponding G15/G16 counts are 21 heavy and eight light. The G17 grid depends on target mass and uses the same coordinates for all spins at fixed q. The spin dependence of the coordinate horizon size remains a distinct sampling question. G17 code revision `f0458b7` and source archive SHA-256 `bf09e2e0761a1b9b8b991fdea2d7b3bc3e435f94821ff5ccbdf4ddea9e7ecf6b` have been staged for the matched H100 training comparison.

**GWJ-041 H100 run.** Slurm job 49985481 started on 11 December at 02:16:29 UTC after G16 ended successfully. Verified the source, launcher and 283-row training-table manifests before startup. The two-hour debug allocation runs one H100, JAX float64, 116 cold core features and four Fourier corrections. Checkpoints and complete per-case proposals are transferred together for each stage, with separate remote SHA-256 verification. Both 96-case equation panels and all five open TP48 development fields use the same grids and references as G16. Fine q=4 and q=10 A TP60 checks use independent converged spectra.

**Local core capacity before parameter projection.** The first 32 G17 nodal proposals include all 27 tensor anchors. The transferred partial matched remote SHA-256 `839f0514df148007a816934f87ffb3af3dff84177ea453f006ff7c0a34f73024`. Compare each of these 27 local fits with its G16 counterpart on the same independent 83 × 73 × 43 native grid, including the nonlinear Cartesian source and both inferred masses. G17 reduced the residual in every case. Overall RMS residual divided by the zero-field residual fell from 0.18323 to 0.09571. On the 12 anchors with both absolute spins equal to 0.9, it fell from 0.15868 to 0.01837. On the three zero-spin anchors it moved from 0.29583 to 0.28182. This comparison changes both the core bank and sampling rule.

| Local anchor / reference | G16 inner / full field L2 | G17 inner / full field L2 | G17 heavy / light relative mass error |
|---|---:|---:|---:|
| Equal mass, zero spin / TP48 | 0.07167 / 0.07864 | 0.02125 / 0.0007341 | 0.000162 / 0.000162 |
| q=10 A / TP48 | 0.05799 / 0.05705 | 0.002844 / 0.002040 | 0.00819 / 0.03373 |
| q=10 B / TP48 | 0.04730 / 0.04713 | 0.003100 / 0.002140 | 0.00849 / 0.03152 |
| q=10 A / TP60 | 0.05676 / 0.05548 | 0.003663 / 0.003711 | 0.00796 / 0.00679 |

These preliminary field comparisons contract each binary's own equation-trained readout. The first shared G17 forward score requires projection and the complete nonlinear guard over all 283 cases. Retrieve the matched snapshot, all measured regions and replay scripts from `GWJ-041-f0458b7/early_anchors_391d3017cd04.tar.gz` in the campaign scratch directory, SHA-256 `391d3017cd0411bc6b03a654c01d818435022754ecfc509ade4d386f12f07e17`.

**First shared forward checkpoint.** All 283 cold fits, parameter projection and the original/shifted nonlinear guards took 2,579.2 s on the H100. The uniform projection received zero amplitude. The field-relative projection accepted the full update and reduced the training/shifted RMS norms to .12657/.12662 of zero. Reloaded stage SHA-256 `e3c2b5efe66c10e98928d5434c5dcb5d54f733b5d8c1a20cb0ca098fd32ca2ae` gives .25222/.27699 on the two independent 96-binary equation panels. Its 283 raw proposals have SHA-256 `da3d175153139b1f33f563d0135a3209c6ddb23dfe9a78d60ca68e5fb10df797`.

| Open binary and reference | Inner field | Full field | Heavy / light bare errors | Flux/source |
|---|---:|---:|---:|---:|
| Equal mass, zero spins, TP48 | .02107 | .001034 | .0000796 / .000150 | .99937 |
| q=4, TP60 | .003268 | .002855 | .00000366 / .000727 | .99675 |
| Weak q=10, row 77, TP48 | .09743 | .09661 | .000331 / .000334 | .90237 |
| Strong q=10 A, TP60 | .01179 | .01128 | .02132 / .00874 | .99472 |
| Strong q=10 B, TP48 | .003691 | .001841 | .00302 / .07250 | 1.01326 |
| Same-sign q=6.78075, spin-face row 8, TP48 | .05356 | .05184 | .01311 / .21731 | 1.03103 |

At strong A, projecting the 283 local fields into the parameter branch increased the TP60 inner error from .00366 to .01179. At equal mass the first shared and local inner errors were similar. A shell decomposition of the **unprojected** fields at radii .3, 1 and 3 times each component's target mass assigns .925, .688 and .660 of the equal-mass squared error to the spherical mean. At strong A the light-hole mean accounts for .984, .898 and .823 on TP60. The local angular quadrature agreed within .00018 in these fractions when doubled. Regional scores and the independent shell audit are under `runs/gwj/GWJ-038/h100_g17/` and `runs/gwj/GWJ-038/review/g17s01_*.json`. The first Fourier correction tests the large weak-spin and flux errors after freezing this shared core.

**First Fourier correction.** From the shared stage-one checkpoint, 283 new binary-specific corrections and their shared projection took 298.0 s. The shared stage accepted one quarter of the proposed amplitude. Its nonlinear RMS relative to the frozen core was .93873/.93806 on the original/shifted samples. On the shifted grid the raw binary-specific updates reached .51978. Among 30 weak-spin training rows their RMS was .32166, whereas the shared update reached 1.03263. All 106 strong-spin training rows improved their shifted equation norm. The independent mass-ratio/spin-face RMS values after applying this stage were .24619/.26336. The field error at weak row 77 improved from .09743 to .03953 inside radius 15 and from .09661 to .03662 in the full domain, with flux/source moving from .90237 to 1.03720. At q=4 TP60 the inner/full field errors reached .002624/.001825. Equal mass gave .03397/.02236 and same-sign face 8 gave .07557/.07653. At q=10 A on TP72 the stage-one and stage-two inner/full errors were .01207/.01164 and .01238/.01225, respectively. Stage two had heavy/light bare errors .02104/.01797 on TP72 and .000731/.001604 at weak row 77. All seven spatial regions, both masses, and flux are retained per binary. The stage SHA-256 is `8f050fd919bf901b7586d8ff8cf39d43f80731cc1b7ae82f36b3981f383cf252`. Its full node-proposal SHA-256 is `0bc01fc13a7248294e62dc441a41dabbcb30be645b7c0c6f65882c3c8f097ebe`. The residual-conditioned comparison uses these same frozen proposals.

**Second Fourier correction.** The shared stage-three update accepted one eighth of the proposed amplitude in 434.7 s. On all 283 binaries the shifted norms relative to the frozen parent were .37605 for the local fits and .99057 for their shared parameter readout. On the 30 weak-spin rows they were .17815 and 1.11111, respectively. The two independent 96-case panels gave .24892 and .25728. TP60 q=4 inner/full errors decreased to .002324/.001435, while weak q=10 increased to .04845/.05288 with flux/source 1.05474. Strong A on TP72 reached .01217/.01209 with heavy/light bare errors .02056/.01836. The same-sign q=6.78075 field reached .07691/.07805 with a light bare error of .21623. Stage SHA-256 `1afff95609bef030b1043b6b18180bba66c22ece54e69166266148f7c2b85bea` and proposal SHA-256 `c6234f8b01e75558604e0608503d695213b053f1f16dba2a394c6dcb3328b63a` identify this prefix. The next two bandwidths are retained for comparison with the same five-stage G16 schedule.

**G15 stage three, independent field comparison.** With the saved forward operator the TP48 inner/full errors are 0.15327/0.15003 at q=1, 0.005910/0.006934 at q=4, and 0.33138/0.37245 and 0.33142/0.37195 at the two q=10 corners. Heavy/light bare-mass relative errors for the same four binaries are 0.00261/0.01599, 0.00120/0.00177, 0.40286/1.22557 and 0.40409/1.21666. Corresponding flux/source ratios are 1.1399, 1.0055, 0.7884 and 0.7897. Independently fitted stage-three spatial controls reach inner errors of 2.71e-7, 2.80e-4, 0.3300 and 0.3288. This comparison identifies a parameter-branch limitation at low q and a spatial limitation at the two extreme-spin q=10 anchors.

### GWJ-043, spatial sampling using forward-predicted bare masses

From the independently fitted, frozen G17 spatial bank at `f0458b7`, fit the first C06 correction for q=4 and both opposite-spin q=10 development cases. Compare the original patch widths, the target-mass widths, and widths determined once from the parent prediction of each bare mass. The third arm uses the same reference concentration and patch limits as the target-mass arm, replacing the scale radius of each hole by its predicted bare mass. The parent coefficients, Fourier basis, seed, equations, number of points, optimizer and acceptance grids' offsets are held fixed across arms. All trials use the existing three spherical sampling patches and the same global SinhSymTP field basis. Evaluate frozen weights against TP48 after fitting and compare regional field errors, both bare masses and flux. The reference mass and surface fits from the horizon diagnostic do not enter any arm.

Across the original, target-mass and predicted-bare-mass arms, respectively, TP48 inner errors after one correction were 0.0002644, 0.0002942, 0.0002632 at q=4, 0.002513, 0.002022, 0.002248 at q=10 A and 0.002910, 0.002322, 0.002596 at q=10 B. At A the full-domain errors were 0.001320, 0.000378, 0.000836 and at B 0.002058, 0.001190, 0.001606. In both high-spin cases the target-mass grid produced the best field. Retain G17 as the control. A second readout-only trial enforcing puncture-centered Green identities reduced the light focal defect from −8.61e-4 to 4.98e-6, but worsened the full-domain field and left the light bare-mass discrepancy above 3%. TP48 itself has a light focal Green defect of about 0.004, which the TP60 refinement will check.

### GWJ-044, single-puncture horizon estimate for each sampling ball

The G18 trial uses the usual isolated Kerr quasi-isotropic coordinate horizon scale, h = (M_i/2) sqrt(1 − χ_i²), with the target mass and signed aligned spin of the corresponding hole. This is an estimate in the binary puncture coordinates. The grid needs only the operator inputs. At zero spin it reproduces the G17 grid. Within half a target mass, scale the radius by 2h/M_i. Join smoothly to the G17 radius at one target mass and include the derivative in the physical quadrature weight. The number of shells, exterior grid, loss and field representation follow G17. The same grid rule applies to the core fit, both shared acceptance grids and the Fourier corrections. Compare the first correction from the exact same three frozen G17 parents as GWJ-043 and score all regions against TP48. [Quasi-isotropic Kerr radius, equations 8–9](https://arxiv.org/pdf/1001.4077#page=2)

**Matched results.** The single-hole proxy radii at q=10 and |χ|=0.9 are 0.19813 and 0.01981 in total target-mass units. On the 73-shell grid the heavy/light counts inside those radii rise from 15/29 to 29/36. The counts inside one mass stay at 43/42. Independent checks found a monotone map, correct first/second radial derivatives, unchanged zero-spin grids, sign invariance and consistent volume weights. The finite 30-shell light-hole grid under-integrates a radial Gaussian of width h by 4.17% with the new map. At 73 shells the discrepancy is 0.126%.

| TP48 inner relative field error | q=4 | q=10 A | q=10 B |
|---|---:|---:|---:|
| Cold G17, target-mass grid | 0.003072 | 0.002844 | 0.003100 |
| Cold G18, single-hole horizon grid | 0.003069 | 0.002084 | 0.001888 |
| Same G17 parent, first correction on target-mass grid | 0.0002942 | 0.002022 | 0.002322 |
| Same G17 parent, first correction on horizon grid | 0.0003006 | 0.002519 | 0.002861 |
| Same G18 parent, first correction on target-mass grid | 0.0002605 | 0.002245 | 0.001700 |
| Same G18 parent, first correction on horizon grid | 0.0002703 | 0.002559 | 0.002008 |

The cold horizon bank gives full-domain errors of 0.002621, 0.001629 and 0.001627 in that order. The q=10 heavy bare-mass errors decrease to 0.0367% and 0.0485% while the light bare-mass errors remain 3.39% and 3.18% against TP48. The proxy improves the high-spin cold bank. In each matched correction pair the target-mass grid gives the smaller inner error, and at q=10 A the cold G18 parent still has smaller inner error than either of its two corrections. Keep both accepted parents available for shared training. The 283-binary G17 control remains staged; these are equation-only, single-binary comparisons.

The sampling code and tests are pinned at `46858332c136cc2eb3691edf011d41f8b87dc320`. The fixed-case reproduction bundle `GWJ-041-f0458b7/gwj044_sampling_controls.tar.gz` in the campaign's MareNostrum scratch directory contains the three parents, driver scripts, PN inputs, authenticated TP48 references and per-arm measurements. SHA-256 `cc577c36a6d6326808a9d10985fac0c00bb4834637b8471c6254826d3afd0ec6`. From the repository root, extract the bundle and run its `runs/gwj/GWJ-038/review/horizon_core_control.py` and `parent_mass_grid.py` with the G18 config, explicit case, input table, parent and reference paths. The training code uses the saved physical inputs alone.

**Completed G15 and next allocation.** Job 49983012 completed in 53m27s. All ten checkpoint and training archive hashes passed. The fourth stage has SHA-256 `3a72e200512aa4d8791450fca6f8816e94e572c7b2faf496d73d25865e35618e`. Its independent 96-binary RMS/worst equation ratios are 0.20164/0.57453, with six regular fields having negative samples. Its inner/full TP48 field errors are 0.13368/0.13205 at q=1, 0.003043/0.003731 at q=4, 0.26371/0.28951 at q=10 A and 0.26403/0.28940 at q=10 B. The light-mass relative errors at the two high-spin corners remain 0.9570 and 0.9496. Core-augmented G16 job 49984032 is training on one H100. The debug QoS accepts only one submitted job per user, and the G17 submission monitor waits for G16's final checkpoint.

**Fixed-binary angular control.** A local spherical Green identity on a ball of radius three individual target masses detected a missing degree-three component around the light hole. On q=10 A, the field from the 116-feature G18 bank disagreed with its own equation by up to 3.48e-4 RMS in this component. The two regular solid harmonics `x_i(5y_i²−r_i²)` and `z_i(5y_i²−r_i²)` captured the defect at `r_i ≈ 0.3 M_i`. Here the origin is the individual puncture and the orbital angular momentum points along solver y. Apply both patterns at the ten existing widths on both holes, with radial factor `a⁴/(a²+r_i²)^(7/2)`. Cartesian automatic differentiation verified their analytic Laplacian and Robin terms, including at both foci. The three physics fits used the G18 horizon sampling, full nonlinear equation, target-mass closure and the same 50-iteration ceiling. References were used for evaluation.

With the 116 weights frozen, fitting the 40 new readouts reduced the light-hole degree-three Green defect to 6.47e-6 on A and 6.42e-6 on B. TP48 degree-three field error at `r_i ≈ 0.3 M_i` fell from 3.36e-4 to 8.78e-6 on A and from 3.07e-4 to 1.39e-5 on B. Volume-weighted field scores stayed close to the parent. Fitting all 156 readouts from zero allowed the nonlinear source to redistribute the correction. All entries below are forward-only relative L2 errors, inner / full, on 256 × 256 × 64 points.

| Per-binary spatial fit | q=4 | q=10 A | q=10 B |
|---|---:|---:|---:|
| Cold G18, TP48 | .003069 / .002621 | .002084 / .001629 | .001888 / .001627 |
| Cold 156-readout bank, TP48 | .003020 / .002567 | .001885 / .001426 | .001732 / .001482 |
| 156 readouts plus one target-mass-sampled C06 stage, TP48 | .0002569 / .0002761 | .001817 / .001773 | .001566 / .001478 |

The joint cold fits took 12.7, 36.1 and 32.5 s locally under concurrent load. The cold light bare-mass errors at q=10 moved from 3.39% to 2.85% on A and from 3.18% to 2.74% on B. At q=4 the independent TP48→60 field change was 2.09e-7 inner and 2.04e-7 full. Against TP60 the 156-readout bank plus the first target-sampled correction scored 2.567e-4 inner and 2.759e-4 full. For comparison, the older 40-feature G16 bank with four independently fitted C06 stages scored 4.537e-5 inner and 3.680e-5 full on the same TP60 field. Per-case checkpoint identities and regional errors live in `runs/gwj/GWJ-038/review/octupole_case{01,02,03}/`.

**Reference resolution at high spin.** Integrating the Cartesian Bowen–York source over the full domain gives the predicted value of the regular field at each focus. The q=10 TP48 light focal field exceeds its own Green prediction by 0.003997 on A and 0.003842 on B, despite outer flux/source ratios within 3.3e-7 of unity. At q=4 the light focal defect is −5.27e-7 on TP48 and −2.62e-8 on TP60. For q=10 A, the 116-feature G17 bank plus one correction and TP48 differ by −0.09723 at the light focus. At a radius of three light target masses, the change in the self-consistent source integral and the shell mean accounts for 95.37% of this difference. The focal mass and the regular field both enter the nonlinear source. A matched equation-only monopole refinement reduced the network's global light focal defect from −8.61e-4 to +4.98e-6, while its light mass discrepancy to TP48 changed from 3.39% to 3.35%. Full-domain field error worsened from 3.78e-4 to 1.71e-3. Retain the frozen parent. The high-spin light-mass accuracy requires an independently refined reference.

### GWJ-042, learned hidden features in the parameter branch

The code at `d21244c` fits 49 tanh units plus 35 degree-four Legendre terms by variable projection on the authenticated G15 stage-one proposals. The checkpoint SHA-256 is `fd9da58489d827a6e22c226699ccb607eae60580124b5851ee860c979dc5c2c8`. Physics-only training and the true nonlinear train/shifted guards over all 283 binaries took 49.84 s locally. Its independent 96-binary RMS/worst ratios are 0.37702/0.86117. As a control, an 84-feature inverse-field-weighted degree-six branch scores 0.39564/0.84646. Against TP48 the trained branch's inner errors are 0.0003374 at equal mass and zero spin, 0.01417 at the unseen q=4 point, and 0.5519/0.5646 at the two q=10 high-spin corners. The weighted polynomial wins at q=4 (0.01084). On the unseen weak-spin q=10 panel case 77, the learned model improves inner/full field errors to 0.02666/0.02237 from 0.05058/0.05485 for the weighted polynomial and 0.74530/0.59813 for the original uniform stage-one fit. Both mass errors are about 0.0004 here. TP32→48 on this case changes the inner field by 4.96e-6. All stage-one comparisons use the same 283 equation-only spatial fits. An interpolating Gaussian branch and a Gaussian correction to a relative Legendre fit gave independent panel RMS values of 0.40240 and 0.38477. Retain the trained tanh candidate for further spatial training. The two reserved evaluation cases remain sealed.

**GWJ-042 learned Fourier continuation.** Freeze the learned parameter features and all spatial stage-one weights at `fd9da58489d827a6e22c226699ccb607eae60580124b5851ee860c979dc5c2c8`. Train the ordinary stage-two Fourier readout from that parent on all 283 binaries. Regional TP48 comparisons below use the resulting forward pass. No reference fields or bare masses entered the training.

| Binary | Stage-one inner field L2 | Stage-two inner / full field L2 | Stage-two heavy / light relative mass error | Flux / source |
|---|---:|---:|---:|---:|
| Equal mass, zero spin | 0.0003374 | 0.0006302 / 0.0005498 | 4.80e-6 / 0.000138 | 0.99961 |
| q=4 | 0.01417 | 0.007849 / 0.007639 | 0.000831 / 0.004048 | 0.99077 |
| q=10, corner A | 0.5519 | 0.43835 / 0.48853 | 0.47762 / 1.55134 | 0.66645 |
| q=10, corner B | 0.5646 | 0.43308 / 0.48641 | 0.46477 / 1.56704 | 0.66818 |
| q=10, weak-spin row 77 | 0.02666 | 0.004514 / 0.003017 | 5.42e-5 / 0.000220 | 0.99750 |

The fresh local proposals took 3,352.0 s under concurrent load. Their saved partial SHA-256 is `21c8d67814d76d938280c594bd6a63803545746e26293d849d9ca753a125e4d4`. A scoring worker crossed a source update and raised an import error before fitting the shared head. Resuming the intact partial under frozen code at `7a88613` accepted the full shared correction. Recorded stage time including projection and checking was 3,771.7 s. Training and shifted RMS ratios relative to the frozen parent were 0.46622 and 0.46326. The independent interior/mass-ratio panel RMS fell from 0.37702 to 0.24768 and the signed-spin panel from 0.46927 to 0.31581. The learned stage substantially improved weak-spin row 77. Its high-spin inner field and light-mass errors remain large. Combining the core representation with an input-dependent Fourier correction remains warranted.

The standalone final SHA-256 is `2e2d27e434ccb1b7ff76b37bc4720c5fc505611135730fb50fbf19ca09ef4f69`. Replaying the complete archived proposal table from a fresh interpreter reproduced both stages' arrays bitwise and all 283 nonlinear train/shifted guards exactly. The verified 46-file archive, including both saved stages, the proposals, open TP48 references, scores and replay scripts, is `GWJ-041-f0458b7/learned_s2_5fb3d7c53dd4.tar.gz` in the campaign scratch directory, SHA-256 `5fb3d7c53dd42bf37a31c52c8efa311d24d6db3ee8022678e07f6ceed95f9214`.

### GWJ-047, joint physics fit after a learned first stage

Freeze the GWJ-042 forward checkpoint. Add a shared 40-channel mass-scaled monopole/quadrupole readout driven by the frozen 84 parameter features. Fit all 283 cases simultaneously against the nonlinear Hamiltonian equation and Robin condition, differentiating both bare masses through the focal field. From each G18 three-patch grid sample 72 heavy, 72 light and 112 exterior meridians, and four stratified azimuths per meridian. Include the inverse sampling probabilities in the squared loss. Use independent train/shifted draws, seed 150947. The analytic directional derivative agreed with a two-sided finite difference on 16 binaries. No TP data enter the fit.

With the zero-field equation norm as the per-case denominator, the 12-step joint Gauss–Newton readout decreased sampled train/shifted RMS ratios from 0.3583/0.3576 to 0.2037/0.2132. Preparing the 283 geometry and physics caches took 38.1 s and fitting took 3.67 s locally. Forward-only TP48 inner errors after this correction were 0.005480 at q=1, 0.009603 at q=4, 0.5190/0.5516 at the opposite-spin q=10 anchors and 0.09505 at unseen weak-spin case 77. The correction harmed both weak-spin fields. In the frozen parent, full-grid training residual norms span 0.000536–1.137 across binaries. Test whether predicting that amplitude from the parameters can preserve stagewise rescaling at inference. Compare gated and ungated readouts at an equal iteration budget, with per-case losses normalized either by the zero-field residual or the frozen parent's residual.

The 12-step head scored 0.23857 RMS on the original independent 96-binary physics panel, versus 0.37702 for its frozen parent. The standalone inference archive SHA-256 is `481d1904f16f3b5eef58c8dce1106dbed38b1a31722b8a83e127ad2b4a184c76`. The field cross-check used the same ordinary point and ring output graph. Both mass estimates were reconstructed from its two predicted focus values.

**Matched 36-step test.** A log-residual regression used only the frozen parent's full-grid equation norms on the 283 training binaries. Four-fold cross-validation selected a spin-amplitude floor of 0.003. RMS log-scale prediction error was 0.301, compared with 0.835 for the polynomial-only scale. The predicted scale for the equal-mass zero-spin anchor was 0.000574, versus the actual 0.000536. This positive scalar multiplies the correction readout as a function of the query parameters, so inference still needs only a forward pass.

| Shared correction | 96-binary RMS equation/zero | TP48 inner q=1 | q=4 | q=10 A | q=10 B | Weak q=10, unseen row 77 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen parent | 0.3770 | 0.0003374 | 0.01417 | 0.5519 | 0.5646 | 0.02666 |
| No amplitude, zero-normalized loss | 0.2332 | 0.006503 | 0.01248 | 0.4722 | 0.5136 | 0.11053 |
| Predicted amplitude, zero-normalized loss | 0.2331 | 0.0004331 | 0.01505 | 0.4685 | 0.5114 | 0.03257 |
| No amplitude, parent-normalized loss | 0.3109 | 0.0002782 | 0.00954 | 0.5582 | 0.5727 | 0.03137 |
| Predicted amplitude, parent-normalized loss | 0.3101 | 0.0001926 | 0.00568 | 0.5603 | 0.5714 | 0.02481 |

At fixed compute the amplitude predictor protects the weak binaries, and the loss normalization changes which binaries improve. None of these shared corrections meets the broad field target. On the same unseen row 77, two optional independent equation-only Fourier corrections from the learned parent reduced inner error from 0.02666 to 7.82e-5 and 1.65e-5. They took 17.8 and 48.0 s locally under concurrent load. After both, relative errors in the two bare masses were 2.47e-7 and 7.72e-7; full-domain field error was 1.01e-4. TP32→48 uncertainty on this row is 4.96e-6 inner. Query corrections and forward-only results are reported separately.

**Independent replay.** The reviewer regenerated every array in all 283 training and 283 shifted cache entries bit-for-bit from the saved parent, PN table, geometry and seeds. The physical slice has fixed separation 10 and aligned spins. Each retained spatial point represents its chart stratum and one of four equal azimuth intervals. The squared residual and Robin weights include their inverse sampling probabilities. On eight binaries and both grids, the independent Cartesian Bowen–York source and NumPy Fourier implementation reproduced the combined sampled norms to 6.88e-11 relative. The explicit derivative from the two implicit ADM equations agreed with the fitted mass Jacobian to 3.73e-16 relative. A centered difference at the saved nonlinear correction agreed with the objective derivative to 1.16e-8 relative. The recorded amplitude targets reproduced the original full, unshifted stage-one norms to 8.93e-12 relative. All five reloaded forward archives reproduced the original parent arrays and fitted heads. Across their 25 TP scores, pointwise versus ring evaluation differed by at most 5.17e-14. The 96 validation inputs and development row 77 informed method selection. The two reserved binaries remain sealed.

**Reproduction archive.** The checked snapshot contains 210 payload files, including the five trial forward archives, frozen branch parent and original proposals, per-case scores, physical inputs, independent review, two optional query corrections, authenticated evaluation references and the fixed-case angular controls. Use `GWJ-041-f0458b7/gwj047_eec1a3b73148.tar.gz` in the campaign's MareNostrum scratch directory. The local and remote SHA-256 is `eec1a3b7314893422441f68b64711790ecd15ff060a46c48a7d3d2ae9c6b51a4`. Extract at the root of revision `51c5c341075ce6731209604588028e25a17e5fcd`. Exact replay commands are in `runs/gwj/GWJ-038/review/joint_core/archive_recipe.md`, with per-file hashes in `GWJ047_MANIFEST.json`. For a fresh fit, use a clean extraction. The cache builder skips existing shards, and all 36 omitted shards regenerate from the included inputs.

### GWJ-048, horizon-sampled first stage and mass-sampled Fourier corrections

G19 uses the same 116 core features and 283 training parameters as G17/G18. Set the optional `fourier_sampling` key in its core configuration to `mass_scaled`. The initial core and its projected shared guard keep the single-hole horizon grid. The later Fourier fits and their guards use the mass-based widths supported by the GWJ-044 matched comparisons. Checkpoint identity includes the core configuration digest. A 28-binary reduced three-stage run passed via the ordinary training command, and unit tests verify that the new core and correction grids match G18 and G17 respectively. The full shared G19 fit is pending comparison of the running G16 and staged G17 controls.

**GWJ-040, first shared core checkpoint.** G16 stage one took 1,423.6 s on the H100. The training and shifted equation guards selected the relative-field projection (RMS ratios 0.20357 and 0.20393). The accepted checkpoint SHA-256 is `faa0847c3958772740d22bde61f28c36846f89f9a69e5c59c5967dedcc3ab2fc`. On the independent 96-binary interior and mass-ratio panel the RMS equation ratio was 0.25938. The following are forward-only TP48 measurements on the historical grid. The q=10 opposite-spin corners are training parameter anchors. Row 77 and q=4 are development cases outside the training design.

| Binary | Inner relative field L2 | Full relative field L2 | Relative bare-mass errors, heavy / light |
|---|---:|---:|---:|
| Equal mass, zero spin | 0.07186 | 0.07884 | 1.58e-4 / 1.08e-4 |
| q=4 | 0.02993 | 0.02621 | 0.00458 / 0.000430 |
| q=10, corner A | 0.06760 | 0.06635 | 0.1241 / 0.1651 |
| q=10, corner B | 0.04086 | 0.04089 | 0.0833 / 0.1714 |
| q=10, weak-spin row 77 | 0.14892 | 0.15363 | 3.97e-7 / 4.87e-6 |

Flux/source at the two extreme corners was 0.99459 and 1.01161. The core improves the extreme-spin fields over all four G15 stages, while its first-stage field error on weak-spin row 77 exceeds the learned Fourier branch's 0.02666. The per-binary proposal audit compared degree-six and degree-eight branches at fixed core size. Raising the degree lowered the training-case independent equation RMS from 0.2143 to 0.1989, but increased it from 0.2435 to 0.2861 when each case's own training proposal was omitted. Retain degree six for the G16 corrections. Field and equation audit files are under `runs/gwj/GWJ-038/review/g16s01*`.

**GWJ-038 reference resolution follow-up, opened 01:34 UTC on 11 December.** At the positive-light-spin q=10 corner the two TP60 runs use 60×60×28 (cold Anderson) and 60×60×32 (TP48-initialized secant). The measured TP24→48 light focal field change is 44.3% relative to TP48. Truncating the TP48 solution to the coarse A or B polynomial degree changes its light focal value by 0.412% or 0.465%. Cutting only its azimuthal bandwidth changes the same value by 2.97e-9. At 0.3 light target masses from the puncture, the corresponding relative shell L2 changes are 0.188%, 0.170% and 2.24e-7. The truncation diagnostic preserves the fine solution's bare masses. The re-solved coarse field has different masses and includes changes in the retained low modes.

The cold TP60 iteration reached target ADM error below 2e-13 while its field residual fluctuated around 2–5e-11. Test a separately recorded 1e-9 equation stopping tolerance at exactly 60×60×28, retaining the 2e-11 ADM condition. Start this control from the independent TP48 coefficients at code `4d797c9ad28c35d9859349115b72f25ef5ba7443` and compare its result with the strict cold TP60 field. Gate the 72×72×28 continuation on field and both bare-mass discrepancies below 1e-7 on the matched TP60 control. Keep the original reference records and their achieved tolerances. All reference fields stay on the evaluation side of the operator experiment.

The cold TP60 solve finished at 01:37 UTC in 5,403.6 s, with 61 field steps, 53 bare-mass updates, maximum equation residual 1.88e-11 and maximum target ADM discrepancy 1.17e-13. Its SHA-256 is `ea72c855ad75f4ac17b7ded7f7450912109f2c87253dc572ae6838d62036931d`. Heavy and light bare masses are 0.3348662808787054 and 0.03184063348696754. Relative to this reference, TP48 differs by 1.7604e-3 inside radius 15 and 1.6677e-3 over the full domain. Differences in the heavy and light core regions are 1.335e-4 and 9.652e-3. Heavy and light bare masses change by 2.368e-4 and 3.920e-2. At the light focus the field changes by 6.34%. Its independently integrated Green defect changes from +0.003997 on TP48 to −0.000878 on TP60. TP60's outer flux/source ratio is 0.99999987. This grid pair cannot resolve a 1e-5 field and bare-mass claim at the corner.

The fixed-case 116-feature horizon-sampled bank scores 3.985e-4 inner, 3.558e-5 full and 0.659% light bare-mass error against cold TP60. The 156-feature joint bank with degree-three angular structure scores 2.867e-4 inner, 2.397e-4 full and 1.177% light mass. The inner ranking holds across TP48 and TP60. The rankings for full-domain field and light bare mass reverse. On the same TP60 field the first three forward-only G16 stages score 0.06639, 0.08031 and 0.07996 inside radius 15, and 0.06480, 0.08267 and 0.08283 over the full domain. Both the shared-operator discrepancy and the reference-resolution limit must be addressed. Exact regional scores are under `runs/gwj/GWJ-038/review/reference_resolution/` and the fixed-case scores under `runs/gwj/GWJ-038/review/octupole_case02/`.

The separately initialized TP60×60×32 spectrum (SHA-256 `9b349d06f3d4f705367835e34cd6877ee6a8e382177f5073fe039a6aa9afdbda`) took 4,115 s, 54 Newton steps and seven bare-mass updates. It reached a 1.881e-11 equation residual and 5.60e-13 maximum target-mass error. Its differences from cold TP60×60×28 are 6.19e-12 inner and 3.69e-12 full. Each core, overlap and near-exterior difference is below 7.35e-12. Heavy/light bare masses differ by 1.14e-11/1.84e-11 relative. The first four G16 stages, the 116- and 156-feature fixed-case banks, and both Fourier corrections retain their cold-TP60 scores at the precision reported here. At this meridional resolution the combined changes in initialization, mass-update method and azimuthal bandwidth are negligible compared with TP48→60.

The matched 60×60×28 equation-tolerance control took 1,962 s. At requested field tolerance 1e-9 it achieved 4.086e-10, with maximum ADM error 1.930e-11. Against strict cold TP60 its differences were 5.38e-10 inner, 1.37e-8 full, and 5.56e-10/2.62e-11 for heavy/light bare masses. All four met the prespecified 1e-7 criterion. The authorized 72×72×28 refinement started from strict cold TP60 with field tolerance 1e-9 and ADM tolerance 2e-11.

**Independent spatial residual of the reference.** On three light-hole shells, the RMS physical Cartesian Hamiltonian defect divided by the RMS nonlinear source decreases with TP resolution. The angular quadrature uses 192 Gauss points in polar cosine and 128 azimuths. It excludes 5-degree caps at both poles, covering 99.62% of the solid angle. Doubling from 96 polar points changes the final three TP60 ratios by less than 9e-10 absolute. Field-error scores continue to use the full historical grid.

| Radius in light target-mass units | TP24 | TP48 | Cold TP60 | TP72 |
|---:|---:|---:|---:|---:|
| 0.2 | 17.166% | 0.9118% | 0.1353% | 0.02786% |
| 0.8 | 18.370% | 2.416% | 0.4415% | 0.08914% |
| 3.2 | 247.63% | 36.94% | 5.786% | 0.86783% |

The 72×72×28 refinement on strong q=10 A took 2,584 s, 17 Newton steps and nine bare-mass updates. It achieved a maximum field-equation residual of 3.571e-11 and a maximum target ADM error of 5.204e-13. The resulting heavy/light bare masses are 0.3348806379578258 and 0.03157401643623672. The binary SHA-256 is `68f5c34d46d5d18bfae1e2778c0bed29f15b72eef1a1fe9cd3bb542b17951f14`. Against TP72, strict cold TP60 differs by 3.7735e-4 inner and 3.5856e-4 full. Heavy/light core differences are 3.121e-5/2.053e-3, heavy/light overlap differences are 9.733e-5/1.057e-3, and the near-exterior difference is 3.653e-4. Heavy/light bare differences are 4.287e-5/8.444e-3. The inner, full and light-mass differences have decreased by factors 4.67, 4.65 and 4.64 since TP48→60. The reported pair differences still exceed the 1e-5 target. Resolving the target will require further meridional refinement or an independently converged local reference at the light hole.

On TP72 the ordinary forward G16 stages 1–5 have inner errors 0.06665, 0.08058, 0.08024, 0.07951 and 0.07835, and full errors 0.06513, 0.08300, 0.08316, 0.08266 and 0.08160. Their heavy/light relative mass errors go from 0.1243/0.1289 to 0.1244/0.1544. Residual-conditioned G16 stages two and three reach 0.08577/0.08443 inner. The fixed-binary 116- and 156-feature readouts give 7.322e-4/3.230e-4 and 5.531e-4/1.189e-4 inner/full, with light-mass errors of 0.1799% and 0.3425%. Adding the first C06-style correction to the 156-feature model gives 4.715e-4 inner and 4.670e-4 full on target-mass samples, compared with 7.676e-4 and 8.957e-4 on horizon-scaled samples. Reference refinement preserves the percent-level G16 discrepancy and changes comparisons among some of the more accurate fixed-binary fits. The pairwise uncertainty and complete regional scores are under `runs/gwj/GWJ-038/review/reference_resolution/` and `review/octupole_case02/` within the same run.

Cartesian autodifferentiation, independent finite differences of the reference reader, and Fourier evaluation of the cylindrical Laplacian cross-check these defect measurements. The finite spectra have small azimuthal variation in their limiting field on the separation axis. At the light focus the peak-to-peak variation divided by its azimuthal mean is 1.54e-3, 1.77e-5, 1.01e-6 and 5.45e-8 at TP24, TP48, TP60 and TP72. The observed 6.34% light focal field shift from TP48 to TP60 is much larger. The initial scripts and exact results are in `runs/gwj/GWJ-038/review/reference_resolution/offgrid_metrics.tar.gz`, local SHA-256 `b955f6cede3a3c789a7b0b332db3dd2e172ab3fcfe298821fb90234d41cf9821`. At TP72 the light focus minus its independent full-space Green prediction is +1.572e-4, compared with −8.78e-4 at strict TP60. The respective outer flux/source ratios are 1.000000042 and 0.99999987.

**Reference uncertainty across the six opened development fields.** Each entry compares two independently discretized TwoPunctures solutions on the same historical 256×256×64 quadrature. Relative differences use the finer field and its heavy/light bare masses as denominators. These measured changes provide a resolution diagnostic. A single pair does not bound the exact error.

| Open binary | Resolution pair | Inner relative L2 | Full relative L2 | Relative heavy bare difference | Relative light bare difference |
|---|---:|---:|---:|---:|---:|
| Equal, nonspinning | 32→48 | 7.71e-8 | 5.27e-8 | 1.98e-8 | 1.98e-8 |
| q=4 | 48→60 | 2.09e-7 | 2.04e-7 | 1.04e-8 | 6.29e-7 |
| q=10, weak row 77 | 32→48 | 4.96e-6 | 1.96e-6 | 1.82e-7 | 1.61e-6 |
| q=6.78075, same-sign row 8 | 32→48 | 5.90e-3 | 5.49e-3 | 1.25e-4 | 2.31e-2 |
| q=10, strong A | 60→72 | 3.77e-4 | 3.59e-4 | 4.29e-5 | 8.44e-3 |
| q=10, strong B | 48→60 | 1.72e-3 | 1.63e-3 | 2.20e-4 | 3.80e-2 |

Strong B's 60×60×24 solve continued from TP48×48×24 in 1,645 s with 39 Newton iterations and seven bare-mass updates. It reached 1.877e-11 maximum equation residual and 4.640e-13 maximum target ADM discrepancy. Its SHA-256 is `bc65407eeed1fb4797bd04ffdca4d7b6ac6d338b6533b9c1cce0264fe0ab57e0`. The light focus Green defect dropped from +3.842e-3 to −8.555e-4, with flux/source 0.99999987 at TP60. Against this reference, ordinary G16 stages 1–5 have inner errors .03957, .08200, .07777, .07543 and .07269 and full errors .03933, .08859, .08363, .08152 and .07870. Their light bare errors move from .12693 to .14038. Residual-conditioned stages two and three give .08400/.09055 and .07514/.07996 inner/full. The independent 116-feature fixed-case fit gives 3.315e-4 inner and 4.422e-6 full, with 0.742% light bare error. The 156-feature model gives 2.960e-4, 1.419e-4 and 1.163%, respectively. The finer references at both extremes preserve the large separation in accuracy between the shared G16 field and these physics-trained fixed-case controls.

One C06 Fourier correction after the frozen 156-feature bank yields 2.131e-4 inner and 1.085e-4 full error on TP60 with target-mass sampling. With single-hole horizon sampling throughout it yields 4.289e-4 inner and 5.373e-4 full. The light bare-mass discrepancy is 1.17% in both fits. The cold TP60 spectrum, TP24 and TP48 controls, three forward G16 checkpoints, validated regional score data, source/manifest and fixed-case comparisons are saved in `GWJ-041-f0458b7/tp60_cornerA_17b5bc6e672e.tar.gz` in the campaign's MareNostrum scratch directory. The local and remote SHA-256 is `17b5bc6e672e288a59062012fd34d2cd55628c3652e443d365a73426fcc3f66d`.

**GWJ-040, first shared Fourier correction.** Job 49984032 accepted the full correction from the frozen 40-channel core. The stage-two and proposal archives verified against MareNostrum SHA-256 `6a5f95418a2ce3e3f9b1ac69d19e7e613b4900dee68a7b09894a8df89719ea5a` and `b21e1527d14e397d541560c3ea4b3fdabeb87de2858e5c72124ae9bb7c9f6ba9`. On the independent interior and mass-ratio panel the stage-one/two RMS equation ratios were 0.25938/0.21367. On the 96 signed-spin boundary inputs they were 0.26587/0.19522. All 192 stage-two evaluations had finite, positive conformal factors and bare masses. Eight interior/mass-ratio inputs had negative samples of the predicted regular field.

| Binary | TP48 inner field L2 | Full field L2 | Heavy / light relative mass error | Flux / source |
|---|---:|---:|---:|---:|
| Equal mass, zero spin | 0.11185 | 0.11420 | 2.69e-5 / 0.00167 | 1.1151 |
| q=4 | 0.003608 | 0.0003873 | 0.00231 / 0.00325 | 0.99784 |
| q=10, corner A | 0.08159 | 0.08420 | 0.13368 / 0.18413 | 0.98029 |
| q=10, corner B | 0.08336 | 0.09007 | 0.10155 / 0.16985 | 0.95456 |
| q=10, weak-spin row 77 | 0.27258 | 0.29671 | 0.00207 / 0.00264 | 1.30196 |

Only q=4 improved its inner field error among these five development comparisons. On weak-spin row 77 the flux changed from a 15.5% deficit to a 30.2% excess. Compare a per-query correction from this same frozen core with the shared projection. Regional errors, table identities, point-versus-ring checks and nonlinear metrics are in `runs/gwj/GWJ-038/review/g16s02_*.json`.

**GWJ-040, second shared Fourier correction.** The H100 accepted half of this correction in 436.6 s. Stage-three checkpoint SHA-256 `804430703a2b29fd2c83b288c80ff346e6ab939555b0d141cb10fabe9ef44a51` and full proposal archive `1bf042a62a29652f21cda260ffcf4946097a3277572a57b2d743109caccaea62` match the remote files. The interior/mass-ratio and signed-spin panel RMS equation ratios reached 0.21340 and 0.19011. All five historical-grid inner field errors decreased from stage two, while the q=4 full-domain error increased from 0.0003873 to 0.001067.

| Binary | Stage-three TP48 inner / full field L2 | Heavy / light relative mass error | Flux / source |
|---|---:|---:|---:|
| Equal mass, zero spin | 0.08822 / 0.09277 | 0.001005 / 0.000163 | 1.09498 |
| q=4 | 0.003058 / 0.001067 | 0.001646 / 0.001732 | 0.99936 |
| q=10, corner A | 0.08127 / 0.08435 | 0.12634 / 0.18874 | 0.97650 |
| q=10, corner B | 0.07913 / 0.08511 | 0.09899 / 0.17797 | 0.95971 |
| q=10, weak-spin row 77 | 0.24340 / 0.26934 | 0.002829 / 0.003554 | 1.27429 |

The unprojected per-binary corrections and their shared predictions separate two sources of error. For the 30 training binaries with both absolute spins at most 0.3, the local shifted-equation RMS was 0.196 of the frozen prefix at stage two and 0.130 at stage three. The shared updates yielded 1.087 and 1.062, respectively. For the 106 with at least one absolute spin of 0.75 or greater, the corresponding local/shared ratios were 0.403/0.481 and 0.594/0.886. At stage three, 21 of 30 weak-spin training cases regressed after projection. On the independent mass-ratio panel even selecting the smaller equation norm separately for each binary over stages one and two only reduces stage-two RMS from 0.21367 to 0.2015. Regional measurements are in `runs/gwj/GWJ-038/review/g16s03_*.json`; audits of both training groups are in `runs/gwj/GWJ-038/h100_hybrid/g16s0{2,3}_audit.json`.

**GWJ-040, third shared Fourier correction.** Stage four took 907.6 s; its checksum and proposal archive matched the live job (`90366902958299407e6d07aec60687c5081e15463cfac4092cb6070408c09bbf` and `29034c86c6223d284395f7b0b420bb119bce4ce8e8ee51ba70fa922159064a75`). On the shifted quadrature, the 283 independently fitted proposals had RMS residual 0.3457 of their frozen parents. Projection into the shared head and the accepted quarter step produced 0.9877, with 122 of the 283 individual shifted residuals increasing. Since stage three the independent interior/mass-ratio panel RMS moved from 0.21340 to 0.21884, and its signed-spin counterpart from 0.19011 to 0.18856.

| Binary | Stage-four TP48 inner / full field L2 | Heavy / light relative mass error | Flux / source |
|---|---:|---:|---:|
| Equal mass, zero spin | 0.08076 / 0.08501 | 0.001426 / 0.000152 | 1.08737 |
| q=4 | 0.002592 / 0.0008393 | 0.001124 / 0.001130 | 0.99987 |
| q=10, corner A | 0.08054 / 0.08385 | 0.12496 / 0.19005 | 0.97661 |
| q=10, corner B | 0.07679 / 0.08301 | 0.09809 / 0.18135 | 0.96215 |
| q=10, weak-spin row 77 | 0.23355 / 0.25688 | 0.003100 / 0.003570 | 1.26199 |

All five development inner/full errors decreased from stage three. Against the finer q=10 A TP60 field, stage four scores 0.07923 inner and 0.08233 full, with relative heavy/light mass errors 0.12522/0.14340. This stage remains less accurate on this binary than the first-stage core. Replaying the stage-three weak-spin score from the isolated source at `7a88613` reproduced both masses, flux, and all seven field regions to an absolute tolerance of 2e-13 plus relative tolerance of 3e-12. The remaining stage continues from this accepted shared prefix.

**GWJ-040 closed, all five stages.** The H100 job completed in 1 h 17 min 19 s with exit code zero. All twelve NPZ files passed checksums on both MareNostrum and the Mac. The final prefix SHA-256 is `7fd1ce665a62b82ed6b6c3ecbadb58c44e7058c6ec4435ddeb308a92b172845a`; the standalone final checkpoint is `1ad26aa4c4fcc627568e4f36a0752884902417fc777953153a8e333611a05cc0`. Reloading the two checkpoints reproduced identical arrays and training history. A fresh process at the pinned replay revision reproduced the full historical weak-spin evaluation including flux and masses.

| Binary | Final TP48 inner / full field L2 | Heavy / light relative mass error | Flux / source |
|---|---:|---:|---:|
| Equal mass, zero spin | 0.07407 / 0.07766 | 0.001694 / 0.000103 | 1.08011 |
| q=4 | 0.002046 / 0.0003933 | 0.000510 / 0.000459 | 1.00028 |
| q=10, corner A | 0.07938 / 0.08280 | 0.12421 / 0.19142 | 0.97779 |
| q=10, corner B | 0.07404 / 0.08020 | 0.09739 / 0.18539 | 0.96557 |
| q=10, weak-spin row 77 | 0.21587 / 0.23766 | 0.003679 / 0.003401 | 1.24320 |

The final Fourier stage took 1,537.2 s. Its independently fitted local proposals reduced the shifted RMS residual to 0.2887 of its starting value. The shared quarter step reached 0.9931, with 134 of the 283 case residuals increasing. The interior/mass-ratio panel finished at RMS/worst 0.22490/0.65223 and the signed-spin panel at 0.18668/0.34252. The two independently converged q=10 A TP60 fields both give 0.07807 inner field error, 0.08127 full-domain and 0.14472 light-mass error. The first core prefix is more accurate on both strong-spin anchors and weak-spin row 77. The fifth prefix is most accurate at q=4 in inner field L2. None of the five prefixes qualifies for a held-out acceptance test. Keep the authenticated G16 proposals and prefixes as controls for the 116-channel, mass-adaptive G17 run and the shared correction branch experiments.

Retrieve the 151-file evaluation archive at `GWJ-040-500482d/g16_evaluations_b5e7e962a2f1.tar.gz` in the campaign scratch directory. Its local and remote SHA-256 is `b5e7e962a2f14fc31e53a1e5d323bacfd8bc84acdc2aa054602f6128c2348fcf`. All five scored stage checkpoints, archived proposals and final model remain in `GWJ-040-500482d/job-49984032/output/` alongside their manifest. The evaluation archive contains the PN tables, open reference fields and metadata, regional and equation scores, forward replay and score scripts.

### GWJ-040Q and GWJ-040R, per-query and shared corrections from the frozen G16 core

GWJ-040Q repeated the first two ordinary Fourier fits for one input at a time, using the shared G16 stage-one core and freezing every accepted correction. The signed spins, target masses, seeds, collocation and nonlinear guards match G16. At the q=10 strong-spin training anchor (row 24), the first local fit reproduced the H100 proposal's two equation norms within 5e-12. The local timings were 15–16 s for the first correction and 21 s for the second with two controls running concurrently. The following are volume-weighted relative errors on the historical grid.

| Case and reference | Inner field, core → one → two local corrections | Full field, same stages | Final heavy / light relative mass error | Final flux/source |
|---|---|---|---|---:|
| q=10, weak-spin development row 77, TP48 | 0.14892 → 0.0007494 → 0.0001265 | 0.15363 → 0.0006650 → 0.0001017 | 2.39e-6 / 9.21e-6 | 0.99997 |
| q=10, strong-spin A, TP48 | 0.06760 → 0.08198 → 0.08131 | 0.06635 → 0.08466 → 0.08492 | 0.11854 / 0.19351 | 0.97179 |
| q=10, strong-spin A, cold TP60×60×28 | 0.06639 → 0.08070 → 0.07997 | 0.06480 → 0.08313 → 0.08339 | 0.11881 / 0.14673 | 0.97179 |

The original shared G16 stage two gives 0.27258 inner error on weak77 and 0.08159 on strong A. The weak case loses accuracy when the local correction is projected into the branch. At strong A the dedicated fit also worsens field error while reducing the equation norm. Finer TP resolution materially changes the light bare mass and retains the stage ordering.

GWJ-040R adds 32 principal components of the frozen core's Cartesian Hamiltonian defect at 60 points to the original 84 Legendre parameter features. There are six radii in units of each component's target mass and five directions per radius. An analytic core Laplacian and a Cartesian Bowen–York tensor supply the defect. The input-dependent readout uses a saved interpolation of the two PN momenta, trained on the same 283 binary inputs. The physics guard and all equation-panel scores use the original NRPyPN momenta. A five-fold conditional comparison held the core fixed and learned each projection using only the retained Fourier proposals. RMS correction-field discrepancy normalized by each proposed total field fell from 0.05479 to 0.02441. Appending 32 components from core field values alone gave 0.05757. Independent Cartesian implementations on eight inputs agreed within 2.2e-14 relative in the residual probes.

The true 283-case train and shifted nonlinear guards accepted the full readout (ratios relative to the frozen core 0.34392 / 0.33211). Its first fitted shared correction took 84.3 s locally including both guards. Fresh-process forward TP48 inner/full errors are 0.0001492/0.0001755 at equal mass, 0.001850/0.001908 at q=4, 0.08678/0.08994 and 0.08536/0.09203 at the two strong-spin q=10 corners, and 0.006790/0.005353 at weak77. The cold TP60×60×28 comparison gives 0.08549/0.08842 at strong A. Relative heavy/light mass errors at weak77 are 0.000342/0.000266. Independent equation ratio RMS/worst are 0.11671/0.26832 on the interior and mass-ratio panel and 0.14617/0.28770 on the four signed-spin faces. All 192 audited conformal factors and mass pairs were positive. One spin-face regular field had negative samples.

The 69-file reproduction archive is in the existing MareNostrum campaign scratch directory as `GWJ-041-f0458b7/g16_query_ca9087b58ebe.tar.gz`, verified SHA-256 `ca9087b58ebe9e5248450e0d52c39dc742f23d7a9ab10f74db2f06f86c810441`. Extract at revision `3a29fb0f4c6a8834042bf41cd1fc78f80c687a25`. The archive includes per-region errors, source, both query correction chains, the 283-case proposals, the complete forward checkpoint `31d70bd37504bd63a12bc807acb2199720dcada2a0f341f7c114496ec706230a`, the PN tables, the development reference binaries and replay commands under `runs/gwj/GWJ-038/review/g16_query/replay.md`.

**Continuation opened.** Train a new Fourier readout from the actual sensed field and its predicted bare masses at all 283 binaries. Freeze the accepted core and first Fourier arrays and retain the 116 parameter features for this controlled correction. The continuation checkpoint `0982fc1f6bf1e19a0b11610da94123d6fbc9ba7e048454c0e494d88d654066e8` preserves the exact accepted weight arrays. The first local node's equation norm went from 0.24608 to 0.13343. Project and score after all proposals are complete.

**Production replay and G17 comparison.** The trainer, ordinary field evaluator and independent scoring paths at `727113f` reproduced the G16 shared stage-two result from the original H100 proposals in a fresh JAX float64 fit. The training/shifted RMS ratios were 0.3439235152/0.3321133393. Weak77 inner/full field errors differed from the accepted checkpoint by 2.30e-11/1.14e-13 and the TP60 strong A results by 1.26e-11/1.56e-15. On the accepted checkpoint, warm CPU prediction of all 4,194,304 historical field values and the two bare masses took 0.619 s at weak77 and 0.602 s at strong A, including the 60 defect probes, branch contraction and host output. Twelve focused tests passed. Eight actual stage-three node baselines reproduced independent evaluations of the accepted sensed field on both nonlinear grids within 5e-12 absolute. Reproduction and continuation commands are in [the residual-branch guide](solvers/pn_residual_sensor.md).

An independent replay of the accepted G16 sensor checkpoint at `727113f` verified the original core arrays byte for byte and found zero shared binary inputs between training and either 96-case development panel. Cartesian autodifferentiation of the core and a separate Bowen–York calculation reproduced all 60 sampled defects within 3.84e-14 relative on four binaries. The largest held-out differences between the saved momentum predictor and NRPyPN were 9.07e-6 for the tangential and 9.68e-4 for the radial component. Substituting the original momenta changed a binary’s defect vector by at most 6.43e-6 relative. Three actual stage-three proposals rejected a different parent hash. Their starting equation norms, focal field values and bare masses reproduced the saved parent to 2.18e-12, 7.60e-13 and 3.63e-13 absolute, respectively.

One additional open transfer test uses spin-face row 8, selected from its parameter coordinates before obtaining its field. At D/M=10 it has q=6.7807486023, light spin −0.9 and heavy spin −0.4802271227. Its binary input is absent from training. The independent reference sequence is a cold 32×32×16 solve followed by 48×48×24 from the authenticated coarse spectrum, both with 2e-11 equation and target-ADM tolerances. The reserved pair stays sealed.

The independent cold TP32 solve took 337 s and the TP48 continuation 950 s. They have SHA-256 `5e0c8441b427b842a3d13ce286f24b9f77dae7f8ddd6d1d693d41e7ed1b02ba8` and `61af6316008a383189881e7516527d922bf4a35f457744bf9390dcb0c10be43d`. Relative TP32→48 differences are 0.005897 inner, 0.005490 full, 0.001457 heavy core, 0.010276 light core, 0.002601/0.008559 heavy/light overlaps and 0.005654 near exterior. Heavy/light bare masses differ by 0.0001249/0.02313. These grid differences preclude certification of the 1e-5 target here. They are substantially smaller than the operator's field and light-mass discrepancies.

| Forward stage on open same-sign row 8 | TP48 inner | TP48 full | Relative heavy / light bare error | Flux/source |
|---|---:|---:|---:|---:|
| G16 core | 0.09332 | 0.08975 | 0.01558 / 0.31456 | 1.00522 |
| G16 S2 | 0.20991 | 0.22235 | 0.02144 / 0.29339 | 0.84707 |
| G16 S3 | 0.18426 | 0.19327 | 0.01569 / 0.29744 | 0.87625 |
| G16 S4 | 0.17084 | 0.17883 | 0.01222 / 0.29959 | 0.88989 |
| G16 S5 | 0.15709 | 0.16463 | 0.00973 / 0.29865 | 0.90406 |
| G16 residual-sensed S2 | 0.23983 | 0.24994 | 0.00168 / 0.33660 | 0.78525 |

The independent TP32 comparison retains the same G16 field ranking, with inner error 0.08802 on the core and 0.15218 at S5. The equal-mass zero-spin anchor has TP32→48 differences of 7.71e-8 inner, 5.27e-8 full and 1.98e-8 in each bare mass. Region-by-region and prefix-by-prefix scores are under `runs/gwj/GWJ-038/review/reference_resolution/`. A separate TP60×60×24 continuation on strong opposite-spin corner B keeps TP48's azimuthal resolution fixed.

Run the G16 per-query two-stage control on open spin-face row 8 before fitting a parameter head. From the same shared G16 core, the TP48 inner errors are 0.09332, 0.22081 and 0.18751. Full-domain errors are 0.08975, 0.23033 and 0.19208. The two query corrections took 10.1 and 15.0 s. Their shifted equation norms fell from 0.40882 to 0.22491 and from 0.25185 to 0.17691. The light bare-mass errors rose from 0.3146 to 0.3514 and 0.3758. The flux/source ratios were 1.0052, 0.8174 and 0.8682. The shared polynomial and residual-conditioned first Fourier corrections yield inner errors of 0.20991 and 0.23983, respectively. The field deterioration on this unseen strong-spin binary already occurs in the dedicated spatial fit. The TP32–48 resolution change limits these figures. Raw checks and query checkpoints are under `runs/gwj/GWJ-038/review/g16_query/openface8/`.

The G17 bootstrap uses the same branch design with G17's 116-channel core. A single worker waits for verified SHA-256 receipts for the G17 stage-one and stage-two checkpoint/proposal pairs, then checks that the accepted G17 core is the actual parent of the Fourier proposals. It uses G17's target-mass-scaled three-patch grids for the full shared guard. The resulting operator is scored on the two existing 96-case development panels, five TP48 fields, and the q=4 and q=10 A TP60 references.

The G17 residual-conditioned stage-two fit used all 283 proposals from the remotely verified G17 core. It accepted the full update, giving .56970/.56789 train/shifted relative equation RMS. The ordinary and residual-conditioned parameter heads respectively give .24619/.15226 on the mass-ratio/interior panel and .26336/.16255 on spin faces. At TP48, conditioning improves the equal-mass inner error from .03397 to .000085, q=4 from .002624 to .001397, and weak-spin q=10 from .03953 to .002455. It worsens the strong A and B inner errors from .01345 to .02069 and from .003762 to .01912. At the previously unseen high-spin face, the G17 core itself gives .05356 inner and the sensed stage two gives .18257. Sensed strong A reaches .01955/.02068 inner/full at TP72 and strong B .01756/.01916 at TP60. The checkpoint SHA-256 is `991a4eb32618c323db8ee2cb06e6e2ab3b1625c8f4ed7b7aa1437daaa51fb54e`. A more accurate core with the same shared Fourier readout still has distinct weak- and strong-spin behavior.

With a new binary on each of 32 timed CPU calls and the checkpoint resident, median warm times for the field and both masses at 1, 128 and 4,096 ordinary points were 1.81, 3.13 and 15.58 ms. A stage-three single-query fit from the same shared sensed prefix reduced weak77 TP48 inner/full errors to 1.258e-4/9.978e-5 and both relative mass errors to 2.39e-6/9.21e-6. The actual G16 stage-three strong A proposal gives 0.08086/0.08494 at TP48 and 0.07953/0.08341 at cold TP60. Both remain worse than the first core field. The shared stage-three scores still require projection of all 283 proposals.

The source, versioned continuation parent, independently rebuilt checkpoint, timing data, and first 64 stage-three proposals are archived in MareNostrum campaign scratch at `GWJ-041-f0458b7/gwj040r_resume64_923de98e2af6.tar.gz`, verified SHA-256 `923de98e2af6ac3b82186e083d003b0f1aabbb11cc2190567e6c42b76db0f369`. Extract into the checkout at `727113f` and use the continuation command from the guide with `run=runs/gwj/GWJ-038/sensor_continuation`. An interrupted-and-retried training fixture verifies that finished node hashes are preserved and that duplicate writers to the same output directory cannot modify an active fit.

**GWJ-040R, refreshed third-stage features.** Compare the original frozen-core defect features with 32 components of the actual second-stage defect at the same 60 physical points. Keep the 84 polynomial features, all 283 per-binary Fourier proposals, the frozen first two stages, the per-binary field normalization, the ridge and both nonlinear acceptance grids fixed. Update the second-stage field and both focus-derived bare masses inside the source when evaluating the new features. Recompute both sets of principal components inside each training fold of the conditional five-fold comparison. Score the saved forward operators on both independent equation panels and the open TwoPunctures fields.

Check the Cartesian Hessian against the analytic native-coordinate Fourier derivatives and independently assemble the Cartesian Bowen–York source. Across 17 selected binary entries, the maximum relative discrepancies are 9.89e-10 for the Fourier Laplacian and 2.10e-9 for the complete refreshed defect. With four actual third-stage proposals, evaluating the frozen second-stage branch and the new third-stage branch separately reproduces the saved starting and final equation norms on both grids within 7.62e-12 relative. These checks establish the derivative and prefix contracts. Field accuracy still requires a complete fit.

The first 128 authenticated third-stage proposals, the stage-two checkpoint, and replay code for the matched comparison are archived as `GWJ-041-f0458b7/gwj040r_resume128_8c80c9d0cf42.tar.gz` in MareNostrum campaign scratch. Local and remote SHA-256 is `8c80c9d0cf42ea3b278351567fd61d6a689ed8ebdc1b516bffce2c5b43f31987`. Production continuation uses revision `55e181c`.

**Completed G16 third stage.** All 283 individually fitted corrections reduced the nonlinear equation on both grids. Their relative RMS norms were .56109/.55258 on the train/shifted grids. The sum of local fitting times was 3,497 s on this Mac during concurrent experiments. Both shared models accepted a unit step. The train/shifted guard was .66900/.66477 with the original frozen-core sensors and .59934/.59039 after refreshing the same sensors on stage two. The respective five-fold conditional correction-field RMS values were .02469 and .01802. Fold-local calibration and independently evaluated prefix mappings passed review.

| Shared G16 S3 | Frozen sensors | Refreshed sensors |
| --- | ---: | ---: |
| Mass-ratio/interior panel, equation RMS | .08826 | .08421 |
| Spin-face panel, equation RMS | .12709 | .10928 |
| Equal-mass anchor, TP48 inner | .0002225 | .00002527 |
| q=4 development case, TP48 inner | .0006838 | .001560 |
| Weak q=10 development row 77, TP48 inner | .007003 | .01448 |
| Strong q=10 A, TP48 inner | .08548 | .08295 |
| Strong q=10 B, TP48 inner | .07649 | .07666 |
| Open strong-spin row 8, TP48 inner | .19092 | .20319 |

At corner A the TP72 inner/full errors were .08443/.08886 for the original sensors and .08191/.08603 for refreshed sensors, and the light bare-mass errors were .1612 and .1569. The real field comparison favors refreshing on only two of six TP48 inputs. Keep the original branch as the control and prioritize improving the frozen spatial field. Frozen and refreshed S3 checkpoint SHA-256s are `ca0a71e0ba84106d18753bd31bd8b8aeea2883f3bdb68bafc92dc8b6e035383c` and `bd02ee31ea25f11d9dc6a2af6a86068c77f3f92a1fbc906f59b3053e9f212cdc`. The 428-file archive at `GWJ-041-f0458b7/gwj040r_s3_g22s1_ba07036bf080.tar.gz` on MareNostrum includes all 283 proposals, both S3 forward operators, full regional scores, the comparison scripts, and the standalone G22 first-stage result. The local and remote archive SHA-256 is `ba07036bf08073f2b26631071154af54d6bde4e1847d6f65c5754639d744b1e8`.

### GWJ-049, field weighting in the shared Fourier correction

Freeze the verified G16 stage-one core and the 283 physics-trained local Fourier proposals for stage two. Vary only the weights when fitting their Legendre parameter readout. Use 63 common physical field probes including both foci. One fit normalizes each binary by the norm of its proposed total field and another by its Fourier update alone. Both pass the full nonlinear training and shifted guards at unit scale. All TwoPunctures measurements below are forward-only inner relative L2 on the historical grid at TP48. The two q=10 extreme corners and the equal-mass case are training parameter anchors. The q=4 binary and weak-spin q=10 binary (row 77) are development queries outside the training design.

| Fourier projection | Independent 96-case equation RMS | Equal mass | q=4 | q=10 A | q=10 B | Weak q=10 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen core alone | .25938 | .07186 | .02993 | .06760 | .04086 | .14892 |
| Original uniform | .21367 | .11185 | .003608 | .08159 | .08336 | .27258 |
| Total-field relative | .16157 | .000691 | .002540 | .09382 | .08857 | .02163 |
| Update relative | .17677 | .000155 | .005055 | .08475 | .08046 | .02034 |

The total-field fit has full-domain errors of .000702, .002186, .09714, .09496 and .02179 in the same order. Its weak-spin bare-mass errors are 6.96e-4 and 5.47e-5 and its flux/source ratio is 1.02155. The original shared stage had flux/source of 1.302 there. A cold spatial core fitted independently at row 77 gave .15076 inner and .15578 full, close to the shared core's .14892 and .15363. The deterioration at the following shared correction has a distinct cause. On q=10 A the independently fitted first Fourier correction also worsens the field against the now authenticated TP60 reference.

G20 implements total-field weighting as an optional schema-8 training setting at revision `3b55898`. Over the 283 original proposals its trained readout agrees with the independent control within 1.05e-14 relative Frobenius norm. The field-space projection check agreed to 7.64e-13 maximum absolute difference. A 28-binary reduced run trained and serialized two Fourier corrections from an existing core through the ordinary CLI. Eleven focused float64 tests passed. The original G16 and staged G17 runs use their original weighting. A separate cold G16 projection experiment used mass-scaled physical probes in the two cores and exterior. The scalar reweighting gave .15150 on weak row 77. The two fits minimizing the full spatial field metric, with and without exact parameter anchors, both failed the nonlinear shared acceptance check and returned zero updates.

### GWJ-050, equation-trained shared Fourier subspace and two optional corrections

Construct 32 linear combinations of the same 283 G16 stage-two proposals with a snapshot decomposition using physical field, weighted Laplacian, weighted Robin and focal values. They retain 99.983% of the normalized snapshot metric. Fit the 84 parameter features directly to the coupled nonlinear equation and Robin condition over all 283 training binaries. Freeze the G16 core, propagate the two focal fields through the bare-mass relation, and normalize each binary by its frozen-parent equation norm. Sample 96 heavy, 96 light and 144 exterior meridians, eight stratified azimuths, and a separate shifted grid. The local preparation took 18.5 s. Two accepted joint Gauss–Newton updates brought the sampled train/shifted RMS ratios to .4111/.4198. The full original guards accepted the unit step at .4229/.4093. The elapsed fit and full guard together took 82.5 s locally.

The forward checkpoint SHA-256 is `d8cfbc7870f7bf4aac07267ef989f8f7d236daa423e76307391e5c932c641465`. On the independent 96-binary panel its equation RMS was .16679. TP48 inner/full errors were .01059/.01089 at q=1, .001637/.0002703 at q=4, .08674/.08842 and .09476/.10350 at the two extreme q=10 corners and .06631/.07398 at weak row 77. The last case has bare mass errors .001081 and 2.38e-5. The lower sampled equation norm alone does not select the most accurate forward operator.

Test two optional 32-coefficient Newton corrections from this frozen forward result using only the local query's equation and the same independent shifted acceptance rule. At weak row 77 the inner/full errors moved to .013505/.008118 after one and .013505/.008116 after two. At q=4 the final errors were .000463/.000434, and at strong corner A .08028/.08204. Each warm 32-dimensional solve took 4.5–6.4 ms after preparation. Forming both query grids and performing both corrections together took 0.061–0.148 s after the first input, which took 7.20 s including JAX compilation. These times use prepared PN momenta and exclude reconstructing the historical evaluation grid and scoring TwoPunctures. The small solves establish a runtime opportunity. Their achieved accuracy falls short of the wide-family target.

The GWJ-049/050 bundle is `GWJ-041-f0458b7/gwj049_050_5df34bc59ed0.tar.gz` in the MareNostrum campaign scratch. Its remote SHA-256 is `5df34bc59ed028211567a5df5e67ed1b27b207781a2171befc21f249bd2984dd`. The manifest authenticates 125 files including the physics proposals, forward heads, query weights, source, open reference data and regional scores. The two sampled equation caches can be regenerated with the included preparation script.

**Independent equation and timing audit.** Across both sampled grids, three binaries and optional correction steps zero and two, the reduced residual agrees with the full NumPy Fourier derivatives and Cartesian Bowen–York source to 2.43e-8 relative. Differentiating the two ADM identities independently reproduces the mass Jacobian within 5.3e-16 relative. A centered difference reproduces the residual directional derivative within 1.88e-10 relative. The weighted head at `3b55898` agrees with its independent GWJ-049 fit to 1.05e-14 relative. The saved small head and rank-32 vectors reconstruct the complete GWJ-050 head exactly. q=4 and weak-spin row 77 are development inputs outside the training set. The three remaining scored inputs are training parameter anchors with independent TwoPunctures fields.

**NRPyPN input cost and the 411-binary extension.** The 4.5–6.4 ms measurement above covers one correction with prepared grids and momenta. With the historical NRPyPN evaluator, supplying fresh momenta for eight binaries took 1.05–1.35 s per binary after 2.09 s of symbolic setup. Revision `422f450` compiles the pinned symbolic expressions on request. On this Mac setup took 6.53 s. All 283 training momenta then took 11.8 ms together. Across eight repeats over 475 binaries the median was 49.4 microseconds per binary. Relative discrepancies in tangential and radial momenta were at most 5.77e-16 and 6.66e-15 across the 283 training, 96 mass-ratio/interior and 96 spin-face cases. Six further controls varying separation and in-plane spins agreed within 2.23e-16 and 5.11e-15. The new 411-row table reused all 283 original inputs and momenta bit-for-bit, and its additional 128 inputs give maximum relative discrepancies of 4.51e-16 and 3.55e-15 against a fresh upstream substitution. A repeated compiled run reproduced the whole table byte-for-byte. The independent review, table hashes, timing and replay inputs are archived as `GWJ-041-f0458b7/gwj050_pn_review_327f1631ed0c.tar.gz`. Local and remote SHA-256 is `327f1631ed0c1dd39734b9b943233080ab4d84a4bd53b5c1841b3d26fe806473`.

### GWJ-051, how many parameter inputs support the shared readout?

Keep the rank-84, total-degree-six branch and the authenticated G16 per-binary physics proposals fixed. For each of 16 repeats, omit four interior binaries from each of eight octants in log q and the two signed spins. Keep all 27 parameter anchors, then draw nested subsets from the remaining interior binaries. Seed 150952. Evaluate the predicted core against the omitted cold spatial readout using that binary's own mass-scaled trunk. Evaluate the first Fourier correction relative to its proposed total field, conditional on the original frozen shared G16 core. The table pools the 32 omitted cases per repeat at 63 spatial probes. It measures branch approximation to physics-trained local fields, separately from the TwoPunctures field error.

| Binaries used for the parameter fit | Cold core RMS discrepancy | First Fourier RMS discrepancy | Fourier RMS in the low-spin subset |
|---:|---:|---:|---:|
| 112 | .2425 | .1073 | .1933 |
| 144 | .1560 | .0708 | .1236 |
| 208 | .0926 | .0473 | .0681 |
| 251 | .0764 | .0399 | .0620 |

Extra inputs continue to help between 208 and 251, and the low-spin errors are larger. The experiment does not establish a sufficient training count for 1e-5 field accuracy. Candidate G21 keeps the original 283 rows and adds 16 independent stratified points on each of the six faces and 32 cases with both signed spins inside ±0.3. All 128 are disjoint from the 283 training parameters, the two 96-case validation panels and the six evaluation inputs. The 411-row table from direct NRPyPN substitutions has SHA-256 `a5c2f63dbf29c18ac90a8eaaa03b3eef2ecbf49854c6380a65b8fd28c3a8fae9`. Revision `98477f0` adds the design and verifies the physics and exact original momenta before importing the 283 independent cold fits. The restart archive SHA-256 is `4e620c2f6e425ee17584a8f79e756c34ada7ff3248a03cbeb348491cfd87c840`. The local G21 core campaign starts at binary 284 with its own 40-feature spatial solve. Evaluate the resulting shared field on the open TwoPunctures grids and both independent equation panels. Compare the original 283, two same-count resamplings of the enlarged design, and all 411 at the same core and parameter bandwidth. Investigate parameter density and spatial accuracy separately using the G17 116-feature control.

**GWJ-051, enlarged training design.** G21 fitted all 128 new cold proposals, retaining the original 283 readouts bit-for-bit. The additional proposals took 574 s on this Mac under concurrent load. Including projection, shared guards and checkpointing, the incremental time was 907 s. These times exclude the original H100 fits. The accepted stage-one checkpoint SHA-256 is `5a22193b33f8011a4bb2679a0dafaa498bcf390255a86889d0128816e0919500`. The relative-field projection passed at unit amplitude on the original and shifted equation grids. The independent 96-case equation RMS fell from .25938 to .24276 on the mass-ratio/interior panel and from .26587 to .20192 on the signed-spin faces.

| Development binary and reference | Original 283, inner / full relative field L2 | Expanded 411, inner / full relative field L2 | Expanded heavy / light relative bare-mass error | Expanded flux/source |
|---|---:|---:|---:|---:|
| Equal mass, zero spin, TP48 | .07186 / .07884 | .07246 / .07943 | .000314 / .000196 | .92043 |
| q=4, TP60 | .02993 / .02621 | .03112 / .02756 | .00648 / .00275 | .97936 |
| q=10 A, TP60 | .06639 / .06480 | .07268 / .07124 | .1330 / .1703 | .99232 |
| q=10 B, TP48 | .04086 / .04089 | .05268 / .05237 | .1141 / .2053 | 1.01961 |
| q=10 weak-spin row 77, TP48 | .14892 / .15363 | .15722 / .16302 | .000623 / .000208 | .83620 |

Sixteen further stratified half-splits each withheld 64 of the new inputs. At 63 spatial probes, RMS discrepancy from their independently equation-fitted cold fields was .11295 using the original 283 binaries, .10295 after replacing 64 original interior cases with 64 new cases, and .09801 after retaining all originals and adding the same 64 cases. The denser design improves this measure of parameter interpolation. All five development TwoPunctures field errors increased with the full 411-case fit at fixed spatial and parameter bandwidth. Retain the 283-case spatial and multistage comparisons as the active controls. Detailed scores including both cores, both overlaps and the near exterior are under `runs/gwj/GWJ-038/review/parameter_counts/official_*.json`.

The full-design ablation kept the same 27 anchors in each arm, replayed the original accepted core and evaluated each candidate on its own training and shifted nonlinear guards. The original 283, balanced 283 (all 128 new inputs and 128 original interiors), randomly resampled 283 and complete 411 designs yielded mass-ratio/interior panel RMS .25938, .25060, .26259 and .24276. The signed-spin-face RMS values were .26587, .18945, .21748 and .20192. On weak row 77, the corresponding TP48 inner errors were .14892, .16021, .14559 and .15722. For q=4, TP60 inner errors were .02993, .03423, .03077 and .03112. The balanced design had the best signed-face residual and the largest weak-spin field error among these four arms. Independent refitting of all 411 reproduced the official five inner field errors to within 7e-15 absolute.

### GWJ-052, radial support of the first stage

At three open development binaries, fit the 116-feature G18 core from zero on its single-puncture horizon-scaled three-patch grid. Keep the nonlinear Hamiltonian equation, shifted grid, Robin loss, ADM closure and 50-update budget fixed. Compare two additions of four smooth monopoles. One centers all four at the binary midpoint with widths .1, .25, .5 and 1 times the separation. The other adds widths of 5 and 9 times each hole's target mass, centered on that puncture. Each 120-feature fit uses that binary's equation alone. Cartesian autodifferentiation checks the added field, Laplacian and Robin profiles at both regular and axial points. After fitting, score the saved weights against independent TwoPunctures fields on the historical 256 × 256 × 64 grid.

| Case | 116-feature core, inner / full | Four midpoint profiles, inner / full | Four puncture profiles, inner / full | Fit time, midpoint / puncture |
|---|---:|---:|---:|---:|
| q=10 weak-spin row 77, TP48 | .10186 / .10216 | .06392 / .05972 | .007871 / .002084 | 18.4 / 88.6 s |
| q=4, TP60 | .003069 / .002621 | .001259 / .0001492 | .002221 / .002240 | 10.5 / 10.2 s |
| q=10 A, TP60 | .0003985 / .00003558 | .0002812 / .00004567 | .0006840 / .0007623 | 30.8 / 28.4 s |

At weak row 77, changing only the G17 mass-scaled grid to the G18 horizon-scaled grid changes inner L2 by 1.2e-7 absolute. Adding four long per-hole profiles brings flux/source from .89729 to 1.00222 and heavy/light bare-mass errors to 4.21e-6/7.91e-5. At the extreme-spin corner the same profiles increase both field errors. Baseline, midpoint and per-hole light bare-mass errors there are .00659, .00689 and .00709 against TP60. The weak-spin improvement depends on radial representation as well as sampling.

A separate 148-component fit combines the 116 G18 core functions with the 32 GWJ-050 Fourier shapes learned from G16's equation-trained proposals. Both sets of amplitudes start at zero and are optimized jointly for each binary. The Fourier bank includes the strong-corner parameter anchor in its training design, while q=4 and weak row 77 were excluded. Weak row 77 achieved inner/full .009457/.014454 in 21.1 s. At q=4, the result was .0001807/.0002980 in 166.8 s. At corner A it was .001505/.001719 in 42.6 s. The three cases took 2, 50 and 15 accepted updates respectively. These are individual-binary spatial diagnostics. Timing includes JAX preparation under concurrent load. None of these enrichments improves all three cases, so the cluster comparison keeps its original controls. Checkpoints, regional scores and code are under `runs/gwj/GWJ-038/review/orbital_profiles/` and `runs/gwj/GWJ-038/review/joint_spatial/`.

**Independent replay.** A reviewer reconstructed all nine saved fields using Cartesian solid harmonics and the NumPy C06 evaluator. Across all 4,194,304 historical points, seven regional scores agreed within 1.67e-12 and both relative bare-mass errors within 9.57e-15. Independent full-azimuth equation and Robin residuals agreed within 5.99e-13 relative on both horizon grids. The weak-spin midpoint fit stopped after two accepted steps and its per-hole counterpart after 38. Both strong-corner fits took 14. The two four-feature variants change the centers and widths together. The measured comparisons establish the quality of each complete choice at its actual elapsed time.

The local GWJ-051/052 replay bundle is `runs/gwj/GWJ-038/gwj051_052_c6e3d28658c8.tar.gz`, SHA-256 `c6e3d28658c85c078f45e771d24d1ea43d0c857f53b8964a4973626e53cace0b`. Its 144 payloads include the five development references, numerical proposals, scripts, saved fields, independent review and individual region scores. All member digests were checked after writing. Extract at revision `6ee9f58` and follow `runs/gwj/GWJ-038/review/parameter_counts/replay.md`.

**Repository validation.** At revision `718318d`, the complete suite in a clean checkout returned 350 passes and four failures in 810 s. Two C solver build fixtures use absent historical application paths. The NRPy provenance fixture requires an upstream release file missing in the clean checkout. Both conditions also occur at the pre-experiment revision. The SSBroyden checksum test counted bytecode generated during the suite and passed on an isolated replay with the bytecode cache outside the source tree. The focused Fourier weighting and parameter-design checks passed (11 and eight tests respectively).

### GWJ-053, can the equation select or recombine the saved stages?

Select a G16 prefix independently at each input by the smallest combined Hamiltonian and Robin norm on the offset native audit grid. Among 96 mass-ratio/interior queries the selected counts at stages one through five were 15, 30, 13, 11 and 27. The panel RMS fell from .22490 at stage five to .19251. Among the 96 signed-spin-face queries the counts were 5, 13, 9, 1 and 68, and RMS fell from .18668 to .17950. For the five opened TwoPunctures fields, ordered equal, q=4, strong A/B and weak row 77, minimum residual selects stages 1, 4, 5, 5 and 1. Minimum inner field error selects 1, 5, 1, 1 and 1. At both strong corners the PDE criterion selects the fifth stage despite the more accurate core-only field. Selecting the flux/source ratio closest to one gives 1, 4, 1, 1 and 1 on these five development queries.

Test two small equation-only corrections using the learned stage fields themselves as directions. Start at the frozen five-stage G16 prediction. In the first arm vary five amplitudes, one for each stage. In the second, allow the cold core's heavy/light monopoles and quadrupoles to vary separately and include the two learned-branch Fourier outputs and the residual-conditioned second-stage output. This gives eleven directions in all. Recompute both bare masses from the combined focal fields for every trial. Use identical train and shifted samples of the G18 horizon-scaled three-patch grid, the nonlinear Hamiltonian and outer Robin objective, and at most two damped Gauss–Newton updates. Save amplitudes before opening reference fields for scoring. These are optional per-query updates. A fixed shared predictor of the amplitudes would require a separate fit and forward-only validation.

Both amplitude arms completed two trial updates from exactly the same G16 field. Inner/full errors after the five-direction fit were .06841/.05638 at weak row 77, .001870/.00008087 at q=4 and .07548/.07892 at corner A. With eleven directions they were .01517/.01403, .001300/.001475 and .07414/.07769. The larger fit gave .00003846/.000007713 for equal mass and zero spin. On the newly opened same-sign q=6.78075 binary, G16 stage five gave .1571/.1646, and the eleven-direction fit increased this to .2028/.2134 even as the independent equation norm relative to zero fell from .22159 to .14419. The validation binary's TP32→48 inner discrepancy was .00590. On warm queries, preparing both three-patch systems took .32–.37 s, and two updates took .011–.026 s with prepared PN inputs. Each historical-grid score also checks individual points, both masses, all seven regions and flux/source after reloading the amplitudes. A small combination of existing stage fields cannot recover the missing high-spin spatial accuracy in this experiment.

### GWJ-054, a shared single-puncture spin field as the binary starting field

Train one reusable, dimensionless isolated spin field with a radial tanh bank and even angular degrees zero through eight. The field has exact spin-reversal and Kelvin symmetries. At each of 25 spin magnitudes fit the isolated nonlinear Hamiltonian equation with the puncture-end target ADM mass. The spin parameter branch interpolates the resulting amplitudes. Use the corresponding hole's own mass, spin magnitude and spin axis to evaluate the same learned field at both punctures. Signed spins, orbital momenta and all cross terms enter the subsequent binary residual. Compare direct superposition with the constant companion background approximation and score both before fitting binary corrections. The auxiliary isolated solve and its independent spin checks use equation data only. All binary corrections retain the full 3D equation and outer Robin condition. [Single spinning Bowen–York source](https://pure.mpg.de/rest/items/item_2086819_1/component/file_2086818/content#page=9). [Inversion symmetry](https://arxiv.org/pdf/0805.4192#page=5).

The auxiliary radial chart uses unit bare mass and inversion radius one half. For unit target mass the corresponding bare mass fraction is b = 1/(1+u(0)). With approximately constant background C, evaluate the learned radial field at C²r/(M b) and multiply its amplitude by C. The superposed regular field tends to zero at infinity. After combining the two contributions, recompute the two bare masses from the exact binary puncture-end identities. Compare C=1 with C from the nonspinning two-puncture background at the same separation. The latter includes the leading far monopole of a unit-target-mass isolated solution. Independent checks will cover the weak-spin coefficient, radial scale, analytic Laplacian and the difference between a favorable single-hole fit and the achieved two-body field accuracy.

An independent Chebyshev–Legendre solver imposes regularity at the puncture and Kelvin inversion at half the bare mass. At spin magnitude 0.9 it returns a bare fraction of 0.3701285447. The first 25-node tanh model had relative errors of 1.444e-3 in this fraction and 7.951e-4 in the volume-weighted regular field inside three target-mass units. A weak-spin linearized equation fit isolated the radial approximation error. On the same independent grid, with 85 readouts and angular degrees zero to eight, the original tanh bank (slope 6, centers −0.03 to 1.03) reached a relative residual of 2.702e-4. A broader tanh bank (slope 2, centers −0.5 to 1.5) and a matched Chebyshev polynomial control both reached 2.094e-7. This comparison motivated retaining the broader tanh features.

The final isolated operator uses 41 spin magnitudes, degrees zero to twelve and 119 readouts per spin. Interpolating the readout divided by χ² and solving its continuous zero-spin limit from the differentiated equation improved the weak-spin field. Training on the packaged JAX configuration at `a52b6c7` took 22.83 s and gave a worst shifted midpoint equation ratio of 2.576e-7. The frozen original table SHA-256 is `a5680a59232b180e01abfc162f5f2cd7b52452c6753420e2ea68860cd237c704`. The independently regenerated table `40f030ced44e4e67bc7fac8f2ece12c3da8cffaa0a4050499d91f8e09fc9fe0e` differs in saved-field predictions by at most 2.16e-13 absolute and in bare fractions by at most 2.96e-14.

After freezing the weights, score against 48 reference spins including 47 absent from the training grid. Maximum relative errors are 2.310e-7 inside three target-mass units, 3.294e-7 through 128 and 5.134e-9 for the isolated bare fraction. The maximum relative asymptotic monopole error is 3.314e-7. The reference uses 64 radial nodes and angular degrees through 20. Refining to 80 nodes and degree 24 at five representative spins changed the volume-weighted fields by at most 1.05e-9 and bare fractions by 1.51e-9. An independently integrated full-space Green identity reproduced the refined focal fields to 1.95e-12 relative. Individual scores and the reference table SHA-256 `70746ab78abe99df810543e87433c727b24b4535e179397e480caa6db1e640f3` are recorded under `runs/gwj/GWJ-038/review/isolated_refinement/`. Eight focused float64 tests passed, including spin-branch derivatives, packing and restoration, both axes, both centers and physical Cartesian Laplacians. [Training and inference guide](solvers/isolated_spin.md).

### GWJ-055, multi-stage binary corrections from the shared isolated-spin and orbital field

Revision `b8b107fa0f423f606a67d37037799313d18316c3` trains one additive stage per invocation using the complete frozen binary field. The 283-row NRPyPN table has SHA-256 `d1e7d6a54eb5389a6dbdfff4cb556a2e497e5d87459ef0af4b2dbc22c2654130`. Stage one combines the 41-node GWJ-054 model at both punctures with the learned orbital field at the requested mass ratio and zero spins. The standalone stage-one checkpoint is `runs/gwj/GWJ-038/spin_orbit_s1/checkpoint_stage_01.npz`, SHA-256 `57127c0a34b0c7409dd5bd270c5e2c2bb88bf82088dfa8a8f143b226b82dd2d3`. Each subsequent stage fits the nonlinear Hamiltonian equation and the outer Robin condition using signed spins, the full NRPyPN momenta and bare masses derived from the total focal fields. Stage two adds 116 puncture-centered channels. Stage three adds a SinhSymTP real Fourier correction. Original and shifted three-patch grids both score each proposed shared parameter head. The core stage additionally protects the 27 parameter anchors. A rejected update receives zero amplitude and leaves the prior's numerical predictions intact.

The table gives volume-weighted relative field errors inside radius 15 and on the full grid, relative bare-mass errors in heavy/light order, and angle-averaged outer flux divided by integrated source. Each score uses the saved stage-one predictor on 256 × 256 × 64 points, with the two reserved final checks sealed. Two independent 96-binary equation panels give RMS residual relative to zero of .19488 for the mass-ratio/interior panel and .14817 for the spin-face panel.

| Open binary and reference | Inner field | Full field | Heavy bare | Light bare | Flux/source |
|---|---:|---:|---:|---:|---:|
| Equal masses, zero spins, TP48 | .0001492 | .0001755 | .00000697 | .00000366 | 1.00025 |
| q=4, TP60 | .0085190 | .0023746 | .0004567 | .0020456 | .99768 |
| Weak q=10, row 77, TP48 | .0069890 | .0003611 | .0000637 | .0000718 | .99955 |
| Strong q=10 A, TP72 | .0016184 | .0003982 | .0002510 | .0147340 | 1.00238 |
| Strong q=10 B, TP48 | .0015711 | .0002190 | .00000997 | .0416724 | 1.00385 |
| Same-sign q=6.78075, spin-face row 8, TP48 | .0049553 | .0010797 | .0004395 | .0083966 | 1.00737 |

On strong A, refining TP60 to TP72 changes the measured G22 light-mass discrepancy from .00624 to .01473. On spin-face row 8, the independent TP32 to TP48 discrepancy is .00590 in the inner field. Full regional scores, both masses, flux and reference hashes are under `runs/gwj/GWJ-038/spin_orbit_s1/`. On the earlier 25-node precursor, a binary-specific 116-channel equation fit reached .000449 inside radius 15 on strong A at TP60 and .000455 on spin-face row 8 at TP48. These single-binary fits measure the spatial representation's capacity. The 283-binary experiment tests how much the shared parameter head retains.

A 28-binary CPU smoke used 27 anchors, one interior input, a degree-two interaction head, reduced collocation and a one-iteration local core fit. The guard assigned zero amplitude to stage two. At stage three it accepted the full field-relative Fourier update, yielding .6307 and .7537 of the parent RMS norms on the training and shifted grids. Reloading both immutable stages reproduced the total-mass identities for a new query to 6e-15 absolute. Reopening an earlier stage in the completed directory preserves the newest final checkpoint. Six focused trainer, inference and isolated-model tests passed together. The smoke log and weights are under `runs/gwj/GWJ-038/spin_orbit/smoke/`. Earlier GWJ-053 per-query amplitude controls and their 52 payloads are preserved locally in `runs/gwj/GWJ-038/gwj053_38f5606bab30.tgz`, SHA-256 `38f5606bab30f3002950cc5380335b2d48d277db740ff35ff0b6641134f7875f`.

For the full run, use the command below with the stage-one checkpoint, then use the new stage-two file as the parent. Each completed binary fit authenticates the parent, configuration, table, row and parameter inputs when resumed. Evaluate each shared stage against the open fields and both masses before promoting it. Stage amplitudes are determined exclusively from equation data.

```bash
python -m pinndorama.solvers.punctures_3d.pn_spin_orbit_train \
  --config configs/punctures_3d/G22_wide_spin_orbit_interactions.toml \
  --resume-checkpoint runs/gwj/GWJ-038/spin_orbit_s1/checkpoint_stage_01.npz \
  --output-dir runs/gwj/GWJ-038/spin_orbit/G22
```

**G22 standalone forward checkpoint and signed response.** Revision `db0a536` implements the packaged predictor. Strong-spin A reaches .001618/.000398 inner/full against TP72 and has .000251/.01473 heavy/light bare-mass errors. At strong-spin B against TP60×60×24 the inner/full errors are .002800/.001845 and the bare-mass errors are .0002302/.002118. Production results on both independent 96-case panels and all six open fields are in the [operator guide](solvers/pn_residual_sensor.md).

At fixed q=10, the A and B inputs reverse both signed spins. The entire G22 first stage gives a common field and two common masses for this pair. For two reference fields with weighted norms `a` and `b` and separation `d = ||u_A − u_B||`, the smallest achievable maximum relative error of any common prediction is `d/(a+b)`. Equality is achieved by an interpolant with weights `b/(a+b)` and `a/(a+b)`. The matched TP48×48×24 pair gives minima of .0019052 inside r<15 and .0005643 on the full domain. The minima in the heavy/light cores are .002469/.008093, in their overlaps .002365/.003886, and in the near exterior .001558. The same calculation for the two bare masses gives .00002352/.002688. Azimuthal Parseval decomposition on complete rings assigns 99.9676% of the inner squared spin-reversal signal to m=0 and 0.03122% to m=2. The spin-dependent NRPyPN orbital momenta differ between these binaries. A sign-sensitive interaction must predominantly adjust the azimuth-averaged field. These bounds apply to the specified reference discretization.

The production 41-node G22 field was frozen for two full-resolution single-binary spatial-capacity checks at `b8b107f`. Fitting only the 116-channel core reduced strong A TP72 inner/full errors from .0016184/.0003982 to .0002404/.00007143, heavy/light bare-mass errors from .0002510/.014734 to .0001168/.006185, and flux/source from 1.00238 to 1.00039. For spin-face row 8 at TP48 the corresponding field errors fell from .0049553/.0010797 to .0006088/.00003348, mass errors from .0004395/.008397 to .00000757/.001952, and flux/source from 1.00737 to 1.00083. The two separate fits, diagnostic checkpoints and all stagewise region scores live under `runs/gwj/GWJ-038/spin_orbit/local_capacity/`. Each scalar head here belongs to its one test binary. The field and mass targets for a shared model still require independent validation.

**Single-process H100 launcher.** The G22 stage-two and stage-three training calls share one Python process and one allocated H100. Each call retains its own immutable forward checkpoint and recoverable node files. A cold 28-binary CPU smoke compared stage three after stage two in the same process with a fresh process initialized from the identical stage-two file. JAX reported 54 backend builds taking 1.33 s in the shared process and 277 taking 8.14 s in the fresh process. Stage-three execution took 13.61 s and 29.98 s, respectively. The shared process reused 15 basis-block compilations, eight Fourier-prefix additions, four grid-column compilations, three feature caches and two nonlinear guard compilations, among others. Fourier-mode updates, the monopole tangent and least squares still compiled at stage three. All saved numerical arrays and original/shifted guards matched exactly. These CPU times measure this reduced grid. The H100 launcher records the measured compile counts and durations for its own grid. The staged wrapper manifest has SHA-256 `77c47018e4967efb957ef3a118d69e61a6798bc03f8b8db63fa1b9aaf51a9b55` and preserves training revision `b8b107f`.

### GWJ-056, spatially distributed integral constraints for the binary interaction

Compare each full G22 single-binary core fit with an additional equation-only readout fit using the same 116 features, frozen starting field, signed PN momenta and target ADM closure. The control minimizes the usual three-patch Hamiltonian and outer Robin equations. The new arm keeps that loss and also evaluates the Green identity for the spherical mean around each puncture at six radii in units of its own target mass and at its center. For radius R, the predicted mean is the finite-domain focal Green integral minus the integral of the local angular-mean source times r(1−r/R) from zero to R. This expression cancels the angular singularity exactly. Evaluate the local radial integrals with Gauss cells split at all six shell radii. Shrinking R to zero recovers the previous two-point focal check. Normalize the original equation loss and the additional shell loss by their separate frozen stage-one magnitudes, and evaluate candidate steps on independent original and shifted rules. Start with the two open strong-spin binaries used above and a separately well-resolved q=4 control. Compare inner/full fields, all regions, both bare masses, flux and quadrature convergence. Keep all references out of training.

The independent analytic control uses a sum of two softened inverse-distance functions centered at different punctures. It has exact angular means and a nonzero finite-sphere boundary contribution. The maximum relative error fell from 3.73e-7 to 4.57e-8 to 1.66e-9 across three quadratures. Omitting the finite boundary term gave 8.47e-5 on the finest grid. A finite-difference directional derivative of the binary shell residual agreed with the full mass-coupled analytic derivative to 7.4e-10 or better in the three test cases.

| Binary and reference | Inner field, original → with shells | Full field, original → with shells | Heavy bare, original → with shells | Light bare, original → with shells |
|---|---:|---:|---:|---:|
| q=10 strong A, TP72 | .0002404 → .0004173 | .00007143 → .0001245 | .0001168 → .0001045 | .006185 → .005154 |
| Same-sign q=6.78075, TP48 | .0006088 → .0004985 | .00003348 → .0005546 | .00000757 → .00001602 | .001952 → .0002565 |
| q=4, TP60 | .0003689 → .0003716 | .0003837 → .0006282 | .00005027 → .00000515 | .00001104 → .00000163 |

On q=4 both bare-mass errors passed 1e-5 for this one binary-specific fit. The full-domain field error increased on all three cases. Fine-grid normalized shell residuals fell from .03929 to .02003, .01973 to .01199 and .02354 to .00571 respectively. The six radii were .04, .15, .5, 1.5, 4 and 9 times the target mass of the enclosed puncture. Keep G22's existing loss for its production run. To distinguish the missing exterior constraint from the influence of the near-hole shell terms, compare two additional arms from the same local core fits, one using the integrated source versus outer flux and the other using both that identity and the shell means. Normalize each active identity group at the frozen stage-one field. Score all three binaries and reserve the finest volume rule to check the quadrature.

A separate stage-one control adjusted the two constant conformal backgrounds self-consistently. Each hole saw the other hole's predicted bare pole and its equatorial spin field, plus the orbital field evaluated at its own focus. With ten scalar fixed-point substitutions, the bare masses inferred from the total field reproduced the isolated bare fractions divided by the fitted backgrounds within 2e-14. Strong A TP72 light bare-mass error improved from .01473 to .00666 and the same-sign TP48 light mass improved from .00840 to .000436. Inner field errors increased from .001618 to .002297 and from .004955 to .007990 respectively. At q=4, the inner/full field errors increased from .008519/.002375 to .009438/.004069. At strong B TP60 the field improved from .002800/.001845 to .001768/.000359, while the light bare-mass error rose from .002118 to .005851. The equal-mass nonspinning field reproduced the original prediction. Retain the original G22 background until the signed interaction is tested. All six forward comparisons, computed backgrounds, fluxes, both masses and reference hashes are under `runs/gwj/GWJ-038/spin_orbit/companion/`.

### GWJ-057, first-order signed momentum response of the isolated spin field

**Matched 283-binary H100 run.** The only scientific change relative to GWJ-055 is the signed spin–momentum term in the frozen first-stage field. Keep the 283 training inputs, target masses, signed NRPyPN momenta, three-patch sampling rule, 116-channel core, Fourier bandwidth, shared parameter head, equation loss and original/shifted guards fixed. Revision `cea1dcd74545fc0f43875911a4e4fad03b02e158` and `configs/punctures_3d/G23_wide_signed_spin_orbit.toml` use stage-one SHA-256 `9cfa33bfdb91f649519396fb1c2834979ed900261b7f8febbff203631de88d1a` and PN table `d1e7d6a54eb5389a6dbdfff4cb556a2e497e5d87459ef0af4b2dbc22c2654130`. A checksum-verified deployment is staged in MareNostrum campaign scratch at `GWJ-057-cea1dcd/`, manifest `10ad768b58d026727c04b27f79a7cda39d4ea54d40566a79a6d80e8c28a7d99b`. The scheduler gate waits for G22 to release its verified checkpoints or a documented partial disposition and for the debug slot to become free.

The exact single-process launcher reproduced both stages of the independent 28-binary signed smoke. All saved numerical arrays and all candidate nonlinear guards matched bit for bit. The core received zero amplitude. The Fourier stage accepted full amplitude at .88919/.94576 of its parent's training/shifted RMS. The saved forward field satisfied both mass identities to 6e-15 on a new binary. The full H100 test saves 283 independently restartable node fits at each stage, then scores both field checkpoints on the two 96-case panels and the six open development binaries, including all seven spatial regions, both bare masses, forward latency and outer flux. Both remaining final inputs stay reserved. The G22 and G23 stage-one fields and these reduced-grid checks are complete. The full signed solve awaits G22’s release before Slurm submission.

Linearize the isolated Hamiltonian about the equation-trained GWJ-054 field at zero linear momentum, keeping each isolated target ADM mass fixed. Direct contraction of the Bowen–York tensors gives a source proportional to `n·(P×S)/r⁵`. Use 31 spin magnitudes, six odd angular degrees through eleven and 18 radial tanh features on the full compact half-line `s = r/(r+1/2)`. The momentum perturbation breaks pure-spin Kelvin symmetry. Each radial multipole has independent inner and outer behavior, is regular at the center and decays as `r^(−ℓ−1)`. The signed term vanishes at its own focus to first order. Rotating and rescaling the one reusable field requires the binary hole's actual Cartesian spin and PN momentum, target mass and companion background. No binary parameters or reference fields enter this auxiliary fit. [Equation, scaling and reproduction command](solvers/isolated_boost.md).

Train the float64 JAX decoder from the frozen isolated checkpoint `a5680a59232b180e01abfc162f5f2cd7b52452c6753420e2ea68860cd237c704`. The 31-node fit at `ffa1dff` took 1.47 s locally. The immutable production checkpoint `cb4ef1e4cf185595ea9dbdce4734e49e68b4f7807e028dc32d071a506073744e` is under `runs/gwj/GWJ-038/review/isolated_boost/production/`. The worst relative equation norm at 30 unseen spin midpoints was 1.895e-5. An independently discretized Chebyshev boundary-value solver on `0 ≤ r < ∞` used the separately solved isolated spin background and the central difference of the full Cartesian curvature contraction. Across five spin magnitudes up to 0.9, the two numerical reference resolutions differed by at most 1.68e-10 in the volume-weighted field. For the frozen response the largest relative errors were 6.18e-7 inside three bare-mass units and 4.38e-6 through 300. Nine focused source, isolated-field and binary regressions passed. An independent review checked 14 hole/query combinations, both sign corners and both input panels. The mixed Cartesian source matched its physical-unit finite difference to 1.03e-11 relative. Applying the predicted derivative left at most 5.05e-5 of that source. Reversing its sign left approximately twice the source.

Freeze the shared G22 first stage and add the predicted signed response at its physical unit amplitude. Score the binary field directly with the actual NRPyPN momenta and recover both bare masses from its two total focal values. The published 31-node JAX checkpoint reproduced the independent pilot's complete regional field scores within 3.12e-12 absolute in relative L2. The following six development comparisons use the historical 256×256×64 grid.

| Open reference | G22 inner → signed inner | G22 full → signed full | Signed heavy / light bare errors | Signed flux/source |
|---|---:|---:|---:|---:|
| Strong A, TP72 | .0016184 → .0003325 | .0003982 → .0003981 | .0002530 / .014714 | 1.00284 |
| Strong B, TP60 | .0028002 → .0020150 | .0018452 → .0018452 | .0002284 / .002135 | 1.00421 |
| Same-sign face 8, TP48 | .0049553 → .0015128 | .0010797 → .0010796 | .0004304 / .008383 | 1.00938 |
| q=4, TP60 | .0085190 → .0028559 | .0023746 → .0023744 | .0004664 / .001992 | .99856 |
| Weak q=10 row 77, TP48 | .0069890 → .0020564 | .0003611 → .0003600 | .00006362 / .00006983 | .99957 |
| Equal, nonspinning, TP48 | .0001492 → .0001492 | .0001755 → .0001755 | .00000697 / .00000366 | 1.00025 |

On the q=10 opposite-sign pair the fixed G22 first stage has identical fields at both signs. With matched TP48 references the signed response predicts the spin-reversal odd field inside `r < 15` with correlation .9231 and relative error .4015. The preliminary comparison using TP60×60×28 for A and TP60×60×24 for B gives .9266 and .3925. The full-domain odd-field errors are .99992 and .99991 respectively. The signed dipole improves near-hole angular structure, including all five spinning development inputs. Its absence of an asymptotic monopole and its first-order focal parity explain the small full-domain and bare-mass changes. G23 at `bc6742f` packages this component separately and evaluates its embedded momentum approximation at the signed query. The numbers above use the authenticated PN momenta. The comparison leaves higher-order even-momentum and two-body interaction terms for separate tests.

The packaged G23 first-stage field uses the embedded full signed-input PN head. On 123 physical probes per input across 283 training binaries and two disjoint 96-case panels, the maximum field-norm difference from substituting exact NRPyPN momenta was 1.96e-7, with maximum relative bare-mass difference 5.63e-10. Fourteen independent single-hole Cartesian tensor finite-difference checks found relative error at most 1.03e-11 in the signed source derivative. Adding the predicted physical response leaves at most 5.05e-5 of that sampled derivative in the linearized equation. Reversing its sign gives a relative defect near two. The 96-case equation RMS values for the saved predictor are .03112 (mass-ratio/interior) and .03255 (spin faces). At TP48 the open-face field reaches .001513/.001080 inner/full and weak row 77 reaches .002056/.0003600. The independent TP72 strong A result is .0003325/.0003981. On 32 new warmed CPU queries the median for one point plus both masses was 4.89 ms and for 128 points plus both masses was 8.53 ms, including the momentum map and both frozen responses. Replay outputs are in `runs/gwj/GWJ-038/signed_spin_orbit_s1/`.
