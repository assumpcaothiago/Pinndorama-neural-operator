# GW150914 JAX experiment log

**Status:** GWJ-012 baseline verification running. Angular comparison in preparation. See the [execution roadmap](3d_puncture_operator_execution_roadmap.md).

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
