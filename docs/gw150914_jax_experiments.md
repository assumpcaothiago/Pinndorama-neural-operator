# GW150914 JAX experiment log

**Status:** Running GWJ-001. The dedicated experiment branch is published. The first question is whether the float64 JAX residual and Robin operator reproduce the trusted three-patch implementation on a known field. The baseline source revision is `15f4f14001efd63bc8ceb82e51cdf714d0831629`. Historical spectral measurements are in the [multipatch experiment log](punctures_3d_multipatch_experiments.md). The [execution roadmap](3d_puncture_operator_execution_roadmap.md) defines the training target, review points and stopping rule.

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
