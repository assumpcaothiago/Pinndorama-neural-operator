# GW150914 JAX experiment log

**Status:** GWJ-002 passed. Preparing the first JAX training run. See the [execution roadmap](3d_puncture_operator_execution_roadmap.md).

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
