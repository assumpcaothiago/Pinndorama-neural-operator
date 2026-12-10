# GW150914 JAX experiment log

**Status:** Planned. The autonomous training loop has not started. The first question is whether the float64 JAX residual and Robin operator reproduce the trusted three-patch implementation on a known field. The baseline source revision is `15f4f14001efd63bc8ceb82e51cdf714d0831629`. Historical spectral measurements are in the [multipatch experiment log](punctures_3d_multipatch_experiments.md). The [execution roadmap](3d_puncture_operator_execution_roadmap.md) defines the training target, review points and stopping rule.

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
