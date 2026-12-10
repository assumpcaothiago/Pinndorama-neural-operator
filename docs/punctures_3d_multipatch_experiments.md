# Experiment & Verification Log: `punctures_3d_multipatch`

This document logs every verification test, ablation, blind training run, and
post-hoc `TwoPunctures` calibration/benchmark executed during the
implementation of `src/pinndorama/solvers/punctures_3d_multipatch/` on branch
`feat/punctures-3d-multipatch` (specification:
`docs/punctures_3d_multipatch_plan.md`).

Every entry records the **exact Git commit SHA** of the code under test, the
command executed, cold wall-clock runtime, peak process RSS (measured via
`resource.getrusage(RUSAGE_SELF).ru_maxrss` in bytes on macOS, reported in
MiB), and quantitative diagnostics.

---

## Hardware & Software Environment

- **Branch:** `feat/punctures-3d-multipatch` (branched from `main` at `c0f15fa`)
- **Chip:** Apple M2 (8 physical cores: 4 performance + 4 efficiency)
- **Memory:** 16.0 GiB unified RAM
- **OS:** macOS-27.2.1-arm64
- **Python / Libraries:** Python 3.12.15, NumPy 2.5.5, JAX 0.6.2 (float64 / x64 enabled)
- **BLAS / LAPACK:** Apple Accelerate (system)

---

## Summary Index

| ID | Commit | Phase / Experiment | Wall Time | Peak RSS (MiB) | Key Outcome |
| :--- | :--- | :--- | :---: | :---: | :--- |
| E00 | *(init)* | Branch & experiment log initialized | — | — | Baseline environment recorded |

---

## Detailed Chronological Log

*(Entries are appended chronologically after each committed milestone.)*
