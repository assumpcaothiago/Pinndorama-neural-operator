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
| E00 | `3646571` | Branch & experiment log initialized | — | — | Baseline environment recorded |
| E01 | `280790a` | Phase 1 initial operator & quadrature tests + diagnostic | 1.33 s | — | 7/7 passed; identified exterior `r=zPunc` & ball odd-cusp bottlenecks |
| E02 | `149f587` | Phase 1 enhanced suite (spectral cusp + `ext_mp` + Poisson/rank) | 1.92 s | 291.4 | 10/10 passed; `2.2e-15` exact Poisson; `~10,000x` nonlinear `m=0` gain |

---

## Detailed Chronological Log

### E01 — Initial Phase 1 Operator & Quadrature Tests + Basis Bottleneck Diagnostics (`280790a`)

- **Commit:** `280790a` (initial Phase 1 modules `config.py`, `coordinates.py`, `model.py`, `operator.py`, 7 tests in `tests/test_punctures_3d_multipatch.py`).
- **Command:** `PYTHONPYCACHEPREFIX=/tmp/pinndorama_pycache PYTHONPATH=src .venv/bin/python -m pytest -v tests/test_punctures_3d_multipatch.py`
- **Outcome:** 7/7 tests passed in `1.33 s` (even-Legendre conditioning vs half-frequency cosine, $C^6$ smoothstep nearer-endpoint cancellation-free complement, 4th-order Cartesian FD blended Laplacian across cores/annuli/poles/seam, asymmetric annulus containing global origin $r = 0$, both outer Robin operators vs radial FD, pre-contraction locally factored $r_\alpha^3(\tilde{A}_0 + \tilde{A}_1)$ + 5-angle decomposition vs vendored NRPy to `rtol = 1e-13`, chart-independent overlap integral convergence under mismatched patch refinement).
- **Phase 1 Diagnostic Findings (on `280790a`, blind equation-only checks at `AMAX = 1e6`):**
  1. **Single-center exterior `r = zPunc` complex-plane bottleneck:** With `AMAX = 1e6, sinhw_ext = 0.065`, an off-origin smooth harmonic field $0.05/r_0 + 0.05/r_1$ outside $r_\alpha \ge 1.8$ has complex singularity distance $\mathrm{Im}(s_{\mathrm{ext}}) \approx h R_1 / z_{\mathrm{Punc}} = 0.0234$, capping single-center polynomial convergence at $\sim \exp(-0.048\, n_{\mathrm{ext}})$ (`max|chi_ext * du| = 2.48e-4` even at `n_ext = 48, l_ext = 36`).
  2. **Ball odd-parity cusp bottleneck across $r_\alpha = m_\alpha / 2$:** The Bowen--York source $\frac{1}{8}\tilde{A}^2(m/2 + r)^{-7}$ has a pole at $r = -m/2$, so finite low-degree monomial powers $(r/R_0)^3, (r/R_0)^5$ leave `max|R_H| = 1.23` on `ball_1`.
  3. **Blind axisymmetric $m = 0$ nonlinear Bowen--York ablation (shifted guard grid, `AMAX = 1e6`):**
     | Variant | Columns | `ball_0` wRMS | `ball_1` wRMS | `ext` wRMS | `ball_0` max\|RH\| | `ball_1` max\|RH\| | `ext` max\|RH\| |
     | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
     | Baseline (`poly` cusp, no `ext_mp`) | 757 | `3.56e-05` | `7.91e-05` | `2.26e-04` | `9.55e-02` | `1.23e+00` | `7.19e-03` |
     | Spectral odd-parity cusp (`s^p P_{2n}`), no `ext_mp` | 855 | `3.76e-05` | `6.76e-05` | `1.52e-04` | `3.95e-02` | `7.51e-02` | `7.49e-03` |
     | Spectral cusp + `ext_mp(8, 6)` | 879 | `2.74e-08` | `6.26e-07` | `9.76e-07` | `3.99e-04` | `1.17e-02` | `3.84e-05` |
     | Spectral cusp + `ext_mp(12, 8)` + mass-scaled `sinhw=(0.22,0.20), R0=(0.45,0.35)` | 1425 | `3.17e-09` | `3.80e-09` | `6.91e-09` | `1.03e-05` | `9.39e-06` | `1.21e-06` |

### E02 — Enhanced Phase 1 Verification Suite (`149f587`)

- **Commit:** `149f587` (integrated `cusp_kind = "spectral"`, `cusp_n_rad`, `ext_mp_n_rad`, `ext_mp_l_max`, `z_punc > 0` guard in `build_mode_outer_robin_basis`, updated `docs/punctures_3d_multipatch_plan.md`).
- **Command:** `PYTHONPYCACHEPREFIX=/tmp/pinndorama_pycache PYTHONPATH=src .venv/bin/python -m pytest -v tests/test_punctures_3d_multipatch.py`
- **Wall-clock / Peak RSS:** `1.920 s` / `291.4 MiB`.
- **Outcome:** **10/10 PASSED** — verified 4th-order Cartesian FD Laplacian with spectral cusp + `ext_mp` across $m \in \{0, 1, 2\}$, outer Robin radial FD (`monopole_first_order`) and exact `< 1e-15` harmonic annihilation (`multipole_consistent`) for $k = 0$ `ext_mp`, full equilibrated weighted operator rank (`s_min / s_max > 1e-12`), `< 1e-13` exact global Poisson (`2.22e-15` observed), and `< 1e-5` off-grid multi-center Poisson at `AMAX = 1e6`.
