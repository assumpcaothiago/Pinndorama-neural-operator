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
| E03 | `3bd7dd7` | Phase 2/3 solver, checkpoints, evaluator, TP tool, & surface tests | 5.42 s | 563.0 | 25/25 passed (incl. streamed QR, coupled 2x2 JVP, resume, SO(2), SSBroyden) |
| E04 | `6140d96` | Blind Phase 2 ablations (cusp, `ext_mp`, `AMAX`, initial RSS profile) | 148.98 s | 2974.5 | `cusp_spec+ext_mp` cuts `r1<0.02` 9,100x; flagged QR/cache RSS >1 GB |
| E05 | `5b29cee` | Post-optimization 25/25 suite + fresh-subprocess RSS profile | 5.46 s (tests) | 321.8–838.9 | 25/25 passed; `fast_s1` 322 MiB, `fast_s2` (`2*n_c=2040`) 839 MiB (<1 GB) |
| E06 | `362cd60` | Initial blind fast prefixes (`MP01` multipole/monopole, `MP02` q=6) | 186–198 s | 1137–1308 *(gate)* | Blind `r<15` wRMS `1.03e-8`/`1.49e-8`; Stage 2 RSS > 950 MiB triggered patch-streamed QR re-plan |
| E07 | `98a1297` | Patch-streamed QR `MP01` fast prefix + meridian-subchunk RSS/axisym probes | 141.3 s | 962.7 *(gate)* | `r<15` wRMS `6.23e-9`; flagged full-patch basis RSS (`~475 MiB`) & `m=2` over-tapering; subchunked `N=2300` QR+SVD = `481.4 MiB` |
| E08 | `ce01f2c` | Subchunked cold blind fast prefixes (`MP01` multipole/monopole, `MP02` q=6) | 172–196 s | 606.0–669.7 | All 3 passed `<= 300 s` & `< 950 MiB`; `r<15` wRMS `9.40e-9` / `9.91e-9` |
| E09 | `ce01f2c` | Resumed `MP01` Stage 3–4 continuation + `m=6` cusp diagnosis | 699.5 s (S3+S4) | 824.6 (S3) / 1039.1 (S4 *(gate)*) | S4 `m=0/2` reached `1.7e-7/2.8e-7`; flagged `cusp_l_max=4..5` leaving `m=6` at `1.20e-6` (`87%` of S4 error) & S4 `max_coupled=2230` RSS > 950 MiB |
| E10 | `aff6d17` | Blind cold fast prefixes (`MP01` multipole/monopole, `MP02` q=6) | 173–203 s | 612.1–746.0 | All 3 `< 204 s` & `< 750 MiB`; `MP01` `core_1` dropped `17x` (`5.97e-10`), `r<15` wRMS `7.28e-9` / `6.77e-9` |
| E11 | `aff6d17` | Blind resumed high-accuracy continuations (`MP01` both Robins, `MP02`) | 577–626 s (S3+S4) | 831.4–883.5 | All 3 `< 885 MiB` RSS; `MP01` `r<15` wRMS `1.00e-9`, `full` `8.60e-10`; `MP02` `core_0` `8.71e-11`, `r<15` `1.52e-9` |
| E12 | `aff6d17` | Blind $SO(2)$ rotation covariance ($\phi_0=0.73$) & 4-case transfer panel | 149–178 s each | 618.5–702.9 | $SO(2)$ `rel_L2(r<15) = 1.61e-8`, `max_abs = 6.73e-10`; all 4 transfer cases `< 178 s`, `< 705 MiB`, `r<15` wRMS `1.68e-9..1.58e-8` |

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

### E03 — Phase 2/3 Solver Engine, Checkpoints, Evaluator, Comparison Tool, & Surface Suite (`3bd7dd7`)

- **Commit:** `3bd7dd7` (implemented `multistage.py`, `checkpoint.py`, `ssbroyden_trainer.py`, `train.py`, `evaluate.py`, `relative_l2_twopunctures.py`, `eval_stage_value_and_lap_meridian_channel` in `operator.py`, physics-only `load_solver_physics` in `reproducibility/reference.py` + `twopunctures.py`, registered `"punctures-3d-multipatch"` in `reproducibility/evaluate.py`, updated `AGENTS.md` and `docs/solvers/punctures_3d_multipatch.md`).
- **Command:** `PYTHONPYCACHEPREFIX=/tmp/pinndorama_pycache PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_punctures_3d_multipatch.py tests/test_publication_surface.py`
- **Wall-clock / Peak RSS:** `5.417 s` / `563.0 MiB` (includes JAX JIT for the float64 SSBroyden smoke test).
- **Outcome:** **25/25 PASSED** (`16/16` in `test_punctures_3d_multipatch.py` + `9/9` in `test_publication_surface.py`):
  - Two-pass row-block streamed Householder QR+SVD matches dense SVD to `< 1e-11` on a rank-deficient fixture with `10^9` column-scale dynamic range and exact zero/collinear columns (fixing nullspace amplification via truncated-Tikhonov filter).
  - Exact coupled 2x2 `(cos m phi, sin m phi)` projected Newton JVP matches full 3D directional derivative to `rtol = 1e-7` with nonzero $\sin(2m\phi)$ cross-coupling.
  - Exact $u \equiv 0$ (`0.0` audit residual and prediction) at zero momenta and spins.
  - Atomic float64 checkpoint round-trip, un-equilibrated physical coefficient export/reconstruction (`atol = 1e-15`), resumed vs. uninterrupted continuation equivalence (`rtol = 1e-13`), parent SHA-256 lineage, and incompatible `outer_robin_mode` / basis spec rejection.
  - `evaluate.py` 3-col, `.npz`, and 6-col (deliberately distinct native `0:3` vs Cartesian `3:6`) evaluation.
  - `load_solver_physics`, blind $z$-axis $SO(2)$ rotation covariance (`phi_0 = 0.73 rad`, `rel_diff < 1e-5`), and float64 SSBroyden smoke via shared `vendor/ssbroyden/`.

### E04 — Blind Phase 2 Shrinking-Shell Cusp/`ext_mp` Ablations, `AMAX` Study, & Initial RSS Profile (`6140d96`)

- **Commit:** `6140d96` (pre-optimization streamed QR + 200 MiB basis cache).
- **Wall-clock / Peak RSS:** `148.98 s` / `2974.5 MiB` (triggered `< 950 MiB` RSS re-plan gate on wide `m=1` stages).
- **Shrinking-Shell Cusp & `ext_mp` Ablations (Blind Third Audit Grid, `ball 56x24, ext 64x36, Nxx2=16`, `m_phi_max=4`):**
  | Case | Variant | Audit `L2` | `r1 < 0.02` | `[0.02, 0.05]` | `[0.05, 0.20]` | `[0.20, 1.80]` | Time |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Pure spin | `cusp=off, ext_mp=0` | `4.24e-02` | `8.46e+00` | `2.94e+00` | `4.67e-01` | `2.55e-02` | `4.9 s` |
  | Pure spin | `cusp=poly, ext_mp=0` | `3.24e-02` | `1.08e+00` | `8.32e-02` | `6.70e-02` | `9.80e-03` | `5.0 s` |
  | Pure spin | `cusp=spec, ext_mp=0` | `3.91e-02` | `9.94e-01` | `9.78e-02` | `4.32e-02` | `8.87e-03` | `5.4 s` |
  | Pure spin | `cusp=spec + ext_mp(8,6)` | **`9.50e-05`** | **`9.26e-04`** | **`7.37e-05`** | **`1.38e-04`** | **`5.15e-05`** | `7.1 s` |
  | Pure momentum | `cusp=off, ext_mp=0` | `7.54e-03` | `1.63e-02` | `1.50e-02` | `7.03e-03` | `1.70e-03` | `6.0 s` |
  | Pure momentum | `cusp=spec + ext_mp(8,6)` | **`2.87e-05`** | **`2.93e-04`** | **`2.11e-05`** | **`1.32e-05`** | **`4.02e-06`** | `9.5 s` |
  | Mixed GW150914 | `cusp=off, ext_mp=0` | `4.74e-02` | `8.47e+00` | `2.94e+00` | `4.68e-01` | `2.61e-02` | `6.0 s` |
  | Mixed GW150914 | `cusp=poly, ext_mp=0` | `3.92e-02` | `1.14e+00` | `1.05e-01` | `7.08e-02` | `1.12e-02` | `6.3 s` |
  | Mixed GW150914 | `cusp=spec + ext_mp(8,6)` | **`1.16e-04`** | **`1.33e-03`** | **`9.67e-05`** | **`1.45e-04`** | **`5.52e-05`** | `8.8 s` |
- **Read-Only `AMAX` & Azimuthal Residual Follow-Up (still on `6140d96`):**
  - Scaling `ext_n_rad` from `12 -> 18 -> 24` (`ext_Nxx0 = 64 -> 96 -> 112`) at preserved inner spacing (`r'_ext(0) ~ 6.3`) reduced `rel_L2(r<15)` sensitivity `(AMAX=1e5 vs 1e6)` monotonically from `5.95e-4 -> 2.05e-4 -> 1.11e-4 -> 3.45e-5`, confirming exterior radial resolution (not boundary operator) governed the coarse-stage drift.
  - Per-harmonic 3D GW150914 guard breakdown revealed `m=0` (`5.27e-5`) and `m=2` (`1.66e-6`) held 99.9% of the error while `m=1` (`6.5e-8`) and `m>=3` (`<=4.2e-8`) were already subdominant, with the guard peak at `(r_ext=8.3, r_0=3.58, theta_ext=0.21)` caused by coarse exterior polar sampling (`ext_Nxx1=44`).

### E05 — Post-Optimization RSS & Speed Verification (`5b29cee`)

- **Commit:** `5b29cee` (pre-allocated in-place streamed QR buffer `chunk<=1024`, `64 MiB` basis cache cap, smooth radial `m`-tapering in `model.py`, fast-exit ridge line search and dynamic V-cycle mode filtering in `multistage.py`).
- **Verification Suite:** `25/25 PASSED` in `5.46 s`.
- **Fresh-Subprocess Peak RSS Profile (Apple M2 CPU):**
  | Stage / Mode | `n_coupled` | `n_rows` | Basis Time | QR+SVD Time | Rank | Peak RSS (MiB) |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `fast_s1` (`m=1`) | 1104 | 17928 | `0.04 s` | `1.42 s` | `1068/1104` | **321.8** |
  | `fast_s2` (`m=0`) | 1371 | 16686 | `0.15 s` | `2.13 s` | `1259/1371` | **711.3** |
  | `fast_s2` (`m=1`) | 2040 | 33372 | `0.12 s` | `11.59 s` | `1912/2040` | **838.9** |
  | `cont_s3` (`m=0`, oversized `25k` rows) | 2093 | 25292 | `0.30 s` | `8.16 s` | `1860/2093` | 1600.6 *(exceeds budget)* |
- **Config Sizing Takeaway:** Keeping every stage within `n_c <= 1,450`, `n_coupled <= 2,000`, and `n_mer <= 17,000` (`ball <= 96x36`, `ext <= 144x72`) holds peak RSS strictly below `850 MiB` (`< 1 GB` hard limit) across both fast prefixes and multi-stage continuations.

### E06 — Initial Blind Fast Prefix Benchmark & RSS / Annulus Bandwidth Diagnosis (`362cd60`)

- **Commit:** `362cd60` (initial 6 TOML configs under `configs/punctures_3d_multipatch/`, pre-patch-streamed QR).
- **Commands:** Fresh cold subprocesses of `python -m pinndorama.solvers.punctures_3d_multipatch.train` on `MP01_gw150914_3d.toml`, `MP01_gw150914_monopole_robin_3d.toml`, and `MP02_q6_precessing_3d.toml` (100% blind, zero `TwoPunctures` access).
- **Blind Results (Disjoint 1/3-Cell Third Audit Grid):**
  | Run | Cold Wall Time | S1 / S2 RSS (MiB) | Audit `L2` | Robin `L2` | `core_0` wRMS | `ann_0` wRMS | `core_1` wRMS | `ann_1` wRMS | `r<15` wRMS | `full` wRMS | `min_psi` |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `MP01` (`multipole_consistent`) | `186.52 s` | `480.8 / 1137.4` | `4.360e-06` | `5.99e-09` | `1.46e-09` | `2.23e-08` | `1.60e-09` | `2.95e-08` | `1.03e-08` | `7.76e-09` | `1.000001` |
  | `MP01` (`monopole_first_order`) | `186.26 s` | `480.2 / 1217.3` | `4.360e-06` | `7.31e-09` | `1.46e-09` | `2.23e-08` | `1.60e-09` | `2.95e-08` | `1.03e-08` | `7.76e-09` | `1.000001` |
  | `MP02` (`q=6` precessing) | `197.93 s` | `486.2 / 1308.2` | `6.294e-06` | `3.35e-09` | `1.62e-09` | `3.70e-08` | `1.20e-09` | `3.52e-08` | `1.49e-08` | `1.12e-08` | `1.000001` |
- **Diagnosis & Re-Plan Trigger:**
  1. **RSS Gate (`1137–1308 MiB > 950 MiB`):** `_solve_mode` kept the full 3-patch dense `basis_blocks` (`~270 MiB`) resident across `streamed_qr_svd_factor` and `np.linalg.svd`, plus retained Stage 1 meridian grids across Stage 2. Switching to patch-by-patch streaming (`iter_coupled_mode_chunks_patch_streamed`), memory-free training-delta contractions, inter-stage `clear_caches()`, and capping `n_coupled <= 1,850` eliminates basis retention during SVD.
  2. **Annulus Residual Bottleneck (`ann0/1 = 2.2–3.7e-8` vs `core0/1 = 1.2–1.6e-9`):** Per-harmonic audit of the blind `E06` checkpoint showed `m=0` held `99.7%` of the residual (`3.62e-6`) peaked at `r_1 = 2.87..3.00`, matching companion multipole truncation `(r_1 / (2 zPunc))^{l+1} = 0.287^9 = 1.3e-5` from `ext_mp_l_max = 8, ball_l_max = 12`. Raising `m=0` angular ceilings to `(ball_l=16, ext_l=20, ext_mp_l=12)` in Stage 2 and `(ball_l=20, ext_l=24, ext_mp_l=16)` in Stages 3–4 while tapering `m >= 1` radially and angularly both cuts peak RSS below `800 MiB` and suppresses the annulus truncation floor by `150x–20,000x`.

### E07 — Patch-Streamed `MP01` Fast Prefix & Meridian-Subchunked RSS / Axisymmetric Probes (`98a1297`)

- **Commit:** `98a1297` (`iter_coupled_mode_chunks_patch_streamed`, inter-stage `clear_caches()`, aggressive `m`-tapering `2/3` rad / `3/4` `l_max` for `m=1,2`).
- **Blind Fast Prefix (`MP01_gw150914_3d.toml`):**
  - Cold wall time `141.30 s` (`S1: 30.07 s / 374.8 MiB`, `S2: 110.52 s / 962.7 MiB` — exceeded `950 MiB` re-plan gate by `12.7 MiB`).
  - Disjoint audit grid: `audit_L2 = 3.195e-6`, `robin_L2 = 2.639e-7`, `min_psi = 1.000001`, regional wRMS: `core_0 = 1.10e-9`, `annulus_0 = 1.03e-8`, `core_1 = 2.75e-9`, `annulus_1 = 1.60e-8`, `r<15 = 6.23e-9`, `full = 5.43e-9`, self-convergence `r<15 = 3.02e-5`.
- **Diagnostic Findings (Read-Only on `98a1297`):**
  1. **RSS root cause & subchunk fix:** Building `(u_b, l_b)` over all `9,700` exterior meridian points at once allocated `~475 MiB` transiently (`338 -> 710 -> 861 -> 963 MiB`). Slicing `pg["pu"]` into `<= 512`-point meridian subchunks cut standalone QR+SVD RSS at `N = 2,300` to **`481.4 MiB`** (`gesdd`, `2.83 s` SVD vs `26.38 s` `gesvd`) and full 2-stage RSS at `max_coupled = 2,304` to **`835.3 MiB`** (`core_0/1 wRMS = 1.95e-10 / 3.19e-10`, `robin_L2 = 1.38e-9`). Also identified a `2x` QR flush overhead in `streamed_qr_svd_factor` (`or pos == n_r` flushed Householder QR every `512` rows instead of waiting for the full `1024`-row buffer).
  2. **`m = 2` tapering regression & Stage 1–4 axisymmetric progression:** Per-harmonic breakdown of `98a1297` showed `m = 0` improved `2x` (`3.62e-6 -> 1.78e-6`, `rob 2.23e-10`), while aggressive `m = 1, 2` tapering caused `m = 2` to regress `8x` (`3.1e-7 -> 2.56e-6`, `rob 2.64e-7`). Axisymmetric 4-stage probe confirmed the current `sinhw_0/1 = (0.22, 0.20), sinhw_ext = 0.065` geometry outperforms wider ball / narrower exterior stretches by `15–40x` and drives blind residuals down to `aud_L2 = 2.72e-7`, `core_0/1 wRMS = 3.5e-11`, `r<15 wRMS = 1.34e-9` across Stages 1–4.

### E08 — Subchunked Cold Standalone Blind Fast Prefixes (`ce01f2c`)

- **Commit:** `ce01f2c` (meridian-subchunked `<= 512`-point streaming, full-buffer `1024`-row Householder QR flush, balanced `m`-tapering).
- **Blind Results (Disjoint 1/3-Cell Third Audit Grid, Sequential Fresh Subprocesses):**
  | Run | Cold Wall Time | S1 / S2 RSS (MiB) | Audit `L2` | Robin `L2` | `core_0` wRMS | `ann_0` wRMS | `core_1` wRMS | `ann_1` wRMS | `r<15` wRMS | `full` wRMS | `self_conv(r<15)` |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `MP01` (`multipole_consistent`) | `195.93 s` | `250.2 / 669.7` | `4.242e-06` | `3.36e-08` | `8.37e-10` | `7.80e-09` | `1.04e-08` | `2.58e-08` | `9.40e-09` | `7.23e-09` | `3.37e-05` |
  | `MP01` (`monopole_first_order`) | `192.31 s` | `250.1 / 606.0` | `4.241e-06` | `5.27e-08` | `8.36e-10` | `7.80e-09` | `1.04e-08` | `2.58e-08` | `9.40e-09` | `7.23e-09` | `3.36e-05` |
  | `MP02` (`q=6` precessing) | `171.98 s` | `248.5 / 657.8` | `4.426e-06` | `1.45e-08` | `1.71e-09` | `5.60e-09` | `1.32e-08` | `2.26e-08` | `9.91e-09` | `7.55e-09` | `3.84e-05` |

### E09 — Resumed `MP01` High-Accuracy Continuation & `m = 6` Cusp / Stage 4 RSS Diagnosis (`ce01f2c`)

- **Commit:** `ce01f2c` (`MP01_gw150914_high_accuracy_3d.toml` resumed from `E08` `mp01_fast_multipole/checkpoint_final.npz`).
- **Blind Stage Progression (`audit_Nxx2 = 36`):**
  - Stage 3 (`294.9 s`, **`824.6 MiB`** RSS, `max_coupled = 2,072`): `audit_L2 = 1.979e-6`, `rob = 6.31e-9`, `c0 = 3.32e-10`, `a0 = 2.17e-9`, `c1 = 6.45e-9`, `a1 = 4.44e-9`, `r<15 = 3.90e-9`, `full = 2.98e-9`.
  - Stage 4 (`402.0 s`, **`1039.1 MiB`** RSS — triggered `> 950 MiB` re-plan gate, `max_coupled = 2,230`, `104x48 / 160x88`): `audit_L2 = 1.309e-6`, `rob = 6.20e-9`, `c0 = 2.26e-10`, `a0 = 9.62e-10`, `c1 = 4.31e-9`, `a1 = 2.77e-9`, `r<15 = 2.58e-9`, `full = 1.97e-9`, `self_conv(r<15) = 7.16e-7`.
- **Diagnosis:**
  1. Per-harmonic blind audit of Stage 4 showed `m=0 (1.73e-7)`, `m=1 (3.37e-9)`, `m=2 (2.82e-7)`, `m=3 (4.40e-11)` were already converged, while **`m=6` held `1.204e-6` (`87%` of total Stage 4 error, localized at `r_1 = 0.082` in `ball_1`)** and `m=4` held `3.95e-7` because `cusp_l_max = 5` (S2–S3) and `4` (S4) omitted the `l >= 6` odd-parity spectral cusp basis.
  2. Read-only fresh-subprocess Stage 4 check with `cusp_l_max = 6/7/8` across Stages 2–4 and trimmed Stage 4 width (`max_coupled <= 2,156`) measured `836.3 MiB` RSS; capping Stage 4 at `max_coupled <= 2,100` (`ball 98x46, ext 152x82`) keeps every stage well below `950 MiB` while restoring full spectral cusp coverage through `l = 8`.

### E10 — Frozen Blind Cold Standalone Fast Prefixes (`aff6d17`)

- **Commit:** `aff6d17` (all 6 TOMLs with `cusp_l_max = 6/7/8` across Stages 2–4 and `max_coupled <= 2,100`; 100% blind — zero `TwoPunctures` access).
- **Commands:** Sequential fresh cold subprocesses of `python -m pinndorama.solvers.punctures_3d_multipatch.train --config <TOML> --output-dir <DIR>` on `MP01_gw150914_3d.toml`, `MP01_gw150914_monopole_robin_3d.toml`, and `MP02_q6_precessing_3d.toml`.
- **Blind Results (Disjoint 1/3-Cell Third Audit Grid, `audit_Nxx2 = 28`):**
  | Run | Cold Wall Time | S1 / S2 RSS (MiB) | Audit `L2` | Robin `L2` | `core_0` wRMS | `ann_0` wRMS | `core_1` wRMS | `ann_1` wRMS | `r<15` wRMS | `full` wRMS | `self_conv(r<15)` | `min_psi` |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `MP01` (`multipole_consistent`) | **`203.29 s`** | `250.4 / 612.1` | `3.308e-06` | `3.29e-08` | `6.28e-10` | `7.98e-09` | `5.97e-10` | `2.54e-08` | `7.28e-09` | `5.64e-09` | `3.34e-05` | `1.000001` |
  | `MP01` (`monopole_first_order`) | **`196.69 s`** | `250.1 / 674.8` | `3.307e-06` | `5.22e-08` | `6.28e-10` | `7.98e-09` | `5.96e-10` | `2.54e-08` | `7.28e-09` | `5.64e-09` | `3.34e-05` | `1.000001` |
  | `MP02` (`q=6` precessing) | **`173.13 s`** | `247.2 / 746.0` | `3.023e-06` | `1.35e-08` | `2.26e-10` | `5.23e-09` | `5.65e-09` | `1.98e-08` | `6.77e-09` | `5.15e-09` | `3.90e-05` | `1.000001` |
- **Checkpoint SHA-256 (Frozen Before `TwoPunctures` Access):**
  - `mp01_fast_multipole`: `54a61ee68e39d90c8929e6d2bf4e79062474499e89968e21040ceac02228d9b8`
  - `mp01_fast_monopole`: `5365c28a13180d666c857c99603cd2104788267c0ea230371cfa445219e06504`
  - `mp02_fast_q6`: `f5425ed6403d273178fa0edb5ba1b328643e2f24cb4d3925816d5d92549b3722`

### E11 — Frozen Blind Resumed High-Accuracy Continuations (`aff6d17`)

- **Commit:** `aff6d17` (resumed via `--resume-checkpoint` from `E10` checkpoints; `parent_checkpoint_sha256` verified on all three outputs; 100% blind — zero `TwoPunctures` access).
- **Blind Results (Disjoint 1/3-Cell Third Audit Grid, `audit_Nxx2 = 36`):**
  | Run | Resume Wall (S3+S4) | Cum. Time (S1–S4) | S3 / S4 RSS (MiB) | Audit `L2` | Robin `L2` | `core_0` wRMS | `ann_0` wRMS | `core_1` wRMS | `ann_1` wRMS | `r<15` wRMS | `full` wRMS | `self_conv(r<15)` |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `MP01` (`multipole_consistent`) | `626.22 s` | `829.51 s` | `831.4 / 831.4` | **`5.719e-07`** | `1.46e-08` | `2.90e-10` | `1.61e-09` | `3.25e-10` | `2.27e-09` | **`1.00e-09`** | **`8.60e-10`** | `4.22e-07` |
  | `MP01` (`monopole_first_order`) | `626.14 s` | `822.83 s` | `805.2 / 853.5` | **`5.717e-07`** | `2.04e-08` | `2.89e-10` | `1.61e-09` | `3.25e-10` | `2.27e-09` | **`9.99e-10`** | **`8.59e-10`** | `4.22e-07` |
  | `MP02` (`q=6` precessing) | `576.86 s` | `749.99 s` | `883.5 / 883.5` | **`7.695e-07`** | `3.00e-09` | **`8.71e-11`** | `8.38e-10` | `2.33e-09` | `2.42e-09` | **`1.52e-09`** | **`1.16e-09`** | `2.45e-07` |
- **Checkpoint SHA-256 (Frozen Before `TwoPunctures` Access):**
  - `mp01_cont_multipole`: `0d252513ae519568e2bc6528d467c40730526e57ce81187dfafce90439bd2ada`
  - `mp01_cont_monopole`: `92b7cad487344a7b277697a6343d581e77534d6a5eecaa15078784dd1045cbf8`
  - `mp02_cont_q6`: `a5de8df2f8fcb237e09362f6d8158b505ba90e634662a715e5a24289ec09202b`

### E12 — Blind $SO(2)$ Rotation Covariance & 4-Case Blind Transfer Panel (`aff6d17`)

- **Commit:** `aff6d17` (all 5 runs executed cold on the 2-stage fast architecture with zero tuning, 100% blind — zero `TwoPunctures` access).
- **Blind Results (`audit_Nxx2 = 28`):**
  | Case | Cold Wall Time | Peak RSS (MiB) | Audit `L2` | Robin `L2` | `core_0` wRMS | `core_1` wRMS | `r<15` wRMS | `full` wRMS | `min_psi` |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `MP02` rotated ($\phi_0 = 0.73\text{ rad}$) | `172.07 s` | `672.5` | `3.023e-06` | `1.35e-08` | `2.26e-10` | `5.65e-09` | `6.77e-09` | `5.15e-09` | `1.000001` |
  | Transfer 1: aligned spin | `149.47 s` | `627.7` | `3.506e-06` | `2.38e-08` | `8.99e-10` | `6.34e-10` | `7.80e-09` | `5.98e-09` | `1.000001` |
  | Transfer 2: misaligned spin | `167.74 s` | `624.8` | `7.043e-06` | `2.73e-08` | `1.36e-09` | `3.50e-09` | `1.58e-08` | `1.20e-08` | `1.000001` |
  | Transfer 3: unequal mass ($q=3$) | `170.18 s` | `618.5` | **`8.133e-07`** | `1.67e-08` | `3.00e-10` | `1.03e-09` | **`1.68e-09`** | `1.39e-09` | `1.000001` |
  | Transfer 4: nonzero net boost | `177.58 s` | `702.9` | `2.385e-06` | `5.94e-08` | `7.73e-10` | `4.23e-10` | `4.91e-09` | `4.07e-09` | `1.000001` |
- **Field-Level $SO(2)$ Rotation Covariance (`mp02_rot` vs `mp02_fast_q6`, 50,000 3D points in $r < 15$):**
  - `rel_L2(r < 15) = 1.607e-08`, `max_abs_diff = 6.728e-10` (audit metrics match unrotated `mp02_fast_q6` to 4 significant digits).
- **Blind Firewall Sealed:** All frozen `E10`–`E12` checkpoints and metrics were logged, committed, and pushed prior to building or running `TwoPunctures`.
