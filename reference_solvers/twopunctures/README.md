# Standalone TwoPunctures spectral reference utility

This directory provides a standalone C solver (`tp_solver`) and spectral
interpolator (`tp_reader`) built verbatim from the Ansorg--Brügmann--Tichy
`TwoPunctures` single-domain spectral implementation inside `vendor/nrpy/`
(`nrpy.infrastructures.BHaH.general_relativity.TwoPunctures`).

## Provenance and licensing

- Files under `TwoPunctures/` and `BHaH_defines.h` are generated directly from
  the pinned `vendor/nrpy/` snapshot without modifying `vendor/nrpy/`:
  ```bash
  python -m pinndorama.reproducibility.generate_twopunctures \
    --output-dir reference_solvers/twopunctures
  ```
- The `TwoPunctures` core routines are licensed under the GNU Lesser General
  Public License, version 2.0 or later (see `TwoPunctures/LICENSE`).

## Build

Requires a C99 compiler and the GNU Scientific Library (`gsl-config` or
`pkg-config gsl`):

```bash
make
```

Clean all build artifacts with:

```bash
make clean
```

## Scientific conventions

1. **Right-handed $SO(3)$ axis mapping ($\det R = +1$):**
   Pinndorama and `NRPyElliptic` place puncture `0` at $(0, 0, +z_{\mathrm{Punc}})$
   and puncture `1` at $(0, 0, -z_{\mathrm{Punc}})$. Native `TwoPunctures` places
   its `plus` and `minus` punctures at $(\pm b, 0, 0)$. Both `tp_solver` and
   `tp_reader` map coordinates, momenta $\mathbf{P}_{0,1}$, and spin
   pseudovectors $\mathbf{S}_{0,1}$ via the proper cyclic rotation
   $$(X_{\mathrm{TP}}, Y_{\mathrm{TP}}, Z_{\mathrm{TP}}) = (z, x, y),$$
   preserving $\mathbf{n} \times \mathbf{S}$ and $\bar{A}_{ij}\bar{A}^{ij}$
   for arbitrary 3D puncture data.
2. **Unsmoothed spectral puncture field `u`:**
   `tp_solver` solves with `give_bare_mass = true` and writes the Chebyshev--Fourier
   coefficients `cf_v.d0` into a self-describing `TPSPEC01` binary after verifying
   `||F(v)||_inf <= newton_tol`. `tp_reader` evaluates the raw spectral correction
   field $u$ via `PunctIntPolAtArbitPositionFast` (with no puncture smoothing).
3. **Outer boundary distinction:**
   `TwoPunctures` compactifies to spatial infinity ($u(\infty) = 0$), whereas
   Pinndorama and `NRPyElliptic` impose the first-order Robin boundary condition
   $(1 + r)(r u_r + u) = 0$ at finite `AMAX` (e.g. `1e6`), which differs from
   $u(\infty) = 0$ only at $\mathcal{O}(\mathrm{AMAX}^{-2})$.

## Usage

```bash
./tp_solver \
  --output solution.bin \
  --bare-mass-0 0.5 --bare-mass-1 0.5 --zPunc 2.5 \
  --S0-z 0.2 --S1-z -0.15 \
  --npoints-A 64 --npoints-B 64 --npoints-phi 4 \
  --newton-tol 1e-12 --newton-maxit 15

./tp_reader --binary solution.bin --coords cartesian_xyz.txt --output spectral_uu.txt
```

Because Chebyshev second-derivative float64 roundoff scales as $\mathcal{O}(N^2 \epsilon_{\mathrm{mach}})$
and floors `||F(v)||_inf` near `1e-14`–`1e-13` for $N \ge 48$, `--newton-tol`
defaults to `1e-12`. `tp_reader` uses the exact same CLI and `# x y z uu` output
table format as `nrpyell_reader`.
