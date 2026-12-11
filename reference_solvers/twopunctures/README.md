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
2. **Unsmoothed spectral puncture field `u`.**
   `tp_solver` accepts either a bare-mass pair or two individual target ADM
   masses. It writes the Chebyshev--Fourier coefficients `cf_v.d0` and the
   actual bare masses into a `TPSPEC01` binary after verifying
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

For a target-mass solve, replace the two bare-mass arguments with
`--target-adm-0 0.55 --target-adm-1 0.45`. The driver starts with zero
regular field and bare masses equal to the targets. It evaluates the
spectral field at the two foci and updates both bare masses using
$M_i=(1+u_i)m_i+m_0m_1/(2D)$ with full separation $D=2b$. At the updated
masses it advances the field with the pinned TwoPunctures Newton routine.
It checks each final mass against `--adm-tol` and the equation against
`--newton-tol` before publishing the binary. `--adm-maxit` and
`--newton-maxit` bound the total numbers of mass updates and field Newton
steps. The standalone target-mode loop lives in `TP_target_solve.c`.

For slowly converging target masses, `--adm-anderson` extrapolates the
field using the last two Newton proposals. Each proposal receives its own
two algebraic bare masses. The driver accepts extrapolation only when it
reduces the maximum nonlinear residual compared with the ordinary proposal.
Both ADM and field tolerances still govern termination. The option and
the exact command are also available in the PN reference driver and its report.

For systems with strong field–mass feedback, `--adm-secant` solves the
field to `--newton-tol` at each candidate pair of bare masses. It then
updates both masses with a two-dimensional Broyden approximation to the
derivative of the recovered ADM masses with respect to the bare masses.
Masses and errors are normalized by their respective targets. Individual
updates are limited to half the current mass. It begins at the same cold
initial field and target masses, and checks the same final tolerances.

For resolution studies, `--initial-tp-binary FILE` initializes a target
solve from an independently converged TwoPunctures binary for the same
separation, momenta, spins and target ADM masses. Each resolution may stay
fixed or increase. The driver zero-pads the Chebyshev and real Fourier
coefficients of the compactified field, adjusts the Fourier Nyquist weight,
and applies the native inverse transforms on the requested grid. It starts
with the parent bare masses and solves the full fine-grid coupled equations.
When using `pinndorama.reproducibility.pn_reference`, also pass
`--initial-tp-reference FILE` for the parent sidecar. This authenticates
the PN case and parent target report and records the parent file digests in
the new target report. Use distinct input and output paths.

Because Chebyshev second-derivative float64 roundoff scales as $\mathcal{O}(N^2 \epsilon_{\mathrm{mach}})$
and floors `||F(v)||_inf` near `1e-14`–`1e-13` for $N \ge 48$, `--newton-tol`
defaults to `1e-12`. `tp_reader` uses the exact same CLI and `# x y z uu` output
table format as `nrpyell_reader`.
