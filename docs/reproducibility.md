# Reproducibility tools

This directory contains cluster-neutral plumbing shared by the four solvers.
It does not contain checkpoints, NRPy solution binaries, plots, or paper
results.

## Reference metadata

An NRPy solution header records grid geometry but not every Bowen-York source
parameter. Every comparison therefore requires an authenticated TOML stored in
the same directory as the supplied binary:

```bash
python -m pinndorama.reproducibility.create_reference \
  --binary /path/to/NRPYELL_solution.bin \
  --solver-config configs/punctures_3d/C04.toml \
  --output /path/to/NRPYELL_solution.reference.toml
```

For a fixed member of the parametric family, additionally pass raw Bowen-York
`--equal-spin-sz VALUE`. The generated TOML records the binary SHA-256,
SinhSymTP geometry, and complete physical source configuration. It is rejected
if it is moved away from its binary, if the digest changes, if its geometry
differs from the geometry encoded in the `NRPYELL3` header, or if the supplied
solver configuration describes a different problem.

## Canonical comparison

Build the only active interpolation reader:

```bash
make -C reference_solvers/nrpyelliptic/READER_nrpyelliptic_conformally_flat
```

Evaluate an explicit user-supplied checkpoint through the shared dispatcher.
For example, the 3D form consumes three-column native `xx0 xx1 xx2`
coordinates (or an NPZ containing exactly those three named arrays):

```bash
python -m pinndorama.reproducibility.evaluate punctures-3d \
  --config configs/punctures_3d/C04.toml \
  --checkpoint /path/to/run/checkpoint_final.npz \
  --coords /path/to/native_xx.txt \
  --output /path/to/checkpoint_values.txt
```

The `punctures-2d` form uses `configs/punctures_2d/C002_w40d4.toml`
and two-column native coordinates. The `punctures-2d-parametric` form uses
`configs/punctures_2d_parametric/P001_w40d4.toml` and additionally requires
`--equal-spin-sz VALUE`. All evaluator output tables end in the `u_nn` column.

Supply the corresponding Cartesian points to the NRPy reader and comparison
command, preserving the same row order:

```bash
python -m pinndorama.reproducibility.compare \
  --nrpy-binary /path/to/NRPYELL_solution.bin \
  --reference-config /path/to/NRPYELL_solution.reference.toml \
  --solver-config configs/punctures_3d/C04.toml \
  --coords /path/to/cartesian_xyz.txt \
  --nn-values /path/to/checkpoint_values.txt \
  --volume-weights /path/to/quadrature_weights.txt \
  --output /path/to/comparison.json
```

The reader always uses the fixed tensor-product 9-point stencil. The reported
metric is

```text
sqrt(sum_i w_i (u_NN_i - u_NRPy_i)^2 / sum_i w_i u_NRPy_i^2).
```

Weights are explicit so structured native grids and deliberately selected
point sets cannot be mixed silently. Plotting is intentionally downstream of
these explicit files; there are no cluster paths or bundled paper artifacts.

## Standalone TwoPunctures spectral reference

For spectral-precision validation beyond finite-difference and 9-point
interpolation floors, Pinndorama also provides a standalone `TwoPunctures`
solver and spectral reader under `reference_solvers/twopunctures/`, generated
verbatim from `vendor/nrpy/` without modifying `vendor/nrpy/`:

```bash
make -C reference_solvers/twopunctures
```

Generate an authenticated `TPSPEC01` spectral-coefficient binary and adjacent
`.tp_reference.toml` sidecar for any fixed (or parametric with
`--equal-spin-sz`) solver configuration:

```bash
python -m pinndorama.reproducibility.twopunctures \
  --solver-config configs/punctures_2d/C005_multistage_5stage.toml \
  --output /path/to/tp_64x64x4.bin \
  --npoints-A 64 --npoints-B 64 --npoints-phi 4 \
  --newton-tol 1e-12 --newton-maxit 15
```

Because Chebyshev second-derivative float64 roundoff floors `||F(v)||_inf` near
`1e-14`–`1e-13` for $N \ge 48$, `--newton-tol` defaults to `1e-12`.

Compare evaluated checkpoint predictions against the spectral binary with the
same volume-weighted relative-$L^2$ metric:

```bash
python -m pinndorama.reproducibility.compare_twopunctures \
  --tp-binary /path/to/tp_64x64x4.bin \
  --solver-config configs/punctures_2d/C005_multistage_5stage.toml \
  --coords /path/to/cartesian_xyz.txt \
  --nn-values /path/to/checkpoint_values.txt \
  --volume-weights /path/to/quadrature_weights.txt \
  --output /path/to/tp_comparison.json
```

Two scientific details are explicit in this workflow:

- **Right-handed $SO(3)$ axis mapping ($\det R = +1$):** Pinndorama and
  `NRPyElliptic` place punctures `0` and `1` at $(0, 0, \pm z_{\mathrm{Punc}})$,
  whereas `TwoPunctures` places its `plus` and `minus` punctures at $(\pm b, 0, 0)$.
  Both `tp_solver` and `tp_reader` apply the cyclic proper rotation
  $(X_{\mathrm{TP}}, Y_{\mathrm{TP}}, Z_{\mathrm{TP}}) = (z, x, y)$ to query
  coordinates, momenta $\mathbf{P}_{0,1}$, and spin pseudovectors $\mathbf{S}_{0,1}$,
  preserving $\mathbf{n} \times \mathbf{S}$ and $\bar{A}_{ij}\bar{A}^{ij}$ in full 3D.
- **Outer boundary:** `TwoPunctures` compactifies to spatial infinity ($u(\infty) = 0$),
  whereas Pinndorama and `NRPyElliptic` enforce the first-order Robin condition at
  finite `AMAX` (e.g., `1e6`), introducing only an $\mathcal{O}(\mathrm{AMAX}^{-2})$
  boundary difference.

See [gpu-jax.md](gpu-jax.md) before installing a GPU-enabled JAX wheel.
