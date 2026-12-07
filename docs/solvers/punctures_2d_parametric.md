# Parametric 2D SinhSymTP PINN

This is the publication-facing equal-spin solver. Its third network input,
`equal_spin_sz`, is the raw Bowen-York component `S_z`; every source evaluation
sets `S0_z = S1_z = equal_spin_sz`. P001 samples that input at 80 cell centers
over `[-0.2, 0.2]`.

The float64 `w40d4` network consumes `[xx0, xx1, equal_spin_sz]`. Its output is

```text
u = raw_network_output / sqrt(1 + r_sph^2).
```

Training minimizes the regularized Hamiltonian residual `J R_H`, lower/upper
theta scalar-parity terms, and the scaled outer Robin condition. Adam is a
warm-up for the same full loss subsequently refined by the vendored SSBroyden
implementation.

## Sampling convention

P001 uses a `128x64` cell-centered spatial grid, matching fixed-parameter 2D:

```text
q_j = q_min + (j+0.5)*(q_max-q_min)/N, j=0,...,N-1
xx0 in [0, 1]
xx1 in [0, pi]
```

Cell centers exclude the coordinate-singular endpoints even though the
configured domain is no longer truncated. Singleton grids use the interval
midpoint. All sample counts must be positive.

Polar matching uses cell-centered radial samples and offsets `delta` centered
on `[0,0.1]`, so `0 < delta < 0.1`. The offset lower bound is always zero,
independently of the residual polar interval. The outer Robin samples retain
`xx0=1` and use cell-centered polar angles. Custom domain bounds remain
supported; the outer boundary is at the configured `xx0_max`.

Spin sampling is unchanged:
`S_j = S_min + (j+0.5)*(S_max-S_min)/N_S`. Each residual, parity, or outer
spatial sample is repeated at every spin value, with spin varying fastest
in the flattened Cartesian product. P001 still uses 80 spin samples; the
architecture, physics, loss operators/weights, and optimizer schedule are
unchanged. This sampling alignment alone does not establish improved
convergence; that requires a controlled training comparison.

## Historical models and configuration migration

New training requires TOML `schema_version = 3` and
`sampling = "cell_centered"` in **both** `[collocation]` and
`[parameter.equal_spin_sz]`. Older configuration schemas and other spatial
sampling policies are rejected. There is no legacy training mode.

Historical P001 results used endpoint-inclusive spatial samples on
`xx0 in [9e-4,1]` and `xx1 in [1e-5,pi-1e-5]`. Their polar matching samples
included the radial endpoints and offsets on `[1e-5,0.1]`; their outer angles
included the truncated polar endpoints. Only their spin samples were cell
centered. Do not reinterpret those results as training on the new grid.
Reproducing historical training requires the earlier code and configuration
revision, rather than simply updating its schema number.

Checkpoint schema remains **1**. Existing compatible NPZ checkpoints remain
evaluable with a current configuration matching their immutable model and
physics fields: loading does not modify their metadata or predictions.
New checkpoints record the sampling rule in `collocation`, domain bounds,
and the parent checkpoint hash when applicable.

Continuation remains supported, with fresh optimizer state. A warning is
printed when the predecessor lacks spatial sampling metadata, records a
different sampling rule, or has different spatial/parity bounds. Such a run
uses the newly configured cell-centered grid; it is not an exact historical
restart.

## Train and continue

```bash
python -m pinndorama.solvers.punctures_2d_parametric.train \
  --config configs/punctures_2d_parametric/P001_w40d4.toml \
  --output-dir /path/to/run

python -m pinndorama.solvers.punctures_2d_parametric.train \
  --config configs/punctures_2d_parametric/P001_w40d4.toml \
  --output-dir /path/to/continued-run \
  --resume-checkpoint /path/to/run/checkpoint_final.npz
```

The only optional overrides are `--Nxx0`, `--Nxx1`,
`--equal-spin-sz-points`, `--seed`, `--adam-steps`, and
`--ssbroyden-steps`. Physics, geometry, loss, architecture, and output ansatz
are controlled by the checked-in TOML file.

`Nxx0` and `Nxx1` count native-coordinate PINN collocation samples; they do
not include finite-difference ghost zones. `equal_spin_sz_points` separately
counts samples along the physical parameter axis and is not `Nxx2`.

Checkpoints are atomic `.npz` files with ten float64 arrays (`leaf_000` through
`leaf_009`) alternating Equinox-layout dense weights and biases, plus UTF-8 JSON
metadata stored as `uint8` under `metadata_json`. Continuing a run validates
the immutable physical and model fields and records the SHA-256 hash of the
parent checkpoint. Continuation deliberately initializes a fresh optimizer,
so optimizer and collocation settings may change. Pickle checkpoints are
intentionally unsupported.

## Evaluate

Supply a text file containing native `xx0 xx1` columns (or an NPZ containing
exactly the arrays `xx0` and `xx1`):

```bash
python -m pinndorama.solvers.punctures_2d_parametric.evaluate \
  --config configs/punctures_2d_parametric/P001_w40d4.toml \
  --checkpoint /path/to/checkpoint_final.npz \
  --equal-spin-sz 0.1 \
  --coords /path/to/native_coords.txt \
  --output /path/to/prediction.txt
```

The evaluator checks both checkpoint/config compatibility and the declared
equal-spin range. It never searches for checkpoints or reference data.

## Source expressions

`nrpy_expression_builder.py` constructs the axisymmetric SinhSymTP expressions
from the repository's pinned upstream `vendor/nrpy/` snapshot. The fixed source fields
are the two bare masses, `zPunc`, momenta, and transverse spins. The two axial
spin components are supplied only through `equal_spin_sz`.

The shared SSBroyden runtime and its Optimistix dependency are documented in
`vendor/ssbroyden/VENDORED_FROM.md`.
