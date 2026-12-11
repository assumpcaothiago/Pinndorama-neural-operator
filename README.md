# Pinndorama

Pinndorama is a physics-informed neural network (PINN) code for constructing
binary black hole puncture initial data. It solves the Hamiltonian constraint
by training on the governing equation and boundary conditions, without
reference solutions as training data or an approximate analytical guiding
solution. The implementation uses JAX for automatic differentiation and GPU
execution, combining Adam with self-scaled Broyden (SSBroyden) optimization.

This repository accompanies *Binary Black Hole Puncture Initial Data with
Physics-Informed Neural Networks*. It includes the four problems studied in
the paper: one-dimensional validation, axisymmetric and fully three-dimensional
binary punctures, and a parametric network used to initialize hyperbolic
relaxation. Source code, configurations, and evaluation tools are included;
trained networks, numerical reference data, and paper figures are not bundled.

## Installation

Use Python 3.11 or 3.12. From a terminal:

```bash
git clone https://github.com/assumpcaothiago/Pinndorama.git
cd Pinndorama
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Linux x86-64, installation includes JAX and its CUDA 12 runtime libraries.
A compatible NVIDIA driver is still required for GPU execution. SSBroyden and
its Optimistix dependency are bundled. See the [GPU setup guide](docs/gpu-jax.md)
for device checks and environment configuration.

## Paper Examples

The examples below use four hidden layers with 40 neurons each, `tanh`
activations, and double-precision arithmetic. Run the commands from the
repository root. These are full training runs, not quick installation tests.
Physical parameters and training settings are specified in the TOML files;
resolution, seed, and optimization-step limits can be overridden on the command
line. `Nxx0`, `Nxx1`, and `Nxx2` count samples in the native coordinate directions.

### One-Dimensional Validation

The spherical test problem has a known exact solution. The paper compares a
first-order Robin condition at the outer endpoint with a second-order condition
over `r > 1000`, including the endpoint. These commands use 96 collocation
points and seed 518, as in the single-resolution figures:

```bash
python -m pinndorama.solvers.toy_problem_1d.train --config configs/toy_problem_1d/T007_w40d4_first_order_endpoint.toml --Nxx0 96 --seed 518 --output-dir runs/1d_first_order
python -m pinndorama.solvers.toy_problem_1d.train --config configs/toy_problem_1d/T007_w40d4_second_order_band.toml --Nxx0 96 --seed 518 --output-dir runs/1d_second_order
```

See the [1D guide](docs/solvers/toy_problem_1d.md) for boundary conditions and
error evaluation.

### Axisymmetric Binary-Puncture Initial Data

This example uses equal bare masses, unequal axial spins, and vanishing linear
momenta. The command selects the paper's highest spatial resolution,
`380x380`, with seed 503:

```bash
python -m pinndorama.solvers.punctures_2d.train --config configs/punctures_2d/C004_square_w40d4.toml --Nxx0 380 --Nxx1 380 --seed 503 --output-dir runs/2d_axisymmetric
```

See the [axisymmetric guide](docs/solvers/punctures_2d.md) for training and
comparison with NRPyElliptic.

### Three-Dimensional Binary-Puncture Initial Data

The GW150914-like example has unequal masses and spins, with orbital momenta.
Initial training uses a uniform `256x256x16` native-coordinate grid, 10,000 Adam
steps, and 50,000 steps of SSBroyden stage 1. Stage 2 retains the network
parameters and performs another 50,000 SSBroyden steps with denser radial
sampling in the inner region, keeping the total number of points unchanged:

```bash
python -m pinndorama.solvers.punctures_3d.train --config configs/punctures_3d/C04.toml --output-dir runs/3d_stage1
python -m pinndorama.solvers.punctures_3d.train --config configs/punctures_3d/C05.toml --output-dir runs/3d_stage2 --resume-checkpoint runs/3d_stage1/checkpoint_final.npz
```

Both stages use seed 503; stage 2 does not reinitialize the network or repeat
Adam. See the [3D guide](docs/solvers/punctures_3d.md) for the sampling and
continuation settings.

### Parametric Initial Data

The parametric axisymmetric network takes the common puncture spin as an
additional input. The configuration uses a `128x64` spatial grid and 80 spin
samples over `[-0.2, 0.2]`. Spin denotes the physical Bowen--York component,
not the dimensionless spin parameter.

```bash
python -m pinndorama.solvers.punctures_2d_parametric.train --config configs/punctures_2d_parametric/P001_w40d4.toml --output-dir runs/2d_parametric
```

The paper demonstrates using a network prediction as an initial guess for
NRPyElliptic. See the [parametric guide](docs/solvers/punctures_2d_parametric.md)
and [reference-solver overview](reference_solvers/nrpyelliptic/README.md).

## Evaluating Solutions

Each run writes `checkpoint_final.npz` in its output directory. The 1D solver
can be compared with its analytic solution; puncture solutions are compared
with NRPyElliptic using nine-point interpolation in each coordinate direction
and a volume-weighted relative L2 error.

The [reproducibility guide](docs/reproducibility.md) explains checkpoint
evaluation, reference-data validation, and error norms. The
[technical reference](docs/technical_reference.tex) gives the equations,
sampling rules, losses, and optimizer details.

## Sharing plots and files

When sharing a plot or any other file, include its full filesystem path as
copyable text alongside the clickable link. This lets the recipient open the
file even when their terminal cannot follow the link.

## Development and Dependencies

Solver code is under `src/pinndorama/`, configurations under `configs/`,
reference solvers under `reference_solvers/`, and tests under `tests/`.
Install the test dependencies with `python -m pip install -e '.[test]'`
and run `python -m pytest` from the repository root.

NRPy and SSBroyden are bundled as pinned source snapshots. Their versions,
local changes, and licenses are documented in
[NRPy provenance](vendor/nrpy/VENDORED_FROM.md) and
[SSBroyden provenance](vendor/ssbroyden/VENDORED_FROM.md). The SSBroyden add-on
and nested Optimistix code use Apache-2.0; these component licenses do not
assign a broader project license.
