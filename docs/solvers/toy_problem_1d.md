# One-dimensional spherical toy solver

This solver is a compact manufactured test for the nonlinear elliptic training
workflow. The unknown is a spherically symmetric field $u(r)$, and the
positive mass $m$ is selected in the TOML configuration. It is not a neural
network input, so each checkpoint represents one fixed value of $m$.

## Equation and manufactured solution

The prescribed exact solution and background are

$$
u_{\mathrm{exact}}(r)=\frac{2m(1+r)}{r^2+2r+2},
\qquad
\psi(r)=1+\frac{m}{2r}.
$$

For a spherical scalar,

$$
\nabla^2u=u_{rr}+\frac{2}{r}u_r,
$$

and the nonlinear problem is

$$
u_{rr}+\frac{2}{r}u_r
+\frac18 A(r)[\psi(r)+u(r)]^{-7}=0.
$$

The source is constructed from the exact solution:

$$
A(r)=
\frac{m(r^2+6r+6)
[2r(r^2+2r+2)+m(5r^2+6r+2)]^7}
{4r^7(r^2+2r+2)^{10}}.
$$

Although $A$ and $\psi$ are separately singular at the origin, their
combination in the equation is finite. Training evaluates it in the equivalent
form

$$
N(r,u,m)=\frac18A(\psi+u)^{-7}
=\frac{4m(r^2+6r+6)
[2r(r^2+2r+2)+m(5r^2+6r+2)]^7}
{(r^2+2r+2)^{10}[m+2r(1+u)]^7}.
$$

No exact-solution values are supplied to the optimizer. The exact expression
is used only by tests and checkpoint evaluation.

## Native coordinates and loss

The network receives one native SinhSpherical coordinate $xx0$. The physical
radius is the NRPy map

$$
r(xx0)=\mathrm{AMPL}
\frac{\sinh(xx0/\mathrm{SINHW})}{\sinh(1/\mathrm{SINHW})},
\qquad 0\leq xx0\leq1.
$$

`Nxx0` counts uniform cell centers in this native coordinate; it is a PINN
collocation count and has no ghost zones. Analytic derivatives of the map
transform JAX derivatives from `xx0` to $r$.

The interior term is regularized by two powers of radius:

$$
r^2R=r^2 u_{rr}+2r u_r+r^2N(r,u,m).
$$

This reproduces the stronger far-field weighting used by the archived 1D JAX
experiment: the loss averages $(r^2R)^2$ over the native collocation grid.

The remaining loss terms impose

$$
u_r(0)=0,
$$

The outer loss has two independent configuration choices. The condition may
be the first-order Robin operator

$$
(1+r)(r u_r+u)=0,
$$

or the second-order Robin operator

$$
r^3\left(u_r+\frac{u}{r}\right)-2m=0.
$$

Set `outer_boundary_condition` to `first_order_robin` or
`second_order_robin`. Independently, set `outer_boundary_region` to
`endpoint` to evaluate the condition only at `xx0 = 1`, or to `radial_band`
to evaluate it at all cell-centered samples satisfying
`r > outer_boundary_r_min` and at the explicit endpoint. The physical cutoff
is required only for `radial_band` and must lie strictly between zero and
`AMPL`. Exactly one condition and one region are active in a run.

The checked configuration uses:

```toml
[loss]
outer_boundary_condition = "second_order_robin"
outer_boundary_region = "radial_band"
outer_boundary_r_min = 1.0e3
outer_boundary_weight = 1.0
```

The model uses the same smooth falloff as the puncture solvers,

$$
u=\frac{\mathrm{NN}(xx0)}{\sqrt{1+r^2}}.
$$

The second-order condition follows from

$$
u(r)=\frac{C}{r}-\frac{2m}{r^2}+\mathcal{O}(r^{-3}).
$$

It is asymptotic rather than an exact finite-radius identity, so its residual
is small but nonzero at the inner edge of the band. The first-order Robin
condition cancels the leading $C/r$ term but does not enforce the known
$-2m/r^2$ coefficient. Applying either operator over a band provides
information about the tail shape instead of constraining only one outer point.
The leading coefficient $C$ is never supplied to training.

## Training and continuation

```bash
python -m pinndorama.solvers.toy_problem_1d.train \
  --config configs/toy_problem_1d/T001_w40d4.toml \
  --output-dir runs/T001_w40d4
```

The allowed overrides are `--Nxx0`, `--seed`, `--adam-steps`, and
`--ssbroyden-steps`. Physics, geometry, architecture, loss definitions, and
optimizer tolerances remain in TOML. Adam is followed by the same pinned
SSBroyden runtime used by the puncture solvers.

Continuation uses a versioned NPZ checkpoint:

```bash
python -m pinndorama.solvers.toy_problem_1d.train \
  --config configs/toy_problem_1d/T001_w40d4.toml \
  --output-dir runs/T001_continued \
  --adam-steps 0 \
  --resume-checkpoint runs/T001_w40d4/checkpoint_final.npz
```

Changing `m`, the SinhSpherical geometry, architecture, dtype, or output
ansatz makes a checkpoint incompatible. Collocation and optimizer-stage
settings and the loss definition may change on continuation. The command above
uses the existing checkpoint as the initial model and applies only SSBroyden
refinement under the condition and region selected by the current TOML. For
example, changing `outer_boundary_condition` to `first_order_robin` and
`outer_boundary_region` to `endpoint` switches to the earlier endpoint loss;
in that case remove `outer_boundary_r_min` because endpoint mode does not use a
cutoff.

## Evaluation

Supply a one-column text file of native `xx0` values, or an NPZ containing
exactly an `xx0` array:

```bash
python -m pinndorama.reproducibility.evaluate toy-problem-1d \
  --config configs/toy_problem_1d/T001_w40d4.toml \
  --checkpoint runs/T001_w40d4/checkpoint_final.npz \
  --coords /path/to/xx0.txt \
  --output /path/to/toy_values.txt
```

The output columns are `xx0`, `r`, `u_nn`, `u_exact`, `absolute_error`, and
`relative_error`.

Plot the pointwise relative error against physical radius on logarithmic axes:

```bash
python -m pinndorama.solvers.toy_problem_1d.plot_error \
  --input /path/to/toy_values.txt \
  --output /path/to/toy_relative_error.png
```

The plotter omits samples with zero radius, zero relative error, or nonfinite
values because they cannot be represented on logarithmic axes. It does not
modify the evaluator's text output.

## Relative-L2 convergence analysis

Evaluate one checkpoint, multiple explicit checkpoint files, or every
`checkpoint_final.npz` below one or more directories on a new cell-centered
grid:

```bash
python -m pinndorama.solvers.toy_problem_1d.relative_l2 \
  --Nxx0 8192 \
  --output /path/to/relative_l2.tsv \
  /path/to/run-or-campaign-directory
```

Here `--Nxx0` is the evaluation resolution. It is independent of the
collocation resolution stored in each checkpoint. The output records both as
`evaluation_Nxx0` and `training_Nxx0`.

The command reports how many checkpoints were found and prints progress for
each evaluation, including its training resolution, seed, and relative error.
Pass `--quiet` to suppress these progress messages in automated workflows.

To evaluate every checkpoint at the exact cell-centered points used for its
training resolution, replace `--Nxx0 8192` with `--use-training-points`:

```bash
python -m pinndorama.solvers.toy_problem_1d.relative_l2 \
  --use-training-points \
  --output /path/to/relative_l2_training_points.tsv \
  /path/to/run-or-campaign-directory
```

In this mode, `evaluation_Nxx0` equals `training_Nxx0` in every output row.
The unweighted normalized relative norm is otherwise unchanged.

The reported `relative_l2_w1` is the unweighted discrete relative norm on the
uniform native-coordinate grid,

$$
\epsilon_{L^2,w=1}
=
\left[
\frac{\sum_i \left(u_{\rm NN}(\mathrm{xx}_{0,i})
                         -u_{\rm exact}(\mathrm{xx}_{0,i})\right)^2}
     {\sum_i u_{\rm exact}(\mathrm{xx}_{0,i})^2}
\right]^{1/2}.
$$

It is a normalized RMSE in computational-coordinate space, not a
physical-volume-weighted spherical norm. All checkpoints in one invocation
must share the same coordinate map, physical parameters, output transform,
and native-coordinate interval so their errors are directly comparable.

Plot all seed values together with the mean, median, and interquartile range:

```bash
python -m pinndorama.solvers.toy_problem_1d.plot_relative_l2_convergence \
  --input /path/to/relative_l2.tsv \
  --output-prefix /path/to/relative_l2_convergence
```

This writes `.png` and `.pdf` figures plus a `_summary.tsv` table containing
the run count, seed count, mean, median, standard deviation, extrema, and
quartiles at each training resolution.

## Pointwise error by training resolution

To inspect where the solution error is concentrated, select one seed and
several training resolutions and evaluate all of them on the same independent
cell-centered grid:

```bash
python -m pinndorama.solvers.toy_problem_1d.plot_pointwise_relative_error \
  --resolutions 80,152,224,296,380 \
  --seed 503 \
  --evaluation-Nxx0 760 \
  --output-prefix /path/to/pointwise_relative_error_seed503 \
  /path/to/campaign-directory
```

The command produces log-log `.png` and `.pdf` figures, a wide `.tsv` table
containing the exact solution, each NN solution, and each pointwise relative
error, and a `.json` provenance record with checkpoint paths and SHA-256
hashes. Optional `--r-min` and `--r-max` arguments restrict the plotted radial
range without changing the common evaluation table. Exactly one checkpoint
must match each requested `(training resolution, seed)` pair.

To compare checkpoints that have the same training resolution, supply each
checkpoint explicitly with a unique plot label instead of using resolution
selection:

```bash
python -m pinndorama.solvers.toy_problem_1d.plot_pointwise_relative_error \
  --curve "wide, second-order=/path/to/wide-second/checkpoint_final.npz" \
  --curve "wide, first-order=/path/to/wide-first/checkpoint_final.npz" \
  --curve "small, second-order=/path/to/small-second/checkpoint_final.npz" \
  --curve "small, first-order=/path/to/small-first/checkpoint_final.npz" \
  --evaluation-Nxx0 760 \
  --output-prefix /path/to/labeled_pointwise_comparison
```

Labeled comparison mode preserves argument order in the legend and output
table. It cannot be combined with positional inputs, `--resolutions`, or
`--seed`. All checkpoints must share the same geometry, physics, ansatz, and
native coordinate interval.

## Multi-stage sequential cascade

For high-precision local solves, the 1D solver also supports a sequential
multi-stage additive cascade (`schema_version = 5` TOML configurations and
`schema_version = 2` atomic NPZ checkpoints) while solving the exact same
governing equation, `SinhSpherical` map, `smooth_inverse_radius` ansatz,
origin regularity condition, and configured outer Robin operator.

### Formulation and numerical optimizations

1. **Cancellation-free algebraic operators:** Under
   $u(r) = f_{\mathrm{raw}}(xx0) / \sqrt{1 + r^2}$, expanding $(r^2 u_r)_r$
   analytically cancels the large-radius $\pm 2 r^4 f (1 + r^2)^{-5/2}$ and
   $\pm r^3 f_r (1 + r^2)^{-3/2}$ terms before floating-point evaluation:

   $$
   r^2 R = \frac{r^2}{\sqrt{1 + r^2}} f_{rr}
   + \frac{2 r}{(1 + r^2)^{3/2}} f_r
   - \frac{3 r^2}{(1 + r^2)^{5/2}} f
   + r^2 N(r, u, m),
   $$

   with matching cancellation-free forms for the first- and second-order outer
   Robin residuals and vectorized analytic second-order native-coordinate jets
   $(f, f_{,0}, f_{,00})$.

2. **Residual-scaled additive stages:** The raw field is represented as a sum of
   sequentially frozen neural stages on $z = 2\,xx0 - 1 \in [-1, 1]$:

   $$
   f_{\mathrm{raw}}^{(K)}(xx0)
   = \sum_{k=0}^{K-1} \varepsilon_k \, W_k \Phi_k(xx0; \theta_k),
   \qquad
   u^{(K)}(xx0) = \frac{f_{\mathrm{raw}}^{(K)}(xx0)}{\sqrt{1 + r(xx0)^2}}.
   $$

   Each stage $k$ precomputes the cumulative base jets of frozen stages
   $0 \ldots k-1$ once on its collocation grid, sets $\varepsilon_k$ from the
   equation-residual RMS of stage $k-1$ on a dense native spectrum grid, and
   steps spatial sharpness $\omega_k$ and collocation count `Nxx0` upward
   across stages (`rf_tanh` or 2-hidden-layer `tanh` bases).

3. **Ansatz-balanced scale-free weighting (`residual_weighting`):** Because
   $r^2 R[\delta f / \sqrt{1 + r^2}] \propto \frac{\mathrm{SINHW}^2}{r}(\delta f_{,00} - \delta f_{,0}/\mathrm{SINHW})$
   decays by $1/r$ toward $r = \mathrm{AMPL}$, setting
   `loss.residual_weighting = "ansatz_balanced"` multiplies interior rows by
   $\sqrt{1 + r^2}$ and normalizes `second_order_robin` boundary rows by their
   characteristic $f_{,0}$ sensitivity so near-origin and far-field modes carry
   balanced $\mathcal{O}(1)$ weight. Setting `residual_weighting = "unweighted"`
   disables this scaling for ablation studies.

4. **Variable-Projection + Levenberg-Marquardt and midpoint anti-aliasing:**
   Nonlinear stages (`freeze_trunk = false`) run SVD Variable Projection
   warm-start, column-scaled Levenberg-Marquardt (`optimizer = "varpro_lm"`) or
   vendored SSBroyden (`optimizer = "ssbroyden"`), and a final SVD readout
   polish. Frozen-trunk refinement stages (`freeze_trunk = true`,
   `optimizer = "varpro"`) solve exact analytical-Jacobian SVD Gauss-Newton
   steps with a per-stage float64 amplitude guard (`max_stage_amplitude`) and
   an equation-only disjoint midpoint holdout guard (`anti_alias_guard = true`).
   No exact-solution values enter training or stage selection.

### Multi-stage training and evaluation

Checked-in six-stage configurations live under `configs/toy_problem_1d/`:

- `configs/toy_problem_1d/T008_multistage_6stage.toml` (`second_order_robin`
  at `endpoint`)
- `configs/toy_problem_1d/T009_multistage_first_order_endpoint.toml`
  (`first_order_robin` at `endpoint`)

They use the same training, evaluation, relative-$L^2$, and pointwise comparison
interfaces as the single-stage configurations:

```bash
python -m pinndorama.solvers.toy_problem_1d.train \
  --config configs/toy_problem_1d/T008_multistage_6stage.toml \
  --output-dir runs/T008_multistage_6stage

python -m pinndorama.solvers.toy_problem_1d.relative_l2 \
  --Nxx0 8192 \
  --output runs/T008_multistage_6stage/relative_l2.tsv \
  runs/T008_multistage_6stage/checkpoint_final.npz
```

When `training.save_stage_checkpoints = true`, each intermediate stage is saved
to `checkpoint_stage_00.npz`, `checkpoint_stage_01.npz`, etc., alongside
`checkpoint_final.npz`, allowing direct stage-by-stage comparisons against
single-stage checkpoints via `relative_l2` and `plot_pointwise_relative_error --curve`.
