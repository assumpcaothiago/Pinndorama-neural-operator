# Signed momentum response of an isolated spinning puncture

This optional forward field predicts the first derivative of an isolated spinning puncture with respect to its linear momentum. Each hole uses its own spin magnitude, the actual quasi-circular NRPyPN momentum, and the regular field from the [isolated-spin operator](isolated_spin.md). The fitted response uses the full spin strength through `|χ| = 0.9`. The approximation is first order in momentum.

## Train and load the response

Use a frozen, equation-trained isolated-spin checkpoint for the background. Set `isolated_checkpoint` and `boost_output` to explicit paths.

```bash
python -m pinndorama.solvers.punctures_3d.pn_isolated_boost_train \
  --config configs/punctures_3d/GWJ057_isolated_boost.toml \
  --isolated-checkpoint "$isolated_checkpoint" --output-dir "$boost_output"
```

The trainer fits the differentiated Hamiltonian on 100 compact radial cell centers and 28 Gauss–Legendre polar nodes at each of 31 spin magnitudes. It checks the fit on a shifted 139×41 grid and at the 30 intermediate spin parameters. The radial tanh features are fixed, with even dependence on spin magnitude. A float64 JAX QR/SVD least-squares solve determines the 120 readouts at each spin. All model parameters and the training configuration and background digests are in `checkpoint_final.npz`. `training.json` records the elapsed time, ranks and equation residuals.

`pn_isolated_boost.load(path)` returns `(kernel, metadata, sha256)`. A composite checkpoint can use `pack` and `unpack` to embed and restore the numerical arrays, and compare `metadata['isolated_sha256']` with its isolated-spin source. For a `PNCase` with momenta, construct `isolated_prefix` from the same physical inputs, then call `pn_isolated_boost.prepare(cfg, kernel, isolated_prefix, case)`. The returned field supplies `point`, `rings`, `focus` and `grid_state`. Add it to the frozen binary field and recover both bare masses from the total focal values. The optional component needs the binary's momentum and spin vectors at inference.

## Source and coordinate conventions

In unit-bare coordinates, write the isolated conformal factor as `ψ` and the stationary spin term in the Hamiltonian as `F_s = 9 |S|² (1−μ²) / (4 r⁶ ψ⁷)`. At zero momentum the first-order correction `v` satisfies

\[
\Delta v - 7(F_s/\psi)v = -\frac{9\,\boldsymbol n\cdot(\boldsymbol P\times\boldsymbol S)}{4 r^5\psi^7}.
\]

The field is odd under reversal of `P` or `S` at fixed `|S|`. The derivative of the isolated field at its own focus vanishes, preserving the target isolated ADM mass at this order. The angular readout uses `(n·(P×S)) P′ℓ(μ)` for odd degrees from one through eleven. Its radial coordinate `s = r/(r+1/2)` covers the whole half-line, and Kelvin inversion maps `s` to `1−s`. The momentum source breaks the pure-spin field's inversion symmetry, so the trunk can represent different values at reciprocal radii. Each multipole behaves as `r^ℓ` at the center and `r^(−ℓ−1)` at infinity. The Laplacian and physical outer Robin response are included in the binary interface.

For target mass `M`, constant background `C` and isolated bare fraction `b`, the decoder radius is `C² r/(M b)`. The unit-bare linear momentum and spin are `P/(M b C²)` and `S/(M b)²`. The physical field contribution is `C` times the corresponding dimensionless response. The solver uses its established heavy/light Cartesian signs. Opposite spins therefore yield opposite signed fields even when the original spin-even field is identical. The resulting dipole decays quadratically with radius. The binary mass monopole and the effects quadratic in momentum require separate contributions.

An independent Chebyshev radial boundary-value solve used an independently computed pure-spin background and two-sided differences of the full Cartesian Bowen–York tensor. At `|χ| = 0.9` the reported volume-weighted relative differences for the isolated response were `6.18e-7` inside three bare masses and `4.38e-6` through 300. The signed-binary comparisons and reference-resolution uncertainties are in the [GWJ-057 experiment record](../gw150914_jax_experiments.md).
