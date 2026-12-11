# Isolated rotating puncture field

The auxiliary operator predicts the regular conformal field of one isolated, unboosted Bowen–York puncture and its bare-to-target ADM mass ratio. Its input is the signed spin along the orbital angular momentum, `chi = S / M²`, in `[-0.9, 0.9]`. Spin reversal leaves this field invariant. The GWJ-054 configuration uses 41 spin magnitudes, 15 frozen radial tanh features and even Legendre degrees through 12. The radial trunk enforces inversion symmetry about half the bare mass. Its readout is divided by `chi²` for parameter interpolation. At zero spin the branch uses the derivative of the field equation with respect to `chi²` and returns the Schwarzschild regular field exactly.

Train from the isolated Hamiltonian equation and scaled outer Robin condition. Set `isolated` to the desired output directory.

```bash
python -m pinndorama.solvers.punctures_3d.pn_isolated_train \
  --config configs/punctures_3d/GWJ054_isolated_tanh.toml \
  --output-dir "$isolated"
```

`checkpoint_final.npz` contains the frozen float64 model, training design digest and per-node fit diagnostics. `training.json` also records wall time and the independent midpoint equation checks. `pn_isolated_spin.load(path)` returns the kernel, metadata and checkpoint SHA-256. `pack(kernel)` and `unpack(arrays)` allow the binary model to embed it directly. `spin_weights(kernel, chi)` gives the readout at a query spin and `radial_jets` gives the multipole values, first radial derivatives and spherical Laplacians.

The decoder works in units of the isolated bare mass. With target mass `M`, focal value `u0` and constant companion conformal background `C`, write `b = 1 / (1 + u0)`. The regular field contribution is `C` times the isolated field at radius `C² r / (M b)`. The corresponding single-hole bare mass is `M b / C`. `prepare(cfg, kernel, inputs)` superposes the two fields with locally constant backgrounds and supplies native point values, azimuthal rings, focal values, Jacobian-weighted Laplacians and outer Robin data. `background="unit"` gives the unscaled superposition. The interacting binary operator uses the total regular field to obtain both bare masses and trains its corrections against the complete signed-spin, boosted binary equation.

The packaged configuration took 22.83 s on the campaign workstation. An independent compactified radial Chebyshev–angular Legendre boundary-value solve tested 48 spin magnitudes, including 47 outside the training grid. The largest volume-weighted relative field errors were `2.31e-7` inside three target-mass units and `3.30e-7` through 128. The largest relative bare-mass error was `5.14e-9`. These figures describe the isolated field. Binary field accuracy is measured separately in the [experiment log](../gw150914_jax_experiments.md).
