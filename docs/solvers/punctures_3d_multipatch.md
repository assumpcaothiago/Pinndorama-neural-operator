# `punctures_3d_multipatch` — All-Spherical 3-Patch 3D Binary Puncture Solver

`src/pinndorama/solvers/punctures_3d_multipatch/` solves the 3D conformally flat
Bowen--York Hamiltonian constraint $\Delta u + \frac{1}{8}\tilde{A}_{ij}\tilde{A}^{ij}(\psi_{\mathrm{bg}} + u)^{-7} = 0$
for two punctures placed on the $z$-axis at $z = \pm z_{\mathrm{Punc}}$ using three
smoothly blended `SinhSpherical` charts:

- **Ball 0** centered on $(0, 0, +z_{\mathrm{Punc}})$ (`r_0 <= R2_0`),
- **Ball 1** centered on $(0, 0, -z_{\mathrm{Punc}})$ (`r_1 <= R2_1`),
- **Exterior** centered on $(0, 0, 0)$ (`r_ext <= AMAX`) with puncture-centered
  inverse-radius multipoles active strictly on $\mathrm{supp}(\chi_{\mathrm{ext}})$
  ($r_\alpha \ge R_{1,\alpha}$).

The charts are glued with a degree-13 $C^6$ smoothstep Partition of Unity
($\chi_0 + \chi_1 + \chi_{\mathrm{ext}} \equiv 1$) inside two disjoint overlap
annuli ($R_{2,0} + R_{2,1} < 2 z_{\mathrm{Punc}}$) and preserve the bounded
output transform $u = \mathrm{raw} / \sqrt{1 + r^2}$, exact azimuthal
$m$-decoupling of the linear Laplacian and outer Robin operators, and
chart-independent physical volume weighting across all overlap annuli.

## Training

```bash
python -m pinndorama.solvers.punctures_3d_multipatch.train \
  --config configs/punctures_3d_multipatch/MP01_gw150914_3d.toml \
  --output-dir runs/mp01_fast
```

Resume a compatible high-accuracy continuation from the fast prefix checkpoint:

```bash
python -m pinndorama.solvers.punctures_3d_multipatch.train \
  --config configs/punctures_3d_multipatch/MP01_gw150914_high_accuracy_3d.toml \
  --output-dir runs/mp01_high_accuracy \
  --resume-checkpoint runs/mp01_fast/checkpoint_final.npz
```

Only `--Nxx0`, `--Nxx1`, `--Nxx2`, `--seed`, `--adam-steps`, `--ssbroyden-steps`,
`--output-dir`, and `--resume-checkpoint` are accepted as CLI overrides. Every
run writes an atomic float64 `checkpoint_final.npz` (`allow_pickle=False`) and
an equation-only `audit_report.json` evaluated on a frozen, disjoint third
(1/3-cell-offset) blind audit grid.

## Cartesian Evaluation

```bash
python -m pinndorama.reproducibility.evaluate punctures-3d-multipatch \
  --config configs/punctures_3d_multipatch/MP01_gw150914_3d.toml \
  --checkpoint runs/mp01_fast/checkpoint_final.npz \
  --coords points_xyz.txt \
  --output predictions.txt
```

`--coords` accepts 3-column text (`x y z`), 6-column text
(`xx0 xx1 xx2 x y z`, selecting columns `3:6` as Cartesian coordinates), or
`.npz` archives with keys `{x, y, z}` or `{xx0, xx1, xx2, x, y, z}`.

## Authenticated TwoPunctures Benchmarking

Build the standalone `TwoPunctures` reference solver (`make -C reference_solvers/twopunctures`),
generate an authenticated `TPSPEC01` reference via `pinndorama.reproducibility.twopunctures`,
and score checkpoints with:

```bash
python -m pinndorama.solvers.punctures_3d_multipatch.relative_l2_twopunctures \
  runs/mp01_fast/checkpoint_final.npz \
  --config configs/punctures_3d_multipatch/MP01_gw150914_3d.toml \
  --tp-binary runs/tp_refs/mp01_72x72x32.bin \
  --output runs/mp01_vs_tp.tsv
```

Pass `--python-cancellation-free-tp` for full-domain (`--radius 1e6`) scoring to
avoid large-radius float64 subtraction loss in the legacy C `tp_reader`.
