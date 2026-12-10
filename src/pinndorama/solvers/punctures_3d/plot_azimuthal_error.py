"""Plot ring-averaged absolute error of cumulative C06 fields against TwoPunctures."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator

from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from ..punctures_3d_multipatch.relative_l2_twopunctures import evaluate_tpspec01_cancellation_free
from . import checkpoint, config, model
from .global_sampling import native_meridian


def mean_absolute_ring_errors(run, stages, reference_path, rho, z, n_phi):
    """Return a field map per checkpoint, averaging the magnitude over each ring."""
    if n_phi < 1:
        raise ValueError("the azimuth sample count must be positive")
    rho, z = np.broadcast_arrays(rho, z)
    xx0, xx1 = native_meridian(rho.ravel(), z.ravel(), run.geometry)
    phi = -np.pi + (np.arange(n_phi) + 0.5) * (2 * np.pi / n_phi)
    errors = np.empty((len(stages), xx0.size), dtype=np.float64)
    for start in range(0, xx0.size, 512):
        sl = slice(start, start + 512)
        ring_rho = rho.ravel()[sl, None]
        x = ring_rho * np.cos(phi)
        y = ring_rho * np.sin(phi)
        ring_z = np.broadcast_to(z.ravel()[sl, None], x.shape)
        xyz = np.stack((x, y, ring_z), axis=-1).reshape(-1, 3)
        reference = evaluate_tpspec01_cancellation_free(reference_path, xyz, batch_size=2048).reshape(x.shape)
        for i, params in enumerate(stages):
            predicted = model.forward_meridian_phi_numpy(params, xx0[sl], xx1[sl], phi, run.geometry)
            errors[i, sl] = np.mean(np.abs(predicted - reference), axis=1)
    if not np.all(np.isfinite(errors)):
        raise ValueError("nonfinite field error on an evaluation ring")
    return errors.reshape((len(stages), *rho.shape))


def _error_style(maps):
    values = np.asarray(maps, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size or np.any(finite < 0.0):
        raise ValueError("error maps must contain finite nonnegative errors")
    positive = finite[finite > 0.0]
    if not positive.size:
        raise ValueError("a logarithmic error scale requires at least one positive error")

    # A few roundoff-scale minima should not wash out all five stages.
    lower = 10.0 ** np.floor(np.log10(np.percentile(positive, 0.1)))
    upper = 10.0 ** np.ceil(np.log10(positive.max()))
    if upper <= lower:
        upper = 10.0 * lower
    cmap = mpl.colormaps["magma"].with_extremes(bad="#f2f3f5")
    scale = mpl.colors.LogNorm(lower, upper, clip=True)
    return values, cmap, scale, bool(finite.min() < lower)


def _stage_panels(maps, stage_numbers, *, inner):
    n = len(stage_numbers)
    if n != len(maps) or not n:
        raise ValueError("expected one label for each stage")
    width = max(6.0, (2.30 if inner else 2.60) * n + 0.90)
    height = 6.6 if inner else 4.2
    fig = Figure(figsize=(width, height), facecolor="white")
    axes = fig.subplots(1, n, squeeze=False, sharex=True, sharey=True)[0]
    fig.subplots_adjust(left=0.70 / width, right=1 - 0.22 / width,
                        top=1 - 0.99 / height, bottom=1.28 / height, wspace=0.18)
    for ax, stage in zip(axes, stage_numbers, strict=True):
        ax.set_title(f"Stage {stage}", loc="left", fontsize=11, weight="semibold", pad=7)
        ax.tick_params(labelsize=9, width=0.7, length=3.5, color="#555966")
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
            spine.set_color("#686b75")
    return fig, axes


def _finish_map(fig, cmap, scale, clipped, path):
    width, height = fig.get_size_inches()
    bar_width = min(5.4, width * 0.65) / width
    bar_ax = fig.add_axes(((1 - bar_width) / 2, 0.53 / height, bar_width, 0.12 / height))
    ticks = 10.0 ** np.arange(np.rint(np.log10(scale.vmin)), np.rint(np.log10(scale.vmax)) + 1)
    if ticks.size > 10:
        ticks = np.unique(np.append(ticks[::2], ticks[-1]))
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=scale, cmap=cmap), cax=bar_ax, orientation="horizontal",
        ticks=ticks, format=LogFormatterMathtext(), extend="min" if clipped else "neither",
    )
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=9, length=3, pad=2)
    bar.outline.set_linewidth(0.6)
    bar.set_label(r"Mean absolute field error  $\langle |u_{\rm stage}-u_{\rm TP}|\rangle_{\phi}$",
                  fontsize=10, labelpad=4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    fig.clear()


def render_inner(rho_edges, z_edges, maps, stage_numbers, output_path, *, z_punc, dataset):
    """Plot the physical cylindrical half-plane; maps have axes (stage, z, rho)."""
    data, cmap, scale, clipped = _error_style(maps)
    fig, axes = _stage_panels(data, stage_numbers, inner=True)
    radius = rho_edges[-1]
    fig.text(0.70 / fig.get_figwidth(), 0.945, "Inner field error by stage",
             fontsize=16, weight="semibold", ha="left")
    fig.text(0.70 / fig.get_figwidth(), 0.903,
             rf"{dataset}  ·  $r < {radius:g}$  ·  × marks each puncture",
             fontsize=10, color="#535660")
    for ax, values in zip(axes, data, strict=True):
        ax.pcolormesh(rho_edges, z_edges, np.ma.masked_invalid(values),
                      cmap=cmap, norm=scale, shading="flat", rasterized=True)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.set(xlim=(rho_edges[0], rho_edges[-1]), ylim=(z_edges[0], z_edges[-1]))
        for color, line_width in (("white", 2.6), ("#222222", 1.05)):
            ax.plot([0, 0], [-z_punc, z_punc], linestyle="none", marker="x",
                    color=color, markeredgewidth=line_width, markersize=6, clip_on=False)
    axes[0].set_ylabel(r"$z$", fontsize=12)
    fig.text(0.5, 0.87 / fig.get_figheight(), r"Cylindrical radius $\rho$", ha="center", fontsize=11)
    _finish_map(fig, cmap, scale, clipped, output_path)


def render_outer(r_edges, theta_edges, maps, stage_numbers, output_path, *, dataset):
    """Plot physical radius (logarithmic) and polar angle in degrees."""
    data, cmap, scale, clipped = _error_style(maps)
    fig, axes = _stage_panels(data, stage_numbers, inner=False)
    fig.text(0.70 / fig.get_figwidth(), 0.92, "Outer field error by stage",
             fontsize=16, weight="semibold", ha="left")
    fig.text(0.70 / fig.get_figwidth(), 0.854,
             rf"{dataset}  ·  $ {r_edges[0]:g} \leq r \leq 10^{{{np.log10(r_edges[-1]):g}}}$  ·  $\theta = 0^\circ$ points along $+z$",
             fontsize=10, color="#535660")
    degrees = np.rad2deg(theta_edges)
    for ax, values in zip(axes, data, strict=True):
        ax.pcolormesh(r_edges, degrees, np.ma.masked_invalid(values),
                      cmap=cmap, norm=scale, shading="flat", rasterized=True)
        ax.set_xscale("log")
        powers = np.arange(np.ceil(np.log10(r_edges[0])), np.floor(np.log10(r_edges[-1])) + 1)
        ticks = 10.0 ** powers[::max(1, int(np.ceil(powers.size / 3)))]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_major_locator(FixedLocator([0, 45, 90, 135, 180]))
        ax.set(xlim=(r_edges[0], r_edges[-1]), ylim=(degrees[-1], degrees[0]))
    axes[0].set_ylabel(r"Polar angle $\theta$ (degrees)", fontsize=11)
    fig.text(0.5, 0.87 / fig.get_figheight(), r"Physical radius $r$ (log scale)", ha="center", fontsize=11)
    _finish_map(fig, cmap, scale, clipped, output_path)


def _centers(edges):
    return (edges[1:] + edges[:-1]) / 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "tp-binary", "tp-reference-config", "inner-output", "outer-output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--checkpoint", action="append", required=True, type=Path)
    parser.add_argument("--inner-radius", type=float, default=15.0)
    parser.add_argument("--inner-cells", type=int, default=160, help="Cylindrical radius cells; z has twice as many.")
    parser.add_argument("--outer-radial-cells", type=int, default=240)
    parser.add_argument("--outer-polar-cells", type=int, default=144)
    parser.add_argument("--n-phi", type=int, default=128)
    args = parser.parse_args(argv)
    run = config.load(args.config)
    if not run.is_multistage or run.global_operator is not None:
        parser.error("use a native multistage punctures-3d configuration")
    if not 0 < args.inner_radius < run.geometry.AMAX:
        parser.error("inner radius must lie between zero and AMAX")
    if min(args.inner_cells, args.outer_radial_cells, args.outer_polar_cells, args.n_phi) < 1:
        parser.error("all grid dimensions must be positive")
    if args.inner_output.resolve() == args.outer_output.resolve():
        parser.error("the two figures require distinct output paths")
    ref = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    assert_same_tp_physics(ref, config.source_parameter_dict(run.physics))
    stages = []
    for path in args.checkpoint:
        params, _, _ = checkpoint.load_for_run(run, path)
        stages.append(params)
    numbers = [len(p["stages"]) for p in stages]
    if numbers != sorted(set(numbers)):
        parser.error("supply cumulative stage checkpoints in increasing stage order")

    rho_edges = np.linspace(0, args.inner_radius, args.inner_cells + 1)
    z_edges = np.linspace(-args.inner_radius, args.inner_radius, 2 * args.inner_cells + 1)
    rho, z = np.meshgrid(_centers(rho_edges), _centers(z_edges))
    mask = np.hypot(rho, z) < args.inner_radius
    inner = np.full((len(stages), *rho.shape), np.nan)
    inner[:, mask] = mean_absolute_ring_errors(run, stages, ref.binary_path, rho[mask], z[mask], args.n_phi)

    radial = np.geomspace(args.inner_radius, run.geometry.AMAX, args.outer_radial_cells + 1)
    polar = np.linspace(0.0, np.pi, args.outer_polar_cells + 1)
    r, theta = np.meshgrid(np.sqrt(radial[1:] * radial[:-1]), _centers(polar))
    outer = mean_absolute_ring_errors(run, stages, ref.binary_path, r * np.sin(theta), r * np.cos(theta), args.n_phi)
    dataset = f"{run.name}  ·  TwoPunctures {ref.spectral['npoints_A']}×{ref.spectral['npoints_B']}×{ref.spectral['npoints_phi']}"
    render_inner(rho_edges, z_edges, inner, numbers, args.inner_output, z_punc=run.physics.zPunc, dataset=dataset)
    render_outer(radial, polar, outer, numbers, args.outer_output, dataset=dataset)
    for i, stage in enumerate(numbers):
        print(f"Stage {stage} maximum ring-averaged absolute error: "
              f"inner={np.nanmax(inner[i]):.6e}, outer={np.max(outer[i]):.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
