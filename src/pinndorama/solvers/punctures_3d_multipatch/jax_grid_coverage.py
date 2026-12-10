"""Inspect physical radial coverage and quadrature of the actual JAX collocation rows."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, jax_config, jax_grid, jax_moment, multistage


def _radial_shells(radius, center):
    """Group radii from one chart that differ only by Cartesian rounding."""
    r = np.sort(radius)
    if len(r) < 2:
        return r
    tolerance = 32 * np.finfo(float).eps * np.maximum(1 + abs(center), r[1:])
    starts = np.r_[0, np.flatnonzero(np.diff(r) > tolerance) + 1]
    return np.add.reduceat(r, starts) / np.diff(np.r_[starts, len(r)])


def _spacing(shells, lo, hi):
    local = shells[(shells >= lo) & (shells <= hi)]
    gaps = np.diff(np.r_[lo, local, hi])
    return {
        "range": [float(lo), float(hi)],
        "shells": len(local),
        "first": float(local[0]) if len(local) else None,
        "last": float(local[-1]) if len(local) else None,
        "median_spacing": float(np.median(np.diff(local))) if len(local) > 1 else None,
        "max_gap_including_edges": float(gaps.max()),
    }


def _compact_probe(radius, a, volume):
    """A C² radial bump, with exact integral ∫ r² (1−r²/a²)³ dr = 16 a³/315."""
    support = radius < a
    integral = float(volume[support] @ (1 - (radius[support] / a) ** 2) ** 3)
    exact = 16 * a**3 / 315
    return {
        "radius": a,
        "integral_over_4pi": integral,
        "exact_over_4pi": exact,
        "relative_error": abs(integral - exact) / exact,
    }


def measure(run, kind):
    grid = jax_grid.build_grid(run, kind)
    interior, boundary = grid
    nphi = run.collocation.n_phi
    xyz = interior["xyz"].reshape(-1, nphi, 3)[:, 0]
    rho, z = np.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2]
    chart = interior["patch_index"].reshape(-1, nphi)[:, 0]
    active = np.count_nonzero(interior["weight_on_rh"].reshape(-1, nphi) > 0, axis=1)
    volume, _ = jax_moment.physical_quadrature(run, grid)
    meridian_volume = volume.reshape(-1, nphi).sum(axis=1)
    r = np.hypot(rho, z)
    b = run.physics.zPunc
    geom = run.geometry
    local = [np.hypot(rho, z - b), np.hypot(rho, z + b)]
    core = [geom.R1_0, geom.R1_1]
    outer = [geom.R2_0, geom.R2_1]
    half_mass = [run.physics.bare_mass_0 / 2, run.physics.bare_mass_1 / 2]
    masks = {}
    probes = {}
    for i, d in enumerate(local):
        masks[f"half_mass_{i}"] = d <= half_mass[i]
        masks[f"core_{i}"] = d <= core[i]
        masks[f"overlap_{i}"] = (d > core[i]) & (d < outer[i])
        for label, a in (("half_mass", half_mass[i]), ("core", core[i])):
            if a > 0 and b + a <= geom.AMAX:
                probes[f"{label}_{i}"] = _compact_probe(d, a, meridian_volume)
    exterior = (local[0] >= outer[0]) & (local[1] >= outer[1])
    masks["exterior_near"] = exterior & (r < 15)
    masks["exterior_8_14"] = exterior & (r >= 8) & (r <= 14)
    masks["r_lt_15"] = r < 15
    masks["exterior_far"] = exterior & (r >= 15)
    charts = {}
    for i, name in enumerate(("ball_0", "ball_1", "exterior")):
        take = chart == i
        if i < 2:
            shells = _radial_shells(local[i][take & (active > 0)], b)
            bands = {
                "half_mass": (0, half_mass[i]),
                "core": (0, core[i]),
                "overlap": (core[i], outer[i]),
            }
        else:
            shells = _radial_shells(r[take & (active > 0)], 0)
            bands = {"r_lt_15": (0, 15), "r_8_14": (8, 14)}
        charts[name] = {
            "stored_rows": int(take.sum()) * nphi,
            "active_rows": int(active[take].sum()),
            "region_active_rows": {
                k: int(active[take & mask].sum()) for k, mask in masks.items()
            },
            "active_radial_shells": len(shells),
            "spacing": {k: _spacing(shells, *band) for k, band in bands.items()},
        }
    zero_source = interior["source_prefactor"] / interior["psi_bg_scaled"] ** 7
    return {
        "stored_pde_rows": len(interior["xyz"]),
        "active_pde_rows": int(active.sum()),
        "stored_robin_rows": len(boundary["row_weight"]),
        "active_robin_rows": int(np.count_nonzero(boundary["row_weight"] > 0)),
        "charts": charts,
        "compact_probes": probes,
        "zero_field_source_over_4pi": float(volume @ zero_source),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        required=True,
        help="Repeat to compare grids.",
    )
    parser.add_argument("--output", type=Path, required=True)
    for key in ("Nxx0", "Nxx1", "Nxx2"):
        parser.add_argument(f"--{key}", type=int)
    args = parser.parse_args(argv)
    reports = []
    print(
        "config\tgrid\tactive_PDE\thalf_mass_0_shells\thalf_mass_1_shells\text_8_14_shells\thalf_mass_0_rel_err\thalf_mass_1_rel_err\tzero_source_over_4pi"
    )
    for path in args.config:
        run = jax_config.with_overrides(
            jax_config.load(path), Nxx0=args.Nxx0, Nxx1=args.Nxx1, Nxx2=args.Nxx2
        )
        report = {
            "config": str(path),
            "config_sha256": checkpoint.sha256(path),
            "geometry": asdict(run.geometry),
            "physics": run.physics.to_dict(),
            "collocation": run.to_dict()["collocation"],
            "residual_weighting": run.residual_weighting,
            "grids": {},
        }
        for kind in ("train", "guard", "audit"):
            result = measure(run, kind)
            report["grids"][kind] = result
            charts, probes = result["charts"], result["compact_probes"]
            print(
                path.name,
                kind,
                result["active_pde_rows"],
                charts["ball_0"]["spacing"]["half_mass"]["shells"],
                charts["ball_1"]["spacing"]["half_mass"]["shells"],
                charts["exterior"]["spacing"]["r_8_14"]["shells"],
                *(
                    probes.get(f"half_mass_{i}", {}).get("relative_error")
                    for i in (0, 1)
                ),
                result["zero_field_source_over_4pi"],
                sep="\t",
            )
            multistage.clear_caches()
        reports.append(report)
    atomic_json(
        args.output,
        {
            "regions": "Half-mass cores and radial apertures overlap other region counts.",
            "spacing": "Physical radius about the named chart center, on shells with positive PDE row weight.",
            "probe": "Integral of max(0, 1-(r/a)^2)^3 against physical chart coverage dV/(4π).",
            "configurations": reports,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
