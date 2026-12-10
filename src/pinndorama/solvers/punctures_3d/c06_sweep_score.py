"""Score C06 stage and sweep checkpoints against TwoPunctures on a common grid."""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch import jax_c06_control as control
from ..punctures_3d_multipatch import jax_config
from ..punctures_3d_multipatch import relative_l2_twopunctures as comparison
from . import checkpoint, config, model
from .relative_l2_twopunctures import build_evaluation_grid_3d


def modal_error(error_rings: np.ndarray, weights: np.ndarray) -> dict:
    """Split the squared field error on equally spaced azimuths by resolved |m|."""
    if error_rings.ndim != 2 or weights.shape != error_rings.shape or not error_rings.size:
        raise ValueError("expected nonempty azimuthal rings with one weight per sample")
    if not np.all(weights == weights[:, :1]):
        raise ValueError("Parseval decomposition requires azimuth-independent volume weights")
    n_phi = error_rings.shape[1]
    power = np.abs(np.fft.rfft(error_rings, axis=1, norm="forward")) ** 2
    # Paired ±m modes share a coefficient. The Nyquist term is unpaired for even N.
    power[:, 1 : -1 if n_phi % 2 == 0 else None] *= 2.0
    by_mode = weights.sum(axis=1) @ power
    total = float(np.sum(weights * error_rings**2))
    if not math.isclose(float(by_mode.sum()), total, rel_tol=1e-12):
        raise ValueError("azimuthal powers failed to recover the weighted squared error")
    return {
        "sample_count": error_rings.size,
        "squared_error": total,
        "squared_error_by_m": by_mode.tolist(),
        "fraction_by_m": (by_mode / total).tolist() if total else None,
    }


def _native_flux(run, params, grid, counts, *, field_increment=None, surface_increment=None):
    import jax.numpy as jnp

    from .global_score import _measure_flux

    def surface_field(radial, polar, phi):
        coords = jnp.broadcast_arrays(radial[:, None], polar[:, None], phi[None, :])
        points = jnp.stack(coords, axis=-1).reshape(-1, 3)
        values = model.forward(params, points, run.geometry)
        return values.reshape(radial.size, phi.size)

    parent = partial(model.forward_meridian_phi_numpy, params, geometry=run.geometry)
    if (field_increment is None) != (surface_increment is None):
        raise ValueError("a field increment needs a matching surface derivative")

    def field(radial, polar, phi):
        values = parent(radial, polar, phi)
        if field_increment is not None:
            values = values + field_increment(radial, polar, phi, run.geometry)
        return values

    return _measure_flux(run.geometry, grid, counts, field=field, surface_field=surface_field,
                         surface_increment=surface_increment)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "region-config", "tp-binary", "tp-reference-config", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, action="append")
    parser.add_argument("--flux-output", type=Path, help="Also write the independent outer flux and source integral.")
    for key, default in (("Nxx0", 256), ("Nxx1", 256), ("Nxx2", 64)):
        parser.add_argument(f"--{key}", type=comparison._positive_int, default=default)
    parser.add_argument("--radius", type=comparison._positive_float, required=True)
    args = parser.parse_args(argv)
    if args.flux_output and args.flux_output.resolve() == args.output.resolve():
        parser.error("field scores and flux scores need distinct output paths")

    run = config.load(args.config)
    region = jax_config.load(args.region_config)
    if not run.is_multistage or run.global_operator is not None:
        parser.error("--config must specify the native C06 multistage architecture")
    if region.geometry.AMAX != run.geometry.AMAX:
        parser.error("global and regional geometry must share AMAX")
    tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    assert_same_tp_physics(tp, config.source_parameter_dict(run.physics))
    assert_same_tp_physics(tp, patch_config.source_parameter_dict(region.physics))
    native = build_evaluation_grid_3d(args.Nxx0, args.Nxx1, args.Nxx2, run, args.radius)
    grid = control._regional_grid(native, run.geometry)
    reference = comparison.evaluate_tpspec01_cancellation_free(
        tp.binary_path, grid.cartesian, batch_size=2048
    )
    if not np.isfinite(reference).all():
        raise ValueError("nonfinite TwoPunctures field")
    shape = (grid.rho_2d.size, grid.phi_1d.size)
    inner = comparison.regional_meridian_masks(grid, region.geometry, run.physics.zPunc)["r_lt_15"]
    weights = grid.weights.reshape(shape)[inner]
    ref_inner = reference.reshape(shape)[inner]
    records = []
    fluxes = []
    if args.flux_output:
        from .global_score import _flux_grid

        config.enable_jax_x64()
        flux_grid, counts = _flux_grid(region)
    for path in args.checkpoint:
        params, meta, digest = checkpoint.load_for_run(run, path)
        prediction = control._fixed_field(params, native, run.geometry)
        if not np.isfinite(prediction).all():
            raise ValueError(f"nonfinite predicted field in {path}")
        regions = comparison.regional_error_metrics(
            prediction, reference, grid, region.geometry, run.physics.zPunc
        )
        # NaN metrics on empty regions have no JSON number representation.
        for metrics in regions.values():
            if not metrics["count"]:
                metrics.update(rel_l2=None, max_abs=None)
        modal = modal_error(prediction.reshape(shape)[inner] - ref_inner, weights)
        diagnostics = meta.get("diagnostics", {})
        if meta["stage"] == "diagnostic_sweep":
            fit = {key: diagnostics[key] for key in ("sweep", "norm", "mid_norm", "elapsed_seconds")}
        else:
            fit = diagnostics["stages"][-1]
        records.append({
            "checkpoint": str(path), "checkpoint_sha256": digest,
            "training_config_sha256": meta["config_sha256"],
            "parent_checkpoint_sha256": meta.get("parent_checkpoint_sha256"),
            "stage_count": len(params["stages"]), "stage": meta["stage"],
            "last_stage_fit": fit,
            "offgrid_audit": diagnostics.get("offgrid_audit"),
            "accepted_sweeps": fit.get("sweep", fit.get("accepted_steps")),
            "regions": regions, "inner_azimuthal_error": modal,
        })
        if args.flux_output:
            fluxes.append({"checkpoint": str(path), "checkpoint_sha256": digest,
                           **_native_flux(run, params, flux_grid, counts)})

    atomic_json(args.output, {
        "config": str(args.config), "config_sha256": checkpoint.sha256(args.config),
        "region_config": str(args.region_config), "region_config_sha256": checkpoint.sha256(args.region_config),
        "tp_binary": str(tp.binary_path), "tp_binary_sha256": tp.binary_sha256,
        "tp_sidecar": str(tp.path), "tp_sidecar_sha256": checkpoint.sha256(tp.path),
        "grid": {"Nxx0": args.Nxx0, "Nxx1": args.Nxx1, "Nxx2": args.Nxx2, "radius_limit": args.radius},
        "checkpoints": records,
    })
    if args.flux_output:
        atomic_json(args.flux_output, {
            "grid_kind": "one_third_cell_offset", "collocation": counts, "outer_radius": run.geometry.AMAX,
            "region_config_sha256": checkpoint.sha256(args.region_config), "checkpoints": fluxes,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
