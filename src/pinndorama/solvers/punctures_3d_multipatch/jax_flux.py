"""Check the integral Hamiltonian constraint and outer Robin monopole of a JAX checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, jax_checkpoint, jax_config, jax_grid, jax_model, jax_tensor_evaluate, multistage, operator


def evaluation_grid_run(run, grid_config):
    """Copy diagnostic counts from a compatible case, keeping the checkpoint's field model.

    Flux and shell integrals use the science geometry's original radial maps.
    Training-only sampling widths never enter these integrations.
    """
    if grid_config is None:
        return run
    grid = jax_config.load(grid_config)
    if run.geometry != grid.geometry or run.physics != grid.physics:
        raise ValueError("diagnostic grid config must use the checkpoint geometry and physics")
    return replace(run, collocation=grid.collocation)


def source_monopole(patches, density):
    """Integrate N dV / (4π) with the physical measure covered once across all charts."""
    result = 0.0
    for patch, values in zip(patches, density, strict=True):
        dvolume = patch["p_coverage"] * patch["J"] * patch["dxi"]
        result += np.sum(dvolume[:, None] * values)
    return float(result / (4.0 * math.pi))


def surface_monopoles(value_fn, xyz, radius, domega_fraction):
    """Return R〈u〉 and the outward derivative flux −R²〈∂r u〉 on one sphere.

    domega_fraction contains dΩ / (4π). The derivative tangent is x = R n.
    """
    points = jnp.asarray(xyz)
    values, r_du_dr = jax.jvp(value_fn, (points,), (points,))
    return (
        float(radius * np.dot(domega_fraction, np.asarray(values))),
        float(-radius * np.dot(domega_fraction, np.asarray(r_du_dr))),
    )


def _surface_rings(value_fn, rho, z, phi, radius, angle_weight, rings_per_block):
    """Integrate the direct Cartesian directional derivative in bounded polar blocks."""
    robin = 0.0
    flux = 0.0
    for start in range(0, len(rho), rings_per_block):
        block = slice(start, start + rings_per_block)
        xyz = jax_grid._cartesian(rho[block], z[block], phi)
        weights = np.repeat(angle_weight[block], len(phi))
        a, f = surface_monopoles(value_fn, xyz, radius, weights)
        robin += a
        flux += f
    return robin, flux


def measure(run, stages):
    config_grid = asdict(run.collocation)
    grid = multistage.get_grid_system(
        **config_grid, geometry=run.geometry, physics=run.physics, loss_cfg=run.loss,
        kind="audit",
    )
    phi = grid["phi_1d"]
    density = []
    for patch, source in zip(grid["patches"], grid["sources"], strict=True):
        pu = patch["pu"]
        u = jax_tensor_evaluate.predict_rings(run, stages, pu["rho"], pu["z"], phi)
        nonlinear, _, positive, _ = operator.evaluate_nonlinear_source_and_du(u, source)
        if not positive:
            raise ValueError("nonpositive conformal factor in flux integration")
        density.append(nonlinear)
    amp_source = source_monopole(grid["patches"], density)

    robin = grid["rob"]
    rho = robin["r"] * robin["sin_theta"]
    z = robin["r"] * robin["cos_theta"]
    dtheta = math.pi / run.collocation.ext_n1
    angle_weight = robin["sin_theta"] * dtheta * grid["dphi"] / (4.0 * math.pi)
    radius = run.geometry.AMAX
    amp_robin = 0.0
    amp_flux = 0.0
    for stage, spec in zip(stages, run.stages):
        values, _, _ = jax_model.make_stage_functions(run.geometry, run.physics, spec.scale)
        rings_per_block = max(1, 256 // phi.size) if spec.feature_map == "c06_tensor" else len(rho)
        a, f = _surface_rings(
            lambda x: values(stage, x), rho, z, phi, radius, angle_weight, rings_per_block
        )
        amp_robin += a
        amp_flux += f
    return {
        "grid_kind": "one_third_cell_offset",
        "collocation": config_grid,
        "outer_radius": radius,
        "solid_angle_over_4pi": float(np.sum(np.repeat(angle_weight, phi.size))),
        "source_integral_over_4pi": amp_source,
        "minus_outward_flux_over_4pi": amp_flux,
        "outer_robin_amplitude": amp_robin,
        # ∫ R_H dV / (4π) = ∫ N dV / (4π) − (−∮ ∂r u dS / (4π)).
        "hamiltonian_source_minus_flux": amp_source - amp_flux,
        # R〈R ∂r u + u〉 on the finite sphere.
        "boundary_robin_minus_flux": amp_robin - amp_flux,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--grid-config", type=Path, help="Use this config's collocation counts before resolution overrides.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for key in ("Nxx0", "Nxx1", "Nxx2"):
        parser.add_argument(f"--{key}", type=int)
    args = parser.parse_args(argv)
    run = jax_config.load(args.config)
    grid_run = jax_config.with_overrides(
        evaluation_grid_run(run, args.grid_config), Nxx0=args.Nxx0, Nxx1=args.Nxx1, Nxx2=args.Nxx2,
    )
    stages, _, digest = jax_checkpoint.load(run, args.checkpoint)
    metrics = measure(grid_run, stages)
    atomic_json(args.output, {
        "checkpoint_sha256": digest,
        "config_sha256": checkpoint.sha256(args.config),
        "grid_config_sha256": checkpoint.sha256(args.grid_config or args.config),
        "physics": run.physics.to_dict(),
        **metrics,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
