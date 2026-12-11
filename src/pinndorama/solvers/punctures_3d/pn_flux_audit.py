"""Audit the physical source integral and outer flux of a saved PN operator on two Gauss grids."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, coordinates, global_sampling, global_score, pn_model, pn_residual_audit


# Distinct meridian nodes and shifted periodic azimuths for the two estimates.
RULES = ((48, 48, 16, .317), (89, 89, 31, .713))


@dataclass(frozen=True)
class FluxData:
    """Physical field, flux, and source density including normalized Gauss weights."""

    u: np.ndarray
    focus_u: np.ndarray
    flux: float
    weighted_source: np.ndarray
    greens: np.ndarray
    separation: float
    targets: np.ndarray
    outer_amplitude: float
    focal_boundary: np.ndarray | None = None


def _quadrature(geometry, nr, nt, nphi, offset):
    """Native Gauss volume quadrature inside a physical sphere, and angular surface quadrature."""
    radius = geometry.AMAX
    b = geometry.bScale
    if not radius > b > 0:
        raise ValueError("source integration sphere must contain both punctures")
    radial, wr = leggauss(nr)
    angular, wt = leggauss(nt)
    theta = np.pi*(angular + 1)/2
    phi = 2*np.pi*(np.arange(nphi) + offset)/nphi - np.pi
    # At each native polar angle, r^2 = a(s)^2 + b^2*cos(theta)^2.
    bcos = b*np.cos(theta)
    a_max = np.sqrt((radius - bcos)*(radius + bcos))
    width = geometry.SINHWAA
    s_max = width*np.arcsinh(a_max*np.sinh(1/width)/radius)
    xx0 = np.outer((radial + 1)/2, s_max).ravel()
    xx1 = np.broadcast_to(theta, (nr, nt)).ravel()
    # d(xx0) d(theta) d(phi)/(4*pi); the physical Jacobian is in the source.
    weights = np.outer(wr/2, wt*s_max*np.pi/2).ravel()/(2*nphi)
    grid = {"pde": {"xx0": xx0, "xx1": xx1, "J": coordinates.volume_element_from_xx(xx0, xx1, geometry)},
            "xx2_1d": phi}
    # The surface uses Gauss in Cartesian cos(theta), requiring no sin(theta) weight.
    s0, s1 = global_sampling.native_meridian(radius*np.sqrt(1-angular**2), radius*angular, geometry)
    return grid, weights, s0, s1, wt/(2*nphi)


def prepare_flux(base_run, case, rings, focus_u, rule=RULES[0]):
    """Prepare field-independent source weights and sample a JAX field on a physical PN binary.

    The callable rings(xx0, xx1, phi) must return the physical field at each
    meridian-by-azimuth point, and support a JAX radial directional derivative.
    focus_u uses (+z heavy, -z light) order, as do the columns of greens.
    """
    config.enable_jax_x64()
    separation = case.inputs[1]
    run = replace(base_run, geometry=replace(base_run.geometry, bScale=separation/2),
                  physics=replace(base_run.physics, **case.source_parameters()))
    nr, nt, nphi, offset = rule
    grid, weights, s0, s1, surface_weights = _quadrature(run.geometry, nr, nt, nphi, offset)
    pde, phi = grid["pde"], grid["xx2_1d"]
    source, greens = pn_residual_audit._cartesian_source(grid, run)
    u = np.asarray(rings(pde["xx0"], pde["xx1"], phi))
    focus = np.asarray(focus_u, dtype=np.float64)
    if u.shape != source.shape or not np.isfinite(u).all() or focus.shape != (2,) or not np.isfinite(focus).all():
        raise ValueError("expected a finite field on the entire integration grid and at both foci")
    radius = run.geometry.AMAX
    amplitude, flux, surface, radial = global_score._surface_data(
        rings, run.geometry, s0, s1, phi, radius, surface_weights)
    if not np.isfinite([amplitude, flux]).all():
        raise ValueError("nonfinite field or flux at the physical outer sphere")
    # Green's identity on the finite sphere, normal pointing outwards. radial is R ∂ᵣu.
    z = np.hypot(coordinates.aa_from_xx0(s0, run.geometry), run.geometry.bScale) * np.cos(s1)
    centers = np.array([separation/2, -separation/2])[:, None]
    dist = np.sqrt(radius**2 + centers**2 - 2*centers*z)
    kernel = radius / dist
    derivative = radius * (radius**2 - centers*z) / dist**3
    boundary = np.sum(surface_weights[None, :, None] * (
        kernel[:, :, None] * radial + derivative[:, :, None] * surface), axis=(1, 2))
    return FluxData(u, focus, flux, weights[:, None]*source, greens, separation, np.asarray(case.targets),
                    amplitude, boundary)


def _measure(data, bare, counts):
    nr, nt, nphi, offset = counts
    psi = 1 + (data.greens @ bare)[:, None] + data.u
    if np.any(psi <= 0.) or not np.isfinite(psi).all():
        raise ValueError("invalid conformal factor on the Gauss integration grid")
    density = np.sum(data.weighted_source * psi**-7, axis=1)
    integral = float(np.sum(density))
    if not np.isfinite(integral) or integral <= 0:
        raise ValueError("invalid integrated physical source")
    moments = {}
    if data.focal_boundary is not None:
        # greens stores 1/(2 r_i) for the bare-mass background.
        prediction = 2*data.greens.T @ density + data.focal_boundary
        moments = dict(focal_green_field=prediction.tolist(), focal_green_boundary=data.focal_boundary.tolist(),
                       focal_field_minus_green=(data.focus_u - prediction).tolist())
    return dict(**moments, volume_counts=[nr, nt, nphi], surface_counts=[nt, nphi], azimuthal_cell_offset=offset,
                min_psi=float(np.min(psi)), source_integral_over_4pi=integral, minus_outward_flux_over_4pi=data.flux,
                flux_over_source=data.flux/integral, source_minus_flux=integral-data.flux,
                radius_times_mean_outer_field=data.outer_amplitude)


def audit(config_path, checkpoint_path, table_path, index):
    cfg = pn_model.load_config(config_path)
    stages, meta, sha = pn_model.load(cfg, checkpoint_path)
    hashes = pn_residual_audit.verified_config_hashes(cfg, meta)
    case, is_training = pn_model.authenticated_case(cfg, meta, table_path, index)
    geometry = pn_model.geometry_for_input(cfg, case.inputs)
    prediction = pn_model.predict(cfg, stages, case.inputs, np.asarray(pn_model.FOCI))
    bare = np.asarray(prediction.bare_masses)
    focus = np.asarray(prediction.field)
    achieved = bare*(1 + focus) + np.prod(bare)/(2*case.inputs[1])
    if (not np.isfinite(bare).all() or np.any(bare <= 0) or
            not np.allclose(achieved, case.targets, rtol=0, atol=1e-12)):
        raise ValueError("forward field and masses violate the requested puncture ADM identities")
    rings = partial(pn_model.predict_rings, cfg, stages, case.inputs)
    measurements = [_measure(prepare_flux(cfg.run, case, rings, focus, rule), bare, rule) for rule in RULES]
    return {**hashes, "checkpoint_sha256": sha, "stage_count": len(stages),
            "training_pn_table_sha256": meta["source_provenance"]["pn_table_sha256"],
            "query_pn_table_sha256": checkpoint.sha256(table_path), "nrpypn_revision": cfg.nrpypn_revision,
            "case_index": index, "inputs": case.inputs, "input_order": pn_model.PARAMETER_NAMES,
            "is_training_input": is_training, "target_adm_masses": case.targets, "p_t": case.p_t, "p_r": case.p_r,
            "bare_masses_heavy_light": bare.tolist(), "focus_u_heavy_light": focus.tolist(),
            "geometry": asdict(geometry), "sphere_radius": geometry.AMAX,
            "quadrature": "Gauss-Legendre in native radial coordinate and theta to the physical sphere; "
                          "Gauss-Legendre in Cartesian cos(theta) on its surface; uniform periodic phi.",
            "convention": "Source = integral(A_ij*A^ij*psi^(-7)/8 dV)/(4*pi); "
                          "flux = -R^2 * angular_mean(d(u)/dr) at fixed spherical angle.",
            "measurements": measurements,
            "fine_minus_coarse_flux_over_source": measurements[1]["flux_over_source"] - measurements[0]["flux_over_source"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "checkpoint", "pn-table", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--case-index", type=int, required=True, help="Zero-based query-table index")
    args = parser.parse_args(argv)
    report = audit(args.config, args.checkpoint, args.pn_table, args.case_index)
    atomic_json(args.output, report)
    for result in report["measurements"]:
        print(f"{result['volume_counts']}  flux / source = {result['flux_over_source']:.12g}")


if __name__ == "__main__":
    main()
