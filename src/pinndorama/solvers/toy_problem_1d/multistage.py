"""Multi-stage sequential PINN engine for the 1D SinhSpherical elliptic problem.

Trains a sequence of frozen additive neural stages directly from the governing
nonlinear spherical PDE, origin regularity, and configured outer Robin condition
without using the manufactured exact solution as training data or targets.
"""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..._ssbroyden import load_ssbroyden_api
from . import checkpoint, config, coordinates, equation, loss, model

trunk_param_size = model.trunk_param_size

_STAGE_KERNEL_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_RIDGE_LADDER = (
    1.0e-13,
    1.0e-12,
    1.0e-11,
    1.0e-10,
    1.0e-9,
    1.0e-8,
    1.0e-6,
    1.0e-4,
    1.0e-2,
)
_AUDIT_WINDOWS = (
    (0.0, 1.0),
    (1.0, 10.0),
    (10.0, 100.0),
    (100.0, 1.0e4),
    (1.0e4, 1.0e6),
)


def init_stage_trunk(
    arch: str,
    width: int,
    omega: float,
    seed: int,
    *,
    core_center_fraction: float = 0.5,
) -> np.ndarray:
    """Initialize flat float64 trunk parameters ``theta`` for one stage."""

    rng = np.random.default_rng(int(seed))
    omega_val = float(omega)

    if arch == "rf_tanh":
        pad = min(0.25, max(0.05, 1.5 / omega_val))
        n_core = int(round(float(core_center_fraction) * width))
        n_core = max(0, min(width, n_core))
        n_full = width - n_core
        parts = []
        if n_core > 0:
            parts.append(
                np.linspace(-1.0 - pad, -0.15, n_core)
                + rng.uniform(-0.01, 0.01, n_core)
            )
        if n_full > 0:
            parts.append(
                np.linspace(-1.0 - pad, 1.0 + pad, n_full)
                + rng.uniform(-0.01, 0.01, n_full)
            )
        centers = np.concatenate(parts)
        mags = np.tile(np.linspace(0.6, 2.0, 8), int(math.ceil(width / 8.0)))[:width]
        mags = mags * (1.0 + rng.uniform(-0.05, 0.05, width))
        signs = np.where(np.arange(width) % 2 == 0, 1.0, -1.0) * float(
            rng.choice([-1.0, 1.0])
        )
        w1 = mags * signs
        b1 = -w1 * centers
        return np.concatenate((w1, b1)).astype(np.float64, copy=False)

    if arch == "tanh":
        lim1 = math.sqrt(6.0 / (1.0 + width))
        w1 = rng.uniform(-lim1, lim1, (width,))
        if omega_val > 1.5:
            centers = np.linspace(-1.0, 1.0, width) + rng.uniform(-0.02, 0.02, width)
            b1 = -w1 * centers
        else:
            b1 = np.zeros((width,), dtype=np.float64)
        lim2 = math.sqrt(6.0 / (2.0 * width))
        w2 = rng.uniform(-lim2, lim2, (width, width))
        b2 = np.zeros((width,), dtype=np.float64)
        return np.concatenate((w1, b1, w2.ravel(), b2)).astype(np.float64, copy=False)

    raise ValueError(f"unsupported stage architecture: {arch!r}")


def _midpoint_holdout_xx0(
    xx0: np.ndarray, *, xx0_min: float = 0.0, xx0_max: float = 1.0
) -> np.ndarray:
    """Return a disjoint midpoint grid of identical length for equation-only anti-aliasing."""

    n_coll = int(xx0.size)
    spacing = (xx0_max - xx0_min) / n_coll
    shift = 0.5 * spacing * np.where(np.arange(n_coll) < n_coll - 1, 1.0, -1.0)
    return np.clip(xx0 + shift, xx0_min + 1.0e-8, xx0_max - 1.0e-8).astype(
        np.float64, copy=False
    )


def _outer_boundary_weights(
    out_xx0: np.ndarray,
    *,
    ampl: float,
    sinhw: float,
    outer_boundary_condition: str,
    outer_boundary_weight: float,
    residual_weighting: str,
) -> np.ndarray:
    n_out = int(out_xx0.size)
    base_scale = math.sqrt(float(outer_boundary_weight) / float(n_out))
    if (
        outer_boundary_condition == "second_order_robin"
        and residual_weighting == "ansatz_balanced"
    ):
        r_out = coordinates.radius_from_xx0(out_xx0, ampl=ampl, sinhw=sinhw, xp=np)
        r1_out = coordinates.dr_dxx0(out_xx0, ampl=ampl, sinhw=sinhw, xp=np)
        inv_so = 1.0 / np.sqrt(1.0 + r_out * r_out)
        char_scale = 1.0 + (r_out**3 * inv_so) / r1_out
        return (base_scale / char_scale).astype(np.float64, copy=False)
    return np.full((n_out,), base_scale, dtype=np.float64)


def _interior_weights(
    r_int: np.ndarray,
    *,
    interior_weight: float,
    residual_weighting: str,
) -> np.ndarray:
    scale = math.sqrt(float(interior_weight) / float(r_int.size))
    if residual_weighting == "ansatz_balanced":
        return (scale * np.sqrt(1.0 + r_int * r_int)).astype(np.float64, copy=False)
    if residual_weighting == "unweighted":
        return np.full_like(r_int, scale, dtype=np.float64)
    raise ValueError(f"unknown residual_weighting: {residual_weighting!r}")


def _stage_residual_scale(
    base_params: Mapping[str, Any],
    solver_config: config.SolverConfig,
) -> float:
    """Compute stage-k residual scale ``eps_k`` from frozen stages on the spectrum grid."""

    if not base_params["stages"]:
        return 1.0
    collocation = solver_config.collocation
    geometry = solver_config.geometry
    ampl = float(geometry["AMPL"])
    sinhw = float(geometry["SINHW"])
    mass = float(solver_config.physics["m"])
    xx_spec = np.asarray(
        coordinates.cell_centered_xx0(
            Nxx0=int(collocation["spectrum_Nxx0"]),
            xx0_min=float(collocation["xx0_min"]),
            xx0_max=float(collocation["xx0_max"]),
            xp=np,
        ),
        dtype=np.float64,
    )
    f_s, df_s, ddf_s = model.raw_and_xx0_jets(base_params, xx_spec, xp=np)
    r_s = coordinates.radius_from_xx0(xx_spec, ampl=ampl, sinhw=sinhw, xp=np)
    fr_s, frr_s = coordinates.radial_derivatives_from_xx0(
        xx_spec, df_s, ddf_s, ampl=ampl, sinhw=sinhw, xp=np
    )
    r2r = equation.regularized_residual_from_raw_radial_jets(
        r_s, f_s, fr_s, frr_s, mass, xp=np
    )
    if solver_config.loss["residual_weighting"] == "ansatz_balanced":
        r2r = np.sqrt(1.0 + r_s * r_s) * r2r
    rms = float(np.sqrt(np.mean(r2r * r2r)))
    if not math.isfinite(rms):
        return 1.0
    return max(rms, 1.0e-16)


def _precompute_grid_geometry(
    xx0: np.ndarray,
    out_xx0: np.ndarray,
    *,
    ampl: float,
    sinhw: float,
    interior_weight: float,
    origin_regularity_weight: float,
    outer_boundary_condition: str,
    outer_boundary_weight: float,
    residual_weighting: str,
) -> dict[str, Any]:
    r_int = np.asarray(
        coordinates.radius_from_xx0(xx0, ampl=ampl, sinhw=sinhw, xp=np),
        dtype=np.float64,
    )
    r1_int = np.asarray(
        coordinates.dr_dxx0(xx0, ampl=ampl, sinhw=sinhw, xp=np), dtype=np.float64
    )
    r2_int = np.asarray(
        coordinates.d2r_dxx02(xx0, ampl=ampl, sinhw=sinhw, xp=np), dtype=np.float64
    )
    s2_int = 1.0 + r_int * r_int
    inv_s = 1.0 / np.sqrt(s2_int)
    inv_s3 = inv_s / s2_int
    inv_s5 = inv_s3 / s2_int
    w_int = _interior_weights(
        r_int,
        interior_weight=interior_weight,
        residual_weighting=residual_weighting,
    )

    r1_0 = float(coordinates.dr_dxx0(0.0, ampl=ampl, sinhw=sinhw, xp=np))
    w_0 = math.sqrt(float(origin_regularity_weight))

    r_out = np.asarray(
        coordinates.radius_from_xx0(out_xx0, ampl=ampl, sinhw=sinhw, xp=np),
        dtype=np.float64,
    )
    r1_out = np.asarray(
        coordinates.dr_dxx0(out_xx0, ampl=ampl, sinhw=sinhw, xp=np), dtype=np.float64
    )
    s2_out = 1.0 + r_out * r_out
    inv_so = 1.0 / np.sqrt(s2_out)
    inv_so3 = inv_so / s2_out
    w_bc = _outer_boundary_weights(
        out_xx0,
        ampl=ampl,
        sinhw=sinhw,
        outer_boundary_condition=outer_boundary_condition,
        outer_boundary_weight=outer_boundary_weight,
        residual_weighting=residual_weighting,
    )
    return {
        "xx0": xx0,
        "out_xx0": out_xx0,
        "r_int": r_int,
        "r1_int": r1_int,
        "r2_int": r2_int,
        "inv_s": inv_s,
        "inv_s3": inv_s3,
        "inv_s5": inv_s5,
        "w_int": w_int,
        "r1_0": r1_0,
        "w_0": w_0,
        "r_out": r_out,
        "r1_out": r1_out,
        "inv_so": inv_so,
        "inv_so3": inv_so3,
        "w_bc": w_bc,
    }


def _build_linear_readout_system(
    theta: np.ndarray,
    base_jets: Mapping[str, np.ndarray],
    geom: Mapping[str, Any],
    *,
    arch: str,
    width: int,
    omega: float,
    eps: float,
    mass: float,
    outer_boundary_condition: str,
):
    """Build exact NumPy/BLAS residual and analytical Jacobian for linear readout ``W``."""

    P, dP, ddP = model.eval_stage_basis_and_jets(
        geom["xx0"], theta, arch=arch, width=width, omega=omega, xp=np
    )
    _P0, dP0, _ddP0 = model.eval_stage_basis_and_jets(
        np.asarray([0.0], dtype=np.float64),
        theta,
        arch=arch,
        width=width,
        omega=omega,
        xp=np,
    )
    Po, dPo, _ddPo = model.eval_stage_basis_and_jets(
        geom["out_xx0"], theta, arch=arch, width=width, omega=omega, xp=np
    )

    r_int = geom["r_int"]
    r1_int = geom["r1_int"]
    r2_int = geom["r2_int"]
    inv_s = geom["inv_s"]
    inv_s3 = geom["inv_s3"]
    inv_s5 = geom["inv_s5"]
    w_int = geom["w_int"]

    Pr = dP / r1_int[None, :]
    Prr = ddP / (r1_int[None, :] ** 2) - dP * (r2_int / (r1_int**3))[None, :]
    b_lin_r2r = (
        (r_int * r_int * inv_s)[None, :] * Prr
        + (2.0 * r_int * inv_s3)[None, :] * Pr
        - (3.0 * r_int * r_int * inv_s5)[None, :] * P
    )
    bu = P * inv_s[None, :]

    r1_0 = geom["r1_0"]
    w_0 = geom["w_0"]
    j_0_row = (w_0 * eps * dP0[:, 0] / r1_0)[None, :]

    r_out = geom["r_out"]
    r1_out = geom["r1_out"]
    inv_so = geom["inv_so"]
    inv_so3 = geom["inv_so3"]
    w_bc = geom["w_bc"]
    Pro = dPo / r1_out[None, :]
    if outer_boundary_condition == "first_order_robin":
        b_bc = (1.0 + r_out)[None, :] * (
            (r_out * inv_so)[None, :] * Pro + inv_so3[None, :] * Po
        )
    else:
        b_bc = (r_out**3 * inv_so)[None, :] * Pro + (
            r_out * r_out * inv_so3
        )[None, :] * Po
    j_bc = (w_bc * eps)[:, None] * b_bc.T

    fb = base_jets["fb"]
    dfb = base_jets["dfb"]
    ddfb = base_jets["ddfb"]
    dfb0 = float(base_jets["dfb0"][0])
    fbo = base_jets["fbo"]
    dfbo = base_jets["dfbo"]

    fr_base = dfb / r1_int
    frr_base = ddfb / (r1_int * r1_int) - dfb * r2_int / (r1_int**3)
    lin_base = (
        (r_int * r_int * inv_s) * frr_base
        + (2.0 * r_int * inv_s3) * fr_base
        - (3.0 * r_int * r_int * inv_s5) * fb
    )
    u_base = fb * inv_s
    fro_base = dfbo / r1_out
    if outer_boundary_condition == "first_order_robin":
        bc_base = (1.0 + r_out) * ((r_out * inv_so) * fro_base + inv_so3 * fbo)
    else:
        bc_base = (
            (r_out**3 * inv_so) * fro_base + (r_out * r_out * inv_so3) * fbo - 2.0 * mass
        )

    def eval_res(w_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        u = u_base + eps * (w_vec @ bu)
        if np.any(mass + 2.0 * r_int * (1.0 + u) <= 0.0):
            return np.empty((0,), dtype=np.float64), False
        n_val = equation.nonlinear_term(r_int, u, mass, xp=np)
        r2r = lin_base + eps * (w_vec @ b_lin_r2r) + (r_int * r_int) * n_val
        res_i = w_int * r2r
        res_0 = np.asarray(
            [w_0 * (dfb0 + eps * float(w_vec @ dP0[:, 0])) / r1_0], dtype=np.float64
        )
        res_b = w_bc * (bc_base + eps * (w_vec @ b_bc))
        res = np.concatenate((res_i, res_0, res_b))
        ok = bool(np.all(np.isfinite(res)))
        return res, ok

    def eval_res_and_jac(w_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        u = u_base + eps * (w_vec @ bu)
        if np.any(mass + 2.0 * r_int * (1.0 + u) <= 0.0):
            return (
                np.empty((0,), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
                False,
            )
        n_val, dn_du = equation.nonlinear_term_and_du(r_int, u, mass, xp=np)
        r2r = lin_base + eps * (w_vec @ b_lin_r2r) + (r_int * r_int) * n_val
        res_i = w_int * r2r
        res_0 = np.asarray(
            [w_0 * (dfb0 + eps * float(w_vec @ dP0[:, 0])) / r1_0], dtype=np.float64
        )
        res_b = w_bc * (bc_base + eps * (w_vec @ b_bc))
        res = np.concatenate((res_i, res_0, res_b))
        j_i = (w_int * eps)[:, None] * (
            b_lin_r2r.T + (r_int * r_int * dn_du)[:, None] * bu.T
        )
        jac = np.vstack((j_i, j_0_row, j_bc))
        ok = bool(np.all(np.isfinite(res)) and np.all(np.isfinite(jac)))
        return res, jac, ok

    return eval_res, eval_res_and_jac


def _get_stage_kernels(
    *,
    arch: str,
    width: int,
    n_coll: int,
    n_out: int,
    outer_boundary_condition: str,
):
    """Compile and cache JAX residual, full Jacobian, and value+grad kernels."""

    key = (str(arch), int(width), int(n_coll), int(n_out), str(outer_boundary_condition))
    cached = _STAGE_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    config.enable_jax_x64()
    import jax
    import jax.numpy as jnp

    n_lin = int(width) + 1

    def full_res(p, ctx):
        (
            xx0_j,
            out_xx0_j,
            fb,
            dfb,
            ddfb,
            dfb0,
            fbo,
            dfbo,
            r_int,
            r1_int,
            r2_int,
            inv_s,
            inv_s3,
            inv_s5,
            w_int,
            r1_0,
            w_0,
            r_out,
            r1_out,
            inv_so,
            inv_so3,
            w_bc,
            omega_j,
            eps_j,
            mass_j,
        ) = ctx
        w_vec = p[:n_lin]
        theta = p[n_lin:]

        P, dP, ddP = model.eval_stage_basis_and_jets(
            xx0_j, theta, arch=arch, width=width, omega=omega_j, xp=jnp
        )
        f_c = fb + eps_j * (w_vec @ P)
        df_c = dfb + eps_j * (w_vec @ dP)
        ddf_c = ddfb + eps_j * (w_vec @ ddP)
        fr_c = df_c / r1_int
        frr_c = ddf_c / (r1_int * r1_int) - df_c * r2_int / (r1_int**3)
        u = f_c * inv_s
        n_val = equation.nonlinear_term(r_int, u, mass_j, xp=jnp)
        r2r = (
            (r_int * r_int * inv_s) * frr_c
            + (2.0 * r_int * inv_s3) * fr_c
            - (3.0 * r_int * r_int * inv_s5) * f_c
            + (r_int * r_int) * n_val
        )
        res_i = w_int * r2r

        _P0, dP0, _ddP0 = model.eval_stage_basis_and_jets(
            jnp.asarray([0.0], dtype=jnp.float64),
            theta,
            arch=arch,
            width=width,
            omega=omega_j,
            xp=jnp,
        )
        res_0 = jnp.asarray([w_0 * (dfb0 + eps_j * (w_vec @ dP0[:, 0])) / r1_0])

        Po, dPo, _ddPo = model.eval_stage_basis_and_jets(
            out_xx0_j, theta, arch=arch, width=width, omega=omega_j, xp=jnp
        )
        fo_c = fbo + eps_j * (w_vec @ Po)
        dfo_c = dfbo + eps_j * (w_vec @ dPo)
        fro_c = dfo_c / r1_out
        if outer_boundary_condition == "first_order_robin":
            res_b = w_bc * (1.0 + r_out) * ((r_out * inv_so) * fro_c + inv_so3 * fo_c)
        else:
            res_b = w_bc * (
                (r_out**3 * inv_so) * fro_c
                + (r_out * r_out * inv_so3) * fo_c
                - 2.0 * mass_j
            )

        res = jnp.concatenate((res_i, res_0, res_b))
        ok = jnp.all(mass_j + 2.0 * r_int * (1.0 + u) > 0.0) & jnp.all(jnp.isfinite(res))
        return res, ok

    def scalar_objective(p, ctx):
        res, ok = full_res(p, ctx)
        return jnp.where(ok, 0.5 * jnp.sum(res * res), jnp.inf)

    kernels = (
        jax.jit(full_res),
        jax.jit(jax.jacfwd(lambda p, ctx: full_res(p, ctx)[0], argnums=0)),
        jax.jit(scalar_objective),
    )
    _STAGE_KERNEL_CACHE[key] = kernels
    return kernels


def _base_jets_for_grid(
    base_params: Mapping[str, Any], xx0: np.ndarray, out_xx0: np.ndarray
) -> dict[str, np.ndarray]:
    fb, dfb, ddfb = model.raw_and_xx0_jets(base_params, xx0, xp=np)
    _fb0, dfb0, _ddfb0 = model.raw_and_xx0_jets(
        base_params, np.asarray([0.0], dtype=np.float64), xp=np
    )
    fbo, dfbo, _ddfbo = model.raw_and_xx0_jets(base_params, out_xx0, xp=np)
    return {
        "fb": np.asarray(fb, dtype=np.float64),
        "dfb": np.asarray(dfb, dtype=np.float64),
        "ddfb": np.asarray(ddfb, dtype=np.float64),
        "dfb0": np.asarray(dfb0, dtype=np.float64),
        "fbo": np.asarray(fbo, dtype=np.float64),
        "dfbo": np.asarray(dfbo, dtype=np.float64),
    }


def _pack_jax_ctx(
    geom: Mapping[str, Any],
    base_jets: Mapping[str, np.ndarray],
    *,
    omega: float,
    eps: float,
    mass: float,
):
    config.enable_jax_x64()
    import jax.numpy as jnp

    return (
        jnp.asarray(geom["xx0"], dtype=jnp.float64),
        jnp.asarray(geom["out_xx0"], dtype=jnp.float64),
        jnp.asarray(base_jets["fb"], dtype=jnp.float64),
        jnp.asarray(base_jets["dfb"], dtype=jnp.float64),
        jnp.asarray(base_jets["ddfb"], dtype=jnp.float64),
        jnp.asarray(float(base_jets["dfb0"][0]), dtype=jnp.float64),
        jnp.asarray(base_jets["fbo"], dtype=jnp.float64),
        jnp.asarray(base_jets["dfbo"], dtype=jnp.float64),
        jnp.asarray(geom["r_int"], dtype=jnp.float64),
        jnp.asarray(geom["r1_int"], dtype=jnp.float64),
        jnp.asarray(geom["r2_int"], dtype=jnp.float64),
        jnp.asarray(geom["inv_s"], dtype=jnp.float64),
        jnp.asarray(geom["inv_s3"], dtype=jnp.float64),
        jnp.asarray(geom["inv_s5"], dtype=jnp.float64),
        jnp.asarray(geom["w_int"], dtype=jnp.float64),
        jnp.asarray(float(geom["r1_0"]), dtype=jnp.float64),
        jnp.asarray(float(geom["w_0"]), dtype=jnp.float64),
        jnp.asarray(geom["r_out"], dtype=jnp.float64),
        jnp.asarray(geom["r1_out"], dtype=jnp.float64),
        jnp.asarray(geom["inv_so"], dtype=jnp.float64),
        jnp.asarray(geom["inv_so3"], dtype=jnp.float64),
        jnp.asarray(geom["w_bc"], dtype=jnp.float64),
        jnp.asarray(float(omega), dtype=jnp.float64),
        jnp.asarray(float(eps), dtype=jnp.float64),
        jnp.asarray(float(mass), dtype=jnp.float64),
    )


def fit_single_stage(
    *,
    stage_index: int,
    base_stages: Sequence[Mapping[str, Any]],
    stage_spec: Mapping[str, Any],
    solver_config: config.SolverConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one new additive stage on top of frozen ``base_stages``."""

    t_start = perf_counter()
    arch = str(stage_spec["arch"])
    width = int(stage_spec["width"])
    omega = float(stage_spec["omega"])
    n_coll = int(stage_spec["Nxx0"])
    optimizer = str(stage_spec["optimizer"])
    steps = int(stage_spec["steps"])
    freeze_trunk = bool(stage_spec["freeze_trunk"])
    max_stage_amplitude = float(stage_spec["max_stage_amplitude"])

    geometry = solver_config.geometry
    ampl = float(geometry["AMPL"])
    sinhw = float(geometry["SINHW"])
    mass = float(solver_config.physics["m"])
    loss_cfg = solver_config.loss
    collocation = solver_config.collocation
    training = solver_config.training
    anti_alias_guard = bool(training["anti_alias_guard"])
    base_seed = int(training["seed"])
    core_center_fraction = float(solver_config.architecture["core_center_fraction"])

    base_params: dict[str, Any] = {"kind": "multistage", "stages": list(base_stages)}
    eps = _stage_residual_scale(base_params, solver_config)

    xx0 = np.asarray(
        coordinates.cell_centered_xx0(
            Nxx0=n_coll,
            xx0_min=float(collocation["xx0_min"]),
            xx0_max=float(collocation["xx0_max"]),
            xp=np,
        ),
        dtype=np.float64,
    )
    out_xx0 = np.asarray(
        coordinates.outer_boundary_xx0(
            xx0,
            region=str(loss_cfg["outer_boundary_region"]),
            ampl=ampl,
            sinhw=sinhw,
            r_min=loss_cfg.get("outer_boundary_r_min"),
            xp=np,
        ),
        dtype=np.float64,
    )
    xx0_mid = _midpoint_holdout_xx0(
        xx0,
        xx0_min=float(collocation["xx0_min"]),
        xx0_max=float(collocation["xx0_max"]),
    )
    out_xx0_mid = out_xx0

    geom = _precompute_grid_geometry(
        xx0,
        out_xx0,
        ampl=ampl,
        sinhw=sinhw,
        interior_weight=float(loss_cfg["interior_weight"]),
        origin_regularity_weight=float(loss_cfg["origin_regularity_weight"]),
        outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
        outer_boundary_weight=float(loss_cfg["outer_boundary_weight"]),
        residual_weighting=str(loss_cfg["residual_weighting"]),
    )
    geom_mid = _precompute_grid_geometry(
        xx0_mid,
        out_xx0_mid,
        ampl=ampl,
        sinhw=sinhw,
        interior_weight=float(loss_cfg["interior_weight"]),
        origin_regularity_weight=float(loss_cfg["origin_regularity_weight"]),
        outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
        outer_boundary_weight=float(loss_cfg["outer_boundary_weight"]),
        residual_weighting=str(loss_cfg["residual_weighting"]),
    )

    base_jets = _base_jets_for_grid(base_params, xx0, out_xx0)
    base_jets_mid = _base_jets_for_grid(base_params, xx0_mid, out_xx0_mid)

    theta = init_stage_trunk(
        arch,
        width,
        omega,
        base_seed + 1009 * stage_index,
        core_center_fraction=core_center_fraction,
    )
    w_vec = np.zeros((width + 1,), dtype=np.float64)

    def _linear_readout_steps(
        w_init: np.ndarray,
        theta_fixed: np.ndarray,
        n_iters: int,
        mid_start_ref: float,
    ) -> tuple[np.ndarray, float, float, int]:
        eval_res, eval_res_and_jac = _build_linear_readout_system(
            theta_fixed,
            base_jets,
            geom,
            arch=arch,
            width=width,
            omega=omega,
            eps=eps,
            mass=mass,
            outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
        )
        eval_res_mid, _ = _build_linear_readout_system(
            theta_fixed,
            base_jets_mid,
            geom_mid,
            arch=arch,
            width=width,
            omega=omega,
            eps=eps,
            mass=mass,
            outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
        )
        w_cur = w_init.copy()
        res_cur, jac_cur, ok_cur = eval_res_and_jac(w_cur)
        if not ok_cur:
            return w_cur, float("inf"), float("inf"), 0
        norm_cur = float(np.linalg.norm(res_cur))
        rm_cur, ok_m_cur = eval_res_mid(w_cur)
        mid_cur = float(np.linalg.norm(rm_cur)) if ok_m_cur else float("inf")
        accepted = 0

        for _ in range(n_iters):
            c_norms = np.linalg.norm(jac_cur, axis=0)
            max_col = float(np.max(c_norms)) if c_norms.size else 1.0
            col_scale = np.maximum(c_norms, max(1.0e-10 * max_col, 1.0e-15))
            j_scaled = jac_cur / col_scale[None, :]
            try:
                u_mat, s_vals, vt_mat = np.linalg.svd(j_scaled, full_matrices=False)
            except np.linalg.LinAlgError:
                break
            utr = u_mat.T @ res_cur
            smax = float(s_vals[0]) if s_vals.size else 1.0

            best_w = w_cur
            best_norm = norm_cur
            best_mid = mid_cur
            best_score = (
                math.hypot(norm_cur, mid_cur) if anti_alias_guard else norm_cur
            )
            step_improved = False

            for rel_ridge in _RIDGE_LADDER:
                lam = max(rel_ridge * smax, 1.0e-30)
                coeffs = -(s_vals / (s_vals * s_vals + lam * lam)) * utr
                dw = (vt_mat.T @ coeffs) / col_scale
                for alpha in (1.0, 0.5, 0.25):
                    w_try = w_cur + alpha * dw
                    if eps * float(np.max(np.abs(w_try))) > max_stage_amplitude:
                        continue
                    r_try, ok_try = eval_res(w_try)
                    if not ok_try:
                        continue
                    n_try = float(np.linalg.norm(r_try))
                    if n_try >= norm_cur:
                        continue
                    if anti_alias_guard:
                        rm_try, ok_m = eval_res_mid(w_try)
                        if not ok_m:
                            continue
                        nm_try = float(np.linalg.norm(rm_try))
                        if stage_index > 0 and nm_try > max(
                            1.05 * mid_start_ref, 3.0 * max(n_try, 1.0e-15)
                        ):
                            continue
                        score_try = math.hypot(n_try, nm_try)
                    else:
                        nm_try = n_try
                        score_try = n_try
                    if score_try < best_score:
                        best_w = w_try
                        best_norm = n_try
                        best_mid = nm_try
                        best_score = score_try
                        step_improved = True
                        break

            if not step_improved:
                break
            rel_improv = (norm_cur - best_norm) / max(norm_cur, 1.0e-30)
            w_cur = best_w
            norm_cur = best_norm
            mid_cur = best_mid
            accepted += 1
            if rel_improv < 1.0e-13 or norm_cur <= 1.0e-15:
                break
            res_cur, jac_cur, ok_cur = eval_res_and_jac(w_cur)
            if not ok_cur:
                break

        return w_cur, norm_cur, mid_cur, accepted

    eval_init, _ = _build_linear_readout_system(
        theta,
        base_jets,
        geom,
        arch=arch,
        width=width,
        omega=omega,
        eps=eps,
        mass=mass,
        outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
    )
    eval_init_mid, _ = _build_linear_readout_system(
        theta,
        base_jets_mid,
        geom_mid,
        arch=arch,
        width=width,
        omega=omega,
        eps=eps,
        mass=mass,
        outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
    )
    r_start, _ = eval_init(w_vec)
    norm_start = float(np.linalg.norm(r_start))
    rm_start, _ = eval_init_mid(w_vec)
    mid_norm_start = float(np.linalg.norm(rm_start))

    accepted_steps = 0
    stop_reason = "converged"
    norm_cur = norm_start
    mid_cur = mid_norm_start

    if freeze_trunk:
        w_vec, norm_cur, mid_cur, accepted_steps = _linear_readout_steps(
            w_vec, theta, steps, mid_norm_start
        )
        stop_reason = "freeze_trunk_varpro"
    else:
        w_vec, norm_cur, mid_cur, vp_steps = _linear_readout_steps(
            w_vec, theta, min(4, max(steps, 1)), mid_norm_start
        )
        accepted_steps += vp_steps
        full_eval, full_jac, scalar_obj = _get_stage_kernels(
            arch=arch,
            width=width,
            n_coll=n_coll,
            n_out=int(out_xx0.size),
            outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
        )
        ctx = _pack_jax_ctx(geom, base_jets, omega=omega, eps=eps, mass=mass)
        ctx_mid = _pack_jax_ctx(
            geom_mid, base_jets_mid, omega=omega, eps=eps, mass=mass
        )
        n_lin = width + 1
        p_cur = np.concatenate((w_vec, theta)).astype(np.float64, copy=False)
        best_guarded_p = p_cur.copy()
        best_guarded_mid = mid_cur

        if optimizer == "varpro_lm" and steps > 0:
            r_np = np.asarray(full_eval(p_cur, ctx)[0], dtype=np.float64)
            norm_cur = float(np.linalg.norm(r_np))
            lam = float(training["lm_init_damping"])
            stop_reason = "step_limit"
            for step in range(1, steps + 1):
                if norm_cur <= 1.0e-15:
                    stop_reason = "machine_floor"
                    break
                j_np = np.asarray(full_jac(p_cur, ctx), dtype=np.float64)
                if not np.all(np.isfinite(j_np)):
                    stop_reason = "nonfinite_jacobian"
                    break
                col_norm = np.maximum(np.linalg.norm(j_np, axis=0), 1.0e-10)
                j_scaled = j_np / col_norm[None, :]
                gram = j_scaled.T @ j_scaled
                grad = j_scaled.T @ r_np
                if float(np.linalg.norm(grad)) <= 1.0e-18:
                    stop_reason = "zero_gradient"
                    break

                step_accepted = False
                for _ in range(14):
                    mat = gram.copy()
                    mat.flat[:: len(p_cur) + 1] += lam
                    try:
                        ds = np.linalg.solve(mat, -grad)
                    except np.linalg.LinAlgError:
                        lam = min(lam * 10.0, 1.0e10)
                        continue
                    pred_red = float(-grad @ ds - 0.5 * (ds @ (gram @ ds)))
                    cand = p_cur + ds / col_norm
                    if eps * float(np.max(np.abs(cand[:n_lin]))) > max_stage_amplitude:
                        lam = min(lam * 4.0, 1.0e10)
                        continue
                    r_try, ok_try = full_eval(cand, ctx)
                    if bool(ok_try):
                        r_try_np = np.asarray(r_try, dtype=np.float64)
                        n_try = float(np.linalg.norm(r_try_np))
                        if n_try < norm_cur:
                            act_red = 0.5 * (norm_cur * norm_cur - n_try * n_try)
                            gain = act_red / max(pred_red, 1.0e-30)
                            rel_improv = (norm_cur - n_try) / max(norm_cur, 1.0e-30)
                            p_cur = cand
                            r_np = r_try_np
                            norm_cur = n_try
                            accepted_steps += 1
                            step_accepted = True
                            if gain > 0.75:
                                lam = max(lam / 3.0, 1.0e-14)
                            elif gain < 0.25:
                                lam = min(lam * 2.0, 1.0e8)
                            if anti_alias_guard and (step % 10 == 0 or step == steps):
                                rm_s, ok_m_s = full_eval(p_cur, ctx_mid)
                                if bool(ok_m_s):
                                    nm_s = float(
                                        np.linalg.norm(np.asarray(rm_s, dtype=np.float64))
                                    )
                                    mid_cur = nm_s
                                    if nm_s < best_guarded_mid:
                                        best_guarded_mid = nm_s
                                        best_guarded_p = p_cur.copy()
                            if rel_improv < 1.0e-12 and lam <= 1.0e-12:
                                stop_reason = "converged"
                            break
                    lam = min(lam * 4.0, 1.0e10)
                    if lam >= 1.0e10:
                        break
                if not step_accepted:
                    stop_reason = "damping_limit"
                    break
                if stop_reason == "converged":
                    break
            w_vec = p_cur[:n_lin]
            theta = p_cur[n_lin:]

        elif optimizer == "ssbroyden" and steps > 0:
            config.enable_jax_x64()
            import jax.numpy as jnp

            SSBroyden, run_optimization = load_ssbroyden_api()
            best_state = {
                "p": p_cur.copy(),
                "loss": float(scalar_obj(jnp.asarray(p_cur), ctx)),
            }

            def obj_fn(curr_p):
                return scalar_obj(curr_p, ctx)

            def cb(_iteration, curr_p, _state, curr_loss):
                val = float(curr_loss)
                if math.isfinite(val) and val < best_state["loss"]:
                    cand_np = np.asarray(curr_p, dtype=np.float64)
                    if eps * float(np.max(np.abs(cand_np[:n_lin]))) <= max_stage_amplitude:
                        best_state["loss"] = val
                        best_state["p"] = cand_np.copy()
                return False

            result = run_optimization(
                SSBroyden(
                    rtol=float(training["ssbroyden_rtol"]),
                    atol=float(training["ssbroyden_atol"]),
                ),
                obj_fn,
                jnp.asarray(p_cur, dtype=jnp.float64),
                maxiter=steps,
                callback=cb,
                verbose=False,
            )
            accepted_steps += int(result.num_iters)
            stop_reason = f"ssbroyden:{result.result}"
            p_cur = best_state["p"]
            w_vec = p_cur[:n_lin]
            theta = p_cur[n_lin:]

        w_vec, norm_cur, mid_cur, pol_steps = _linear_readout_steps(
            w_vec, theta, 3, mid_norm_start
        )
        accepted_steps += pol_steps

        if anti_alias_guard and stage_index > 0 and mid_cur > best_guarded_mid:
            p_cur = best_guarded_p
            w_vec = p_cur[:n_lin]
            theta = p_cur[n_lin:]
            r_fin, _ = full_eval(p_cur, ctx)
            norm_cur = float(np.linalg.norm(np.asarray(r_fin, dtype=np.float64)))
            mid_cur = best_guarded_mid
            stop_reason = f"{stop_reason}_reverted_mid_guard"

    stage_accepted = True
    if anti_alias_guard and stage_index > 0 and mid_cur >= mid_norm_start:
        w_vec = np.zeros((width + 1,), dtype=np.float64)
        norm_cur = norm_start
        mid_cur = mid_norm_start
        stage_accepted = False
        stop_reason = f"{stop_reason}_zeroed_no_mid_gain"

    stage_record = {
        "arch": arch,
        "width": width,
        "omega": omega,
        "eps": float(eps),
        "Nxx0": n_coll,
        "W": np.asarray(w_vec, dtype=np.float64),
        "theta": np.asarray(theta, dtype=np.float64),
    }
    stage_meta = {
        "stage_index": int(stage_index),
        "arch": arch,
        "width": width,
        "omega": omega,
        "Nxx0": n_coll,
        "optimizer": optimizer,
        "freeze_trunk": freeze_trunk,
        "eps": float(eps),
        "norm_start": float(norm_start),
        "norm_final": float(norm_cur),
        "mid_norm_start": float(mid_norm_start),
        "mid_norm_final": float(mid_cur),
        "max_abs_W": float(np.max(np.abs(w_vec))),
        "max_abs_eps_W": float(eps * np.max(np.abs(w_vec))),
        "accepted": bool(stage_accepted),
        "accepted_steps": int(accepted_steps),
        "stop_reason": stop_reason,
        "elapsed_seconds": float(perf_counter() - t_start),
    }
    return stage_record, stage_meta


def make_audit_xx0(
    *, xx0_min: float = 0.0, xx0_max: float = 1.0, count: int = 513
) -> np.ndarray:
    """Return independent off-grid native coordinates spanning ``(xx0_min, xx0_max)``."""

    # Chebyshev-like interior nodes avoid aligning with power-of-two cell centers.
    indices = np.arange(1, count + 1, dtype=np.float64)
    angles = math.pi * (indices - 0.5) / float(count)
    unit = 0.5 * (1.0 - np.cos(angles))
    return (xx0_min + (xx0_max - xx0_min) * unit).astype(np.float64, copy=False)


def audit_physics_1d(
    params: Mapping[str, Any], solver_config: config.SolverConfig
) -> dict[str, Any]:
    """Equation-only 513-point off-grid PDE and boundary audit (zero exact data)."""

    geometry = solver_config.geometry
    ampl = float(geometry["AMPL"])
    sinhw = float(geometry["SINHW"])
    mass = float(solver_config.physics["m"])
    loss_cfg = solver_config.loss
    collocation = solver_config.collocation

    xx_audit = make_audit_xx0(
        xx0_min=float(collocation["xx0_min"]),
        xx0_max=float(collocation["xx0_max"]),
        count=513,
    )
    r_audit = coordinates.radius_from_xx0(xx_audit, ampl=ampl, sinhw=sinhw, xp=np)
    f_a, df_a, ddf_a = model.raw_and_xx0_jets(params, xx_audit, xp=np)
    fr_a, frr_a = coordinates.radial_derivatives_from_xx0(
        xx_audit, df_a, ddf_a, ampl=ampl, sinhw=sinhw, xp=np
    )
    r2r = equation.regularized_residual_from_raw_radial_jets(
        r_audit, f_a, fr_a, frr_a, mass, xp=np
    )
    balanced_r2r = np.sqrt(1.0 + r_audit * r_audit) * r2r

    _f0, df0, _ddf0 = model.raw_and_xx0_jets(
        params, np.asarray([0.0], dtype=np.float64), xp=np
    )
    origin_ur = float(df0[0] / coordinates.dr_dxx0(0.0, ampl=ampl, sinhw=sinhw, xp=np))

    out_xx0 = np.asarray(
        coordinates.outer_boundary_xx0(
            xx_audit,
            region=str(loss_cfg["outer_boundary_region"]),
            ampl=ampl,
            sinhw=sinhw,
            r_min=loss_cfg.get("outer_boundary_r_min"),
            xp=np,
        ),
        dtype=np.float64,
    )
    r_out = coordinates.radius_from_xx0(out_xx0, ampl=ampl, sinhw=sinhw, xp=np)
    fo, dfo, ddfo = model.raw_and_xx0_jets(params, out_xx0, xp=np)
    fro, _frro = coordinates.radial_derivatives_from_xx0(
        out_xx0, dfo, ddfo, ampl=ampl, sinhw=sinhw, xp=np
    )
    outer_res = loss.outer_boundary_residual_from_raw_radial_jets(
        r_out,
        fo,
        fro,
        mass,
        condition=str(loss_cfg["outer_boundary_condition"]),
        xp=np,
    )

    windows: dict[str, dict[str, float]] = {}
    for lo, hi in _AUDIT_WINDOWS:
        mask = (r_audit >= lo) & (r_audit <= hi)
        if not np.any(mask):
            continue
        label = f"{lo:g}-{hi:g}"
        windows[label] = {
            "max_abs_r2R": float(np.max(np.abs(r2r[mask]))),
            "rms_r2R": float(np.sqrt(np.mean(r2r[mask] ** 2))),
            "max_abs_balanced_r2R": float(np.max(np.abs(balanced_r2r[mask]))),
            "rms_balanced_r2R": float(np.sqrt(np.mean(balanced_r2r[mask] ** 2))),
        }

    return {
        "n_points": int(xx_audit.size),
        "rms_r2R": float(np.sqrt(np.mean(r2r * r2r))),
        "max_abs_r2R": float(np.max(np.abs(r2r))),
        "rms_ansatz_balanced_r2R": float(np.sqrt(np.mean(balanced_r2r * balanced_r2r))),
        "max_abs_ansatz_balanced_r2R": float(np.max(np.abs(balanced_r2r))),
        "origin_abs_ur": float(abs(origin_ur)),
        "outer_boundary_rms": float(np.sqrt(np.mean(outer_res * outer_res))),
        "windows": windows,
    }


def _standard_loss_diagnostics(
    params: Mapping[str, Any], solver_config: config.SolverConfig
) -> tuple[float, dict[str, float]]:
    config.enable_jax_x64()
    import jax.numpy as jnp

    collocation = solver_config.collocation
    geometry = solver_config.geometry
    loss_cfg = solver_config.loss
    xx0 = coordinates.cell_centered_xx0(
        Nxx0=int(collocation["Nxx0"]),
        xx0_min=float(collocation["xx0_min"]),
        xx0_max=float(collocation["xx0_max"]),
        xp=jnp,
    )
    outer_xx0 = coordinates.outer_boundary_xx0(
        xx0,
        region=str(loss_cfg["outer_boundary_region"]),
        ampl=float(geometry["AMPL"]),
        sinhw=float(geometry["SINHW"]),
        r_min=loss_cfg.get("outer_boundary_r_min"),
        xp=jnp,
    )
    jax_params = {
        "kind": "multistage",
        "stages": [
            {
                **stage,
                "W": jnp.asarray(stage["W"], dtype=jnp.float64),
                "theta": jnp.asarray(stage["theta"], dtype=jnp.float64),
            }
            for stage in params["stages"]
        ],
    }
    total, components = loss.compute_loss(
        jax_params,
        xx0,
        outer_xx0,
        ampl=float(geometry["AMPL"]),
        sinhw=float(geometry["SINHW"]),
        m=float(solver_config.physics["m"]),
        interior_weight=float(loss_cfg["interior_weight"]),
        origin_regularity_weight=float(loss_cfg["origin_regularity_weight"]),
        outer_boundary_condition=str(loss_cfg["outer_boundary_condition"]),
        outer_boundary_weight=float(loss_cfg["outer_boundary_weight"]),
    )
    return float(total), {name: float(value) for name, value in components.items()}


def run_multistage_training(
    solver_config: config.SolverConfig,
    output_dir: str | Path,
    *,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    """Train a sequential multi-stage 1D PINN and save versioned atomic NPZ checkpoints."""

    t_all = perf_counter()
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    parent_hash: str | None = None
    stages: list[dict[str, Any]] = []
    stage_summaries: list[dict[str, Any]] = []
    if resume_checkpoint is not None:
        loaded_params, loaded_metadata = checkpoint.load_checkpoint(resume_checkpoint)
        checkpoint.validate_resume(loaded_metadata, solver_config)
        stages = [
            {
                **stage,
                "W": np.asarray(stage["W"], dtype=np.float64),
                "theta": np.asarray(stage["theta"], dtype=np.float64),
            }
            for stage in loaded_params["stages"]
        ]
        parent_hash = checkpoint.sha256_file(resume_checkpoint)
        loaded_diag = loaded_metadata.get("diagnostics", {})
        if isinstance(loaded_diag, Mapping) and isinstance(
            loaded_diag.get("stages"), list
        ):
            stage_summaries = list(loaded_diag["stages"])
        print(
            f"Continuing multistage run from {resume_checkpoint} "
            f"({len(stages)} frozen stage(s), sha256={parent_hash})",
            flush=True,
        )

    stage_specs = solver_config.architecture["stages"]
    total_stages = len(stage_specs)
    save_stages = bool(solver_config.training["save_stage_checkpoints"])
    start_index = len(stages)

    for stage_index in range(start_index, total_stages):
        spec = stage_specs[stage_index]
        stage_record, stage_meta = fit_single_stage(
            stage_index=stage_index,
            base_stages=stages,
            stage_spec=spec,
            solver_config=solver_config,
        )
        stages.append(stage_record)
        current_params = {"kind": "multistage", "stages": stages}
        offgrid = audit_physics_1d(current_params, solver_config)
        stage_meta["offgrid_rms_r2R"] = offgrid["rms_r2R"]
        stage_meta["offgrid_rms_balanced_r2R"] = offgrid["rms_ansatz_balanced_r2R"]
        stage_summaries.append(stage_meta)

        print(
            f"Stage {stage_index + 1}/{total_stages} "
            f"({spec['arch']} w={spec['width']} omega={spec['omega']:g} Nxx0={spec['Nxx0']}) | "
            f"eps={stage_meta['eps']:.3e} | "
            f"weighted_norm={stage_meta['norm_start']:.3e}->{stage_meta['norm_final']:.3e} | "
            f"offgrid_r2R={offgrid['rms_r2R']:.3e} | "
            f"elapsed={stage_meta['elapsed_seconds']:.3f}s ({stage_meta['stop_reason']})",
            flush=True,
        )

        if save_stages:
            total_loss, components = _standard_loss_diagnostics(
                current_params, solver_config
            )
            stage_metadata = checkpoint.build_metadata(
                solver_config,
                stage=f"stage_{stage_index:02d}",
                step=stage_index + 1,
                parent_checkpoint_sha256=parent_hash,
                accepted_stages=stages,
                diagnostics={
                    "total_loss": total_loss,
                    "components": components,
                    "offgrid_audit": offgrid,
                    "stages": stage_summaries,
                },
            )
            checkpoint.save_checkpoint(
                destination / f"checkpoint_stage_{stage_index:02d}.npz",
                current_params,
                stage_metadata,
            )

    final_params = {"kind": "multistage", "stages": stages}
    total_loss, components = _standard_loss_diagnostics(final_params, solver_config)
    final_offgrid = audit_physics_1d(final_params, solver_config)
    total_elapsed = float(perf_counter() - t_all)
    final_metadata = checkpoint.build_metadata(
        solver_config,
        stage="complete",
        step=len(stages),
        parent_checkpoint_sha256=parent_hash,
        accepted_stages=stages,
        diagnostics={
            "total_loss": total_loss,
            "components": components,
            "offgrid_audit": final_offgrid,
            "stages": stage_summaries,
            "total_elapsed_seconds": total_elapsed,
        },
    )
    final_path = destination / "checkpoint_final.npz"
    checkpoint.save_checkpoint(final_path, final_params, final_metadata)
    print(
        f"Multistage training complete ({len(stages)} stages in {total_elapsed:.3f}s) | "
        f"loss={total_loss:.6e} | offgrid_r2R={final_offgrid['rms_r2R']:.3e} | "
        f"Saved {final_path}",
        flush=True,
    )
    return final_path
