"""Wide aligned-spin operator with frozen isolated-spin and nonspinning orbital fields.

The first field sums two isolated-spin contributions and the residual-conditioned
orbital operator at the same mass ratio with zero spins. Each later correction
adds a regular field. Only the total focal fields enter the two ADM identities.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import (
    checkpoint,
    config,
    coordinates,
    global_jax_fit,
    model,
    multistage,
    pn_core,
    pn_fit,
    pn_model,
    pn_sensor_branch,
    pn_wide_fit,
)

FORMAT = "pinndorama_spin_orbit_operator_v1"


@dataclass(frozen=True)
class Snapshot:
    isolated: object
    orbital_config: object
    orbital_branch: dict
    orbital_stage: dict
    corrections: list
    metadata: dict
    sha256: str | None


def _orbital_config(cfg, settings, degree, trunk):
    fields = dict(settings)
    for name in ("widths_over_mass", "short_widths_over_mass"):
        fields[name] = tuple(fields[name])
    core = pn_core.CoreSpec(**fields)
    if core.size != 40 or core.short_widths_over_mass or cfg.core is None or cfg.core.size != 116:
        raise ValueError(
            "spin-orbit checkpoint requires the orbital 40-channel and correcting 116-channel cores"
        )
    if type(degree) is not int or degree <= 0:
        raise ValueError("invalid embedded orbital polynomial degree")
    spec = config._validate_multistage_stage(trunk, 0, allow_small_nxx2=True)
    if spec["arch"] != "azimuthal_fourier_rf_tanh" or not spec["freeze_trunk"]:
        raise ValueError("invalid embedded orbital Fourier representation")
    run = replace(cfg.run, architecture=replace(cfg.run.architecture, stages=(spec,)))
    return replace(cfg, core=core, wide=replace(cfg.wide, degree=degree), run=run)


def _orbit_arrays(cfg, branch, stage, rank):
    shapes = dict(
        core_head=(cfg.rank, cfg.core.size),
        core_eps=(),
        momenta=(cfg.rank, 2),
        mean=(pn_sensor_branch.SENSORS,),
        dev=(pn_sensor_branch.SENSORS,),
        pca=(pn_sensor_branch.SENSORS, rank),
    )
    spec = cfg.run.architecture.stages[0]
    layout = dict(
        head=(cfg.rank + rank, model.readout_param_size(spec)), eps=(), theta=(model.trunk_param_size(spec),)
    )
    if set(branch) != set(shapes) or set(stage) != set(layout):
        raise ValueError("unexpected orbital arrays")
    branch = {k: pn_model._float_array(branch[k], sh, k) for k, sh in shapes.items()}
    if np.any(branch["dev"] <= 0):
        raise ValueError("the orbital sensor normalization must be positive")
    return branch, {k: pn_model._float_array(stage[k], sh, k) for k, sh in layout.items()}


def _correction(cfg, index, values):
    shapes = pn_model._stage_shapes(cfg, index)
    if set(shapes) != set(values):
        raise ValueError("invalid spin-orbit correction arrays")
    return {k: pn_model._float_array(values[k], sh, k) for k, sh in shapes.items()}


def _save(path, state, *, extra_arrays=None):
    from . import pn_isolated_spin

    arrays = {"metadata_json": np.frombuffer(checkpoint._json_bytes(state.metadata), np.uint8)}
    groups = [
        ("iso_", pn_isolated_spin.pack(state.isolated)),
        ("orb_", state.orbital_branch),
        ("fourier_", state.orbital_stage),
    ]
    groups.extend((f"c{i}_", v) for i, v in enumerate(state.corrections))
    for prefix, data in groups:
        arrays.update({prefix + k: np.asarray(v) for k, v in data.items()})
    if extra_arrays is not None:
        if set(arrays) & set(extra_arrays):
            raise ValueError("duplicate keys in spin-orbit checkpoint")
        arrays.update(extra_arrays)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                not np.array_equal(saved[k], v) for k, v in arrays.items()
            ):
                raise ValueError("spin-orbit destination contains a different checkpoint")
        return checkpoint.sha256(path)
    return checkpoint._atomic_write_npz(path, arrays)


def bootstrap(cfg, orbit_cfg, orbit_path, isolated_path, path):
    """Embed both authenticated frozen fields. The saved operator needs neither source file."""
    from . import pn_isolated_spin

    if (
        cfg.wide is None
        or orbit_cfg.wide is None
        or (
            cfg.wide.separation != orbit_cfg.wide.separation
            or not np.array_equal(cfg.wide.bounds, orbit_cfg.wide.bounds)
            or cfg.nrpypn_revision != orbit_cfg.nrpypn_revision
            or cfg.run.geometry != orbit_cfg.run.geometry
        )
    ):
        raise ValueError("orbital predictor has incompatible parameter features, geometry or spatial trunk")
    branch, stages, orbit_meta, orbit_sha = pn_sensor_branch.read(orbit_cfg, orbit_path)
    if len(stages) != 1:
        raise ValueError("the spin-orbit prior needs the single accepted orbital Fourier correction")
    isolated, _, iso_sha = pn_isolated_spin.load(isolated_path)
    rank = pn_sensor_branch.Settings(**orbit_meta["branch"]).rank
    orbital_cfg = _orbital_config(
        cfg, asdict(orbit_cfg.core), orbit_cfg.wide.degree, orbit_cfg.run.architecture.stages[0]
    )
    branch, stage = _orbit_arrays(orbital_cfg, branch, stages[0], rank)
    table = checkpoint.sha256(cfg.table_path)
    info = dict(
        format=FORMAT,
        schema_version=1,
        stage_count=1,
        history=[dict(stage=1)],
        parent_checkpoint_sha256=None,
        identity=pn_wide_fit.identity(cfg, table),
        orbital_identity=orbit_meta["identity"],
        orbital_checkpoint_sha256=orbit_sha,
        isolated_checkpoint_sha256=iso_sha,
        orbital_core=asdict(orbit_cfg.core),
        orbital_degree=orbit_cfg.wide.degree,
        orbital_trunk=orbit_cfg.run.architecture.stages[0],
        orbital_sensor=orbit_meta["branch"],
        orbital_sensor_format=pn_sensor_branch.FORMAT,
    )
    if Path(path).is_file():
        saved = read(cfg, path, for_training=True)
        if (
            "orbital_degree" not in saved.metadata
            and orbit_cfg.wide.degree == cfg.wide.degree
            and (orbit_cfg.run.architecture.stages[0] == cfg.run.architecture.stages[0])
        ):
            # A stage-one snapshot created before the two branches had independent degrees.
            info.pop("orbital_degree")
            info.pop("orbital_trunk")
    return _save(path, Snapshot(isolated, orbital_cfg, branch, stage, [], info, None))


def _read_arrays(cfg, f, digest, for_training, expected_format, extra_keys=()):
    from . import pn_isolated_spin

    raw = f["metadata_json"]
    if raw.shape != (raw.size,) or raw.dtype != np.uint8:
        raise ValueError("invalid spin-orbit checkpoint metadata")
    info = json.loads(raw.tobytes())
    if (
        info.get("format") != expected_format
        or info.get("schema_version") != 1
        or info.get("orbital_sensor_format") != pn_sensor_branch.FORMAT
    ):
        raise ValueError("unrecognized spin-orbit checkpoint")
    n = info["stage_count"]
    if (
        type(n) is not int
        or not 1 <= n <= cfg.stage_count + 1
        or len(info["history"]) != n
        or not all(
            pn_model._digest(info.get(k), 64)
            for k in ("orbital_checkpoint_sha256", "isolated_checkpoint_sha256")
        )
        or (n == 1 and info["parent_checkpoint_sha256"] is not None)
        or (n > 1 and not pn_model._digest(info["parent_checkpoint_sha256"], 64))
    ):
        raise ValueError("invalid spin-orbit checkpoint lineage")
    table = info["identity"]["pn_table"]
    if not pn_model._digest(table, 64) or info["identity"] != pn_wide_fit.identity(
        cfg, checkpoint.sha256(cfg.table_path) if for_training else table
    ):
        raise ValueError("spin-orbit checkpoint scientific settings differ")
    # The first packaged stage-one snapshot required matching interaction and orbital bases.
    orbital = _orbital_config(
        cfg,
        info["orbital_core"],
        info.get("orbital_degree", cfg.wide.degree),
        info.get("orbital_trunk", cfg.run.architecture.stages[0]),
    )
    rank = pn_sensor_branch.Settings(**info["orbital_sensor"]).rank
    keys = {"metadata_json", *extra_keys}

    def take(prefix):
        subset = {k.removeprefix(prefix): f[k] for k in f if k.startswith(prefix)}
        keys.update(prefix + k for k in subset)
        return subset

    isolated = pn_isolated_spin.unpack(take("iso_"))
    branch, stage = _orbit_arrays(orbital, take("orb_"), take("fourier_"), rank)
    corrections = [_correction(cfg, i, take(f"c{i}_")) for i in range(n - 1)]
    if keys != set(f.files):
        raise ValueError("unexpected spin-orbit checkpoint payload")

    return Snapshot(isolated, orbital, branch, stage, corrections, info, digest)


def read(cfg, path, *, for_training=False):
    """Validate and reload all numeric weights. Evaluation does not need a training table."""
    config.enable_jax_x64()
    with np.load(path, allow_pickle=False) as archive:
        return _read_arrays(cfg, archive, checkpoint.sha256(path), for_training, FORMAT)


def _append(cfg, parent, new_correction, stage_history, source_checkpoint_sha):
    if parent.sha256 != source_checkpoint_sha or not pn_model._digest(source_checkpoint_sha, 64):
        raise ValueError("spin-orbit correction parent checksum disagrees")
    idx = len(parent.corrections)
    if idx >= cfg.stage_count or stage_history.get("stage") != idx + 2:
        raise ValueError("unexpected spin-orbit correction stage number")
    if parent.metadata["identity"] != pn_wide_fit.identity(cfg, checkpoint.sha256(cfg.table_path)):
        raise ValueError("spin-orbit continuation requires the original physics and training design")
    correction = _correction(cfg, idx, new_correction)
    info = {
        **parent.metadata,
        "parent_checkpoint_sha256": source_checkpoint_sha,
        "stage_count": idx + 2,
        "history": [*parent.metadata["history"], stage_history],
    }
    return replace(parent, corrections=[*parent.corrections, correction], metadata=info, sha256=None)


def write_next(cfg, parent, new_correction, stage_history, source_checkpoint_sha, path):
    return _save(path, _append(cfg, parent, new_correction, stage_history, source_checkpoint_sha))


@lru_cache(maxsize=32)
def _spatial_kernel(geometry, descriptors, rings):
    specs = [dict(items) for items in descriptors]

    @jax.jit
    def evaluate(arrays, x, t, p):
        stages = [
            {**spec, "theta": theta, "eps": 1.0, "W": w}
            for spec, (theta, w) in zip(specs, arrays, strict=True)
        ]
        if rings:
            return model._multistage_meridian({"stages": stages}, x, t, p, geometry, xp=jnp)
        raw = sum(
            model.eval_stage_contracted(x, t, p, s["W"], s["theta"], s, geometry, xp=jnp) for s in stages
        )
        return raw / jnp.hypot(1.0, coordinates.spherical_radius_from_xx(x, t, geometry, xp=jnp))

    return evaluate


@dataclass(frozen=True)
class Prepared:
    isolated: object
    geometry: object
    row: np.ndarray
    cores: tuple
    fourier: list

    def focus(self):
        return (
            self.isolated.focus()
            + sum(c.focus() for c in self.cores)
            + pn_fit._focus_values(self.fourier, self.row[1] / 2)
        )

    def masses(self):
        return pn_model.bare_masses(pn_model.target_masses(self.row[0]), self.focus(), self.row[1])

    def _evaluate(self, x, t, p, rings):
        x, t, p = [jnp.asarray(a, dtype=jnp.float64) for a in (x, t, p)]
        if x.ndim != 1 or t.shape != x.shape or p.ndim != 1 or not rings and p.shape != x.shape:
            raise ValueError("incompatible spin-orbit spatial coordinates")
        descriptors = tuple(
            tuple(sorted((k, v) for k, v in s.items() if k not in ("theta", "W", "eps")))
            for s in self.fourier
        )
        arrays = [(s["theta"], s["eps"] * s["W"]) for s in self.fourier]
        field = _spatial_kernel(self.geometry, descriptors, rings)(arrays, x, t, p)
        for c in self.cores:
            field = field + pn_core.field(
                c.spec, c.weights, c.q, c.separation, c.geometry, x, t, p, rings=rings
            )
        return field + (self.isolated.rings(x, t, p) if rings else self.isolated.point(x, t, p))

    def point(self, x, t, p):
        return self._evaluate(x, t, p, False)

    def rings(self, x, t, p):
        return self._evaluate(x, t, p, True)

    def predict(self, points):
        points = jnp.asarray(points, dtype=jnp.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("expected native points of shape (N,3)")
        return pn_model.Prediction(self.point(*points.T), self.masses())

    def grid_state(self, grid):
        if "xx0_1d" in grid:
            state = multistage._base_state_for_grid(self.fourier, grid)
            fourier = tuple(state[k] for k in ("u_base", "lin_base", "bc_base"))
        else:
            fourier = global_jax_fit._base_state(self.fourier, grid)
        components = [fourier, self.isolated.grid_state(grid), *(c.grid_state(grid) for c in self.cores)]
        return tuple(sum(values) for values in zip(*components, strict=True))


def prepare(cfg, parent, row, *, correction_count=None):
    from . import pn_isolated_spin

    row = pn_model.validate_query(cfg, row)
    count = len(parent.corrections) if correction_count is None else correction_count
    if type(count) is not int or not 0 <= count <= len(parent.corrections):
        raise ValueError("invalid spin-orbit correction prefix length")
    orbital_row = np.copy(row)
    orbital_row[2:] = 0.0
    orbital, _ = pn_sensor_branch.prepare(
        parent.orbital_config, parent.orbital_branch, [parent.orbital_stage], orbital_row
    )
    geometry = pn_model.geometry_for_input(cfg, row)
    oc = orbital[0]
    cores = [pn_core.Prefix(parent.orbital_config.core, oc["eps"] * oc["head"][0], row[0], row[1], geometry)]
    stages = pn_model._effective(parent.orbital_config.run.architecture.stages[:1], orbital[1:], jnp.ones(1))
    if count:
        cores.append(pn_model.effective_core(cfg, parent.corrections[0], row))
        stages.extend(
            pn_model._effective(
                cfg.run.architecture.stages[: count - 1],
                parent.corrections[1:count],
                pn_model.branch_values(cfg, row),
            )
        )
    return Prepared(pn_isolated_spin.prepare(cfg, parent.isolated, row), geometry, row, tuple(cores), stages)


def _score_record(state):
    pin = state.metadata["identity"]
    info = dict(
        source_provenance={"pn_table_sha256": pin["pn_table"]},
        config_sha256=pin["cfg"],
        base_config_sha256=pin["base"],
        science_config_sha256=pin["science"],
        patch_config_sha256=pin["patch"],
        core_config_sha256=pin["core"],
    )
    return [state, *state.corrections], info, state.sha256


def load_for_scoring(cfg, path):
    return _score_record(read(cfg, path))


def score_functions(cfg, prefix, row):
    field = prepare(cfg, prefix[0], row, correction_count=len(prefix) - 1)
    return field.predict, field.rings


def _audit_case(cfg, prefix, case, axes, prepare_field):
    from . import pn_residual_audit

    prior = prepare_field(cfg, prefix[0], case.inputs, correction_count=0)
    state = (
        prepare_field(cfg, prefix[0], case.inputs, correction_count=len(prefix) - 1)
        if len(prefix) > 1
        else prior
    )
    # The prior contributes one prefix regardless of its internal component count.
    cores = state.cores[1:]
    return pn_residual_audit._measure_effective(
        cfg,
        state.fourier[1:],
        case,
        axes,
        state.predict(np.asarray(pn_model.FOCI)),
        core=prior,
        extra_cores=cores,
    )


def audit_case(cfg, prefix, case, axes):
    return _audit_case(cfg, prefix, case, axes, prepare)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Package an isolated-spin and nonspinning orbital prior.")
    for name in ("config", "orbital-config", "orbital-checkpoint", "isolated-checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    digest = bootstrap(
        pn_model.load_config(args.config),
        pn_model.load_config(args.orbital_config),
        args.orbital_checkpoint,
        args.isolated_checkpoint,
        args.output,
    )
    print(f"Packaged {args.output} ({digest})", flush=True)


if __name__ == "__main__":
    main()
