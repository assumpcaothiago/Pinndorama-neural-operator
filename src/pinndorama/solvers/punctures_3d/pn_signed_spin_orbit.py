"""Opt-in signed interaction prior on a frozen isolated-spin and orbital operator."""

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import checkpoint, config, pn_inputs, pn_isolated_boost, pn_model, pn_spin_orbit, pn_wide_fit

FORMAT = "pinndorama_signed_spin_orbit_operator_v1"
PRIOR = "isolated_spin_boost_orbit"
MOMENTA = "embedded_orbital_legendre_pt_over_eta_pr_over_eta_squared_on_signed_query"


@dataclass(frozen=True)
class Snapshot(pn_spin_orbit.Snapshot):
    boost: object


def _require_config(cfg):
    if getattr(cfg, "binary_prior", None) != PRIOR or cfg.core is None or cfg.wide is None:
        raise ValueError("signed spin-orbit checkpoints need the configured signed isolated boost prior")


def _save(path, state):
    extra = {"boost_" + k: v for k, v in pn_isolated_boost.pack(state.boost).items()}
    return pn_spin_orbit._save(path, state, extra_arrays=extra)


def bootstrap(cfg, g22_cfg, g22_checkpoint, boost_path, path):
    """Embed the actual same isolated and orbital priors and the trained signed derivative."""
    _require_config(cfg)
    prior = pn_spin_orbit.read(g22_cfg, g22_checkpoint)
    boost, info, digest = pn_isolated_boost.load(boost_path)
    if prior.corrections or info["isolated_sha256"] != prior.metadata["isolated_checkpoint_sha256"]:
        raise ValueError(
            "boost must be trained on the packaged isolated field and an uncorrected orbital prior"
        )
    if (
        cfg.run.geometry != g22_cfg.run.geometry
        or cfg.nrpypn_revision != g22_cfg.nrpypn_revision
        or cfg.wide.separation != g22_cfg.wide.separation
        or not np.array_equal(cfg.wide.bounds, g22_cfg.wide.bounds)
    ):
        raise ValueError("signed and source binary geometries or parameter domains differ")
    oc = prior.orbital_config
    metadata = {
        **prior.metadata,
        "format": FORMAT,
        "source_prior_sha256": prior.sha256,
        "source_prior_identity": prior.metadata["identity"],
        "boost_checkpoint_sha256": digest,
        "boost_isolated_sha256": info["isolated_sha256"],
        "boost_format": pn_isolated_boost.FORMAT,
        "boost_conventions": pn_isolated_boost.CONVENTIONS,
        "boost_momenta": MOMENTA,
        "orbital_core": asdict(oc.core),
        "orbital_degree": oc.wide.degree,
        "orbital_trunk": oc.run.architecture.stages[0],
        "identity": pn_wide_fit.identity(cfg, checkpoint.sha256(cfg.table_path)),
    }
    return _save(
        path,
        Snapshot(prior.isolated, oc, prior.orbital_branch, prior.orbital_stage, [], metadata, None, boost),
    )


def read(cfg, path, *, for_training=False):
    _require_config(cfg)
    config.enable_jax_x64()
    with np.load(path, allow_pickle=False) as f:
        arrays = {k.removeprefix("boost_"): f[k] for k in f.files if k.startswith("boost_")}
        value = pn_spin_orbit._read_arrays(
            cfg, f, checkpoint.sha256(path), for_training, FORMAT, ["boost_" + k for k in arrays]
        )
        info = value.metadata
        if (
            info.get("boost_format") != pn_isolated_boost.FORMAT
            or info.get("boost_conventions") != pn_isolated_boost.CONVENTIONS
            or info.get("boost_momenta") != MOMENTA
            or info.get("boost_isolated_sha256") != info["isolated_checkpoint_sha256"]
            or not all(
                pn_model._digest(info.get(k), 64) for k in ("source_prior_sha256", "boost_checkpoint_sha256")
            )
        ):
            raise ValueError("invalid signed spin-orbit closure or prior provenance")
        boost = pn_isolated_boost.unpack(arrays)
    return Snapshot(
        value.isolated,
        value.orbital_config,
        value.orbital_branch,
        value.orbital_stage,
        value.corrections,
        info,
        value.sha256,
        boost,
    )


def write_next(cfg, parent, new_correction, stage_history, source_checkpoint_sha, path):
    _require_config(cfg)
    state = pn_spin_orbit._append(cfg, parent, new_correction, stage_history, source_checkpoint_sha)
    return _save(path, state)


@dataclass(frozen=True)
class SpinAndBoost:
    spin: object
    boost: object

    def point(self, x, t, phi):
        return self.spin.point(x, t, phi) + self.boost.point(x, t, phi)

    def rings(self, x, t, phi):
        return self.spin.rings(x, t, phi) + self.boost.rings(x, t, phi)

    def focus(self):
        return self.spin.focus() + self.boost.focus()

    def grid_state(self, grid):
        return tuple(
            a + b for a, b in zip(self.spin.grid_state(grid), self.boost.grid_state(grid), strict=True)
        )


def momentum_case(parent, row):
    """Use the frozen PN map at the actual signed query. The orbit field itself uses zero spins."""
    row = pn_model.validate_query(parent.orbital_config, row)
    x = pn_model.branch_values(parent.orbital_config, row)
    eta = row[0] / (1 + row[0]) ** 2
    pt, pr = np.asarray((x @ parent.orbital_branch["momenta"]) * jnp.array([eta, eta**2]))
    return pn_inputs.PNCase(tuple(row), float(pt), float(pr))


def prepare(cfg, parent, row, *, correction_count=None):
    plain = pn_spin_orbit.prepare(cfg, parent, row, correction_count=correction_count)
    response = pn_isolated_boost.prepare(cfg, parent.boost, plain.isolated, momentum_case(parent, plain.row))
    return replace(plain, isolated=SpinAndBoost(plain.isolated, response))


def load_for_scoring(cfg, path):
    return pn_spin_orbit._score_record(read(cfg, path))


def score_functions(cfg, prefix, row):
    field = prepare(cfg, prefix[0], row, correction_count=len(prefix) - 1)
    return field.predict, field.rings


def audit_case(cfg, prefix, case, axes):
    return pn_spin_orbit._audit_case(cfg, prefix, case, axes, prepare)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Package the trained signed boost with a frozen binary prior."
    )
    for name in ("config", "source-config", "source-checkpoint", "boost-checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    sha = bootstrap(
        pn_model.load_config(args.config),
        pn_model.load_config(args.source_config),
        args.source_checkpoint,
        args.boost_checkpoint,
        args.output,
    )
    print(f"Packaged {args.output} ({sha})", flush=True)


if __name__ == "__main__":
    main()
