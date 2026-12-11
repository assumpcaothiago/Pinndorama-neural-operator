"""Compress equation-derived field modes into a shared three-patch JAX DeepONet trunk."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tomllib

import jax.numpy as jnp
import numpy as np

from . import checkpoint, pn_learned_branch as learned, pn_model, pn_native_map, pn_newton_student as student
from . import pn_patch_student as patch, pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_wide


FORMAT = "pinndorama_signed_pod_deeponet_v1"


def collect(cfg, parent, archive, manifest_path, cases):
    with np.load(archive, allow_pickle=False) as f:
        info = json.loads(bytes(f["metadata_json"]))
        rank = info["rank"]
        if (info["config_sha256"] != checkpoint.sha256(cfg.path) or info["parent_sha256"] != parent.sha256
                or info["manifest_sha256"] != checkpoint.sha256(manifest_path)
                or info["table_sha256"] != checkpoint.sha256(cfg.table_path) or rank != branch.RANK
                or not np.array_equal(f["rows"], np.arange(len(cases)))):
            raise ValueError("spatial compression requires the authenticated full-design POD")
        mix = pn_model._float_array(f["mix"], (len(cases), rank), "mode mixtures")
        heads = {key: f[key] for arm in branch.ARMS for key in (arm+"_head", arm+"_hidden")}
    manifest = json.loads(manifest_path.read_text())
    records = manifest["cases"]
    if len(records) != len(cases):
        raise ValueError("incomplete POD training manifest")
    # Only one input snapshot is resident during accumulation. Inference uses the neural weights.
    shape = tuple(manifest.get("grid_shape", (96, 96, 32)))
    if shape not in ((96, 96, 32), (160, 160, 40)):
        raise ValueError("unregistered snapshot grid")
    modes = np.zeros((rank, 21, shape[0]+1, shape[1]), dtype=np.float64)
    sampling = branch.sampling_settings(manifest)
    if sampling is not None:
        common = pn_native_map.axes(branch.corner(cases, 10.), sampling)
        info["common_coordinate_map"] = pn_native_map.map_record(common)
    for i, (case, row) in enumerate(zip(cases, records, strict=True)):
        path = manifest_path.parent/f"node_{i:04d}.npz"
        if row["index"] != i or not np.array_equal(row["inputs"], case.inputs) or row["sha256"] != checkpoint.sha256(path):
            raise ValueError("snapshot source changed before spatial compression")
        with np.load(path, allow_pickle=False) as f:
            x, t = f["xx0"], f["xx1"]
            raw = pn_model._float_array(f["raw_modes"], modes.shape[1:], "raw_modes")
            if sampling is not None:
                source = json.loads(bytes(f["metadata_json"]))
                case_map = pn_native_map.axes(case, sampling)
                if (source.get("format") != pn_native_map.TARGET_FORMAT
                        or source.get("coordinate_map") != pn_native_map.map_record(case_map)
                        or source.get("settings_sha256") != manifest["settings_sha256"]):
                    raise ValueError("unexpected spatial map in full-design target")
                if case_map != common:
                    raw = pn_native_map.MappedPilot(f, case_map).common_grid(x, t, common)
            for j, coefficient in enumerate(mix[i]):
                modes[j] += coefficient*raw
    return modes, x, t, heads, info


def _spatial_targets(sample, splines):
    env = np.hypot(1., sample["radius"])[:, None]
    return np.stack([pilot.modes(sample["x"], sample["t"])/env for pilot in splines], axis=-1)


def compress(cfg, cases, spec, modes, x, t, coordinate_map=None):
    corners = [branch.corner(cases, q) for q in (1., 10.)]
    samples = [student._samples(cfg, c, branch.UnitRawField(), False, cfg.core.grid_stage-1) for c in corners]
    scales = patch.chart_scales(cfg, corners[0], "stock")
    other = patch.chart_scales(cfg, corners[1], "stock")
    if not all(np.array_equal(l, r) for l, r in zip(scales, other, strict=True)):
        raise ValueError("fixed-separation spatial decoder must share a physical coordinate map")
    pilots = pn_native_map.spatial_pilots(modes, x, t, coordinate_map)
    targets = [_spatial_targets(s, pilots) for s in samples]
    xyz = [patch._xyz(s["x"], s["t"], s["geometry"]) for s in samples]
    params = patch._template(spec)
    weights = {}
    for m in range(spec.m_max+1):
        cols, rhs = [], []
        kernel = patch._column_kernel(spec, m)
        channels = slice(0, 1) if m == 0 else slice(2*m-1, 2*m+1)
        for i, s in enumerate(samples):
            design = patch._batched_columns(kernel, params, scales, xyz[i])
            target = targets[i][:, channels].reshape(len(design), -1)
            if i == 0 and m == 0:
                constraints = (student._constraints(s, design), student._constraints(s, target))
            n = s["n"]
            cols.append(s["weight"][:, None]*design[:n])
            rhs.append(s["weight"][:, None]*target[:n])
            del design
        answer = student._fit(np.concatenate(cols), np.concatenate(rhs), *(constraints if m == 0 else ()))
        weights[f"m{m}"] = answer.reshape(len(answer), 1 if m == 0 else 2, len(modes))
        print(f"Distilled shared azimuthal mode {m}", flush=True)
    return weights


@dataclass(frozen=True)
class Net:
    spec: patch.Trunk
    base_degree: int
    heads: dict
    modes: tuple
    slopes: object
    offsets: object
    mode_offset: int = 0


def load(cfg, parent, path):
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(bytes(f["metadata_json"]))
        if (info.get("format") != FORMAT or info["parent_sha256"] != parent.sha256
                or info["config_sha256"] != checkpoint.sha256(cfg.path) or info["rank"] != branch.RANK
                or info["table_sha256"] != checkpoint.sha256(cfg.table_path) or f["metadata_json"].dtype != np.uint8):
            raise ValueError("incompatible snapshot-operator checkpoint")
        spec = patch.Trunk(**info["trunk"])
        params = patch._template(spec)
        keys = {"metadata_json", "c06_w", "c06_b"}
        heads, modes = {}, []
        hidden_shape = (info["hidden_width"], 4)
        fixed_count = len(pn_wide.powers(info["base_degree"]))
        for arm in branch.ARMS:
            heads[arm] = tuple(pn_model._float_array(f[arm+"_"+key], shape, key) for key, shape in
                               (("hidden", hidden_shape), ("head", (fixed_count+hidden_shape[0], branch.RANK))))
            keys.update((arm+"_hidden", arm+"_head"))
        for m in range(spec.m_max+1):
            size = sum(np.prod(params[k].shape[:3]) for k in patch.basis._parts(params, m, "cos"))
            modes.append(pn_model._float_array(f[f"m{m}"], (size, 1 if m == 0 else 2, branch.RANK), f"m{m}"))
            keys.add(f"m{m}")
        if set(f.files) != keys:
            raise ValueError("unexpected snapshot operator arrays")
        wb = [pn_model._float_array(f[key], params[key].shape, key) for key in ("c06_w", "c06_b")]
    offset = info.get("mode_offset", 0)
    if offset not in (0, branch.RANK) or (offset and not info.get("prior_branch_sha256")):
        raise ValueError("invalid initial mode for snapshot decoder")
    return Net(spec, info["base_degree"], heads, tuple(modes), *wb, offset), info


@dataclass
class Prepared:
    frozen: object
    patch: patch.Readout
    targets: object
    separation: float

    def rings(self, x, t, phi):
        return self.frozen.rings(x, t, phi) + self.patch.rings(x, t, phi)

    def focus(self):
        poles = np.asarray(pn_model.FOCI)
        return self.frozen.focus() + self.patch.rings(poles[:, 0], poles[:, 1], jnp.zeros(1))[:, 0]

    def masses(self):
        return pn_model.bare_masses(self.targets, self.focus(), self.separation)

    def predict(self, points):
        x, t, phi = jnp.asarray(points, dtype=jnp.float64).T
        modes = self.patch.modes(x, t)
        phase = phi[:, None]*jnp.arange(1, self.patch.spec.m_max+1)
        delta = modes[:, 0] + jnp.sum(modes[:, 1::2]*jnp.cos(phase)+modes[:, 2::2]*jnp.sin(phase), axis=1)
        return pn_model.Prediction(self.frozen.point(x, t, phi) + delta, self.masses())


def prepare(cfg, parent, net, inputs, arm):
    row = pn_model.validate_query(cfg, inputs)
    hidden, head = net.heads[arm]
    case = pn_signed_spin_orbit.momentum_case(parent, row)
    amp = learned.branch_values(cfg, dict(hidden=hidden, base_degree=net.base_degree), row) @ head
    return prepare_amplitudes(cfg, parent, net, row, amp, case)


def prepare_amplitudes(cfg, parent, net, row, amp, case, frozen=None):
    """Contract one shared set of physical POD amplitudes before evaluating any spatial points."""
    if net.mode_offset:
        raise ValueError("an additional POD band requires its frozen first-band decoder")
    weights = tuple(jnp.tensordot(w, amp, axes=1) for w in net.modes)
    if frozen is None:
        frozen = pn_signed_spin_orbit.prepare(cfg, parent, row)
    readout = patch.Readout(net.spec, frozen.geometry, patch.chart_scales(cfg, case, "stock"),
                            net.slopes, net.offsets, weights)
    return Prepared(frozen, readout, case.targets, row[1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "branch", "manifest", "trunk-settings", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    cases, _ = pn_model.load_training_table(cfg)
    modes, x, t, heads, info = collect(cfg, parent, args.branch, args.manifest, cases)
    with args.trunk_settings.open("rb") as f:
        spec = patch.Trunk(**tomllib.load(f))
    if spec.m_max != (modes.shape[1]-1)//2:
        raise ValueError("the shared patch trunk must retain the full teacher azimuthal bandwidth")
    weights = compress(cfg, cases, spec, modes, x, t, info.get("common_coordinate_map"))
    params = patch._template(spec)
    info = dict(info, format=FORMAT, trunk=asdict(spec), branch_sha256=checkpoint.sha256(args.branch),
                hidden_width=heads["learned_hidden"].shape[0])
    weights.update({k: np.asarray(params[k]) for k in ("c06_w", "c06_b")})
    digest = checkpoint._atomic_write_npz(args.output, dict(**heads, **weights,
                                          metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
    load(cfg, parent, args.output)
    print(f"Verified forward weights {digest}", flush=True)


if __name__ == "__main__":
    main()
