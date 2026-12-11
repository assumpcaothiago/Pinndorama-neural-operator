"""Convert NRPyPN orbital inputs to z-axis puncture data in total target mass units."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from ..._paths import NRPY_ROOT
from ...reproducibility.compare import atomic_json
from ...reproducibility.reference import sha256_file


INPUT_ORDER = ("q", "D_over_M", "chi1x", "chi1y", "chi1z", "chi2x", "chi2y", "chi2z")
FORMAT = "pinndorama-nrpypn-orbits-v1"


def validate_inputs(values):
    """Validate physical NRPyPN inputs independently of any fitted model's domain."""
    vector = np.asarray(values)
    if vector.shape != (8,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all():
        raise ValueError(f"expected eight finite real inputs in order {INPUT_ORDER}")
    row = tuple(float(x) for x in vector)
    if row[0] < 1 or row[1] <= 0:
        raise ValueError("require target mass ratio q >= 1 and positive full separation D/M")
    if math.hypot(*row[2:5]) > 1 or math.hypot(*row[5:]) > 1:
        raise ValueError("each dimensionless spin vector must have norm at most one")
    return row


def _rotate(vector):
    """Right-handed PN-to-solver rotation, expressed in solver components."""
    x, y, z = vector
    return np.array((-y, z, -x))


@dataclass(frozen=True)
class PNCase:
    """One physical input and the two signed momenta evaluated by NRPyPN."""

    inputs: tuple[float, ...]
    p_t: float
    p_r: float

    def __post_init__(self):
        object.__setattr__(self, "inputs", validate_inputs(self.inputs))
        if not math.isfinite(self.p_t) or not math.isfinite(self.p_r) or self.p_t <= 0:
            raise ValueError("require finite orbital momenta with positive tangential component")

    @property
    def targets(self):
        """Puncture-end target ADM masses, ordered as heavy +z then light −z."""
        q = self.inputs[0]
        return q / (1 + q), 1 / (1 + q)

    def source_parameters(self, bare_masses=None):
        """Bowen–York data. Default masses are grid placeholders, not fitted bare masses."""
        m0, m1 = self.targets
        masses = np.asarray(self.targets if bare_masses is None else bare_masses, dtype=float)
        if masses.shape != (2,) or not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("expected two positive bare masses in heavy, light order")
        # In the PN frame the lighter object is on +x and its tangential momentum is +y.
        p1 = _rotate((-self.p_r, self.p_t, 0.0))
        s1 = m1**2 * _rotate(self.inputs[2:5])
        s0 = m0**2 * _rotate(self.inputs[5:8])
        result = dict(bare_mass_0=float(masses[0]), bare_mass_1=float(masses[1]), zPunc=self.inputs[1] / 2)
        for name, vector in (("P0", -p1), ("P1", p1), ("S0", s0), ("S1", s1)):
            result.update({f"{name}_{axis}": float(value) for axis, value in zip("xyz", vector, strict=True)})
        return result


def case_configs(base_run, base_patch, case, bare_masses=None):
    """Keep the outer radius fixed while scaling focal positions and chart radii with D."""
    if base_patch.physics.zPunc != base_run.physics.zPunc or base_patch.geometry.AMAX != base_run.geometry.AMAX:
        raise ValueError("native and three-patch base geometries must describe the same binary")
    params = case.source_parameters(bare_masses)
    half_d = params["zPunc"]
    scale = half_d / base_patch.physics.zPunc
    keys = ("R0_ext", "r_in_0", "R0_0", "R1_0", "R2_0", "r_in_1", "R0_1", "R1_1", "R2_1")
    patch_geometry = replace(base_patch.geometry, **{k: getattr(base_patch.geometry, k) * scale for k in keys})
    patch_loss = replace(base_patch.loss, q_transition_r_start=base_patch.loss.q_transition_r_start * scale,
                         q_transition_r_end=base_patch.loss.q_transition_r_end * scale)
    if patch_loss.q_transition_r_end >= patch_geometry.AMAX:
        raise ValueError("rescaled patch transition extends beyond the outer radius")
    run = replace(base_run, geometry=replace(base_run.geometry, bScale=half_d),
                  physics=replace(base_run.physics, **params))
    patch = replace(base_patch, geometry=patch_geometry, loss=patch_loss, physics=replace(base_patch.physics, **params))
    return run, patch


def _digest(document):
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _compiled_momenta(pn, pt, pr, sympy):
    # Keep upstream's mass order, spin scaling, constants and both meanings of
    # separation by applying its actual substitution routine to symbolic inputs.
    variables = sympy.symbols("mass_ratio separation s1x s1y s1z s2x s2y s2z", real=True)
    tangent = sympy.Symbol("input_tangential_momentum", real=True)
    pt_expr = pn.num_eval(pt, *variables)
    pr_expr = pn.num_eval(pr, *variables, nPt=tangent)
    if pt_expr.free_symbols - set(variables) or pr_expr.free_symbols - {*variables, tangent}:
        raise ValueError("NRPyPN substitution left unexpected free symbols")
    pt_fn = sympy.lambdify(variables, pt_expr, modules="math", cse=True, docstring_limit=0)
    pr_fn = sympy.lambdify((*variables, tangent), pr_expr, modules="math", cse=True, docstring_limit=0)

    def evaluate(values):
        values = validate_inputs(values)
        tangential = pt_fn(*values)
        return PNCase(values, float(tangential), float(pr_fn(*values, tangential)))

    return evaluate


def _evaluator(checkout, expected_revision, method="upstream"):
    """Build the pinned equations and the selected numerical evaluation method."""
    if method not in ("upstream", "compiled"):
        raise ValueError("unknown NRPyPN evaluation method")
    checkout = Path(checkout).expanduser().resolve()
    package = checkout / "nrpypn"
    if not (package / "eval_p_t_and_p_r.py").is_file():
        raise ValueError("expected an explicit NRPyPN repository checkout")
    rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if expected_revision is not None and rev != expected_revision:
        raise ValueError(f"NRPyPN revision {rev} differs from requested {expected_revision}")
    if subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--", "nrpypn"], text=True).strip():
        raise ValueError("the NRPyPN package differs from the recorded Git checkout")
    sys.path[:0] = [str(checkout), str(NRPY_ROOT)]
    try:
        pn = importlib.import_module("nrpypn.eval_p_t_and_p_r")
        indexed = importlib.import_module("nrpy.indexedexp")
        sympy = importlib.import_module("sympy")
        for name, module in tuple(sys.modules.items()):
            if name == "nrpypn" or name.startswith("nrpypn."):
                if not Path(module.__file__).resolve().is_relative_to(package):
                    raise ValueError(f"loaded {name} outside selected NRPyPN checkout")
        if not Path(indexed.__file__).resolve().is_relative_to(NRPY_ROOT):
            raise ValueError("NRPyPN must use the project's pinned NRPy dependency")
        pt = pn.PN_p_t(pn.m1, pn.m2, pn.chi1U, pn.chi2U, pn.r).p_t
        pr = pn.PN_p_r(pn.m1, pn.m2, pn.n12U, pn.n21U, pn.chi1U, pn.chi2U, pn.S1U, pn.S2U,
                       pn.p1U, pn.p2U, pn.r).p_r
    finally:
        sys.path.remove(str(checkout))
        sys.path.remove(str(NRPY_ROOT))

    def evaluate(values):
        tangential = pn.num_eval(pt, *values)
        radial = pn.num_eval(pr, *values, nPt=tangential)
        return PNCase(values, float(tangential), float(radial))

    hashes = {p.name: sha256_file(p) for p in sorted(package.glob("*.py"))}
    meta = dict(nrpypn_revision=rev, nrpypn_sources=hashes, nrpypn_source_sha256=_digest(hashes),
                sympy_version=sympy.__version__, nrpy_indexedexp_sha256=sha256_file(Path(indexed.__file__)))
    if method == "compiled":
        evaluate = _compiled_momenta(pn, pt, pr, sympy)
    return evaluate, meta


def momentum_evaluator(checkout, *, expected_revision, method="compiled"):
    """Build a reusable single-binary evaluator and return the upstream source provenance."""
    return _evaluator(checkout, expected_revision, method)


def prepare_table(inputs, checkout, output, *, expected_revision=None, method="upstream", reuse_table=None):
    """Prepare PN momenta independently of training and atomically save their exact provenance."""
    rows = [validate_inputs(row) for row in inputs]
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("case inputs must be nonempty and unique")
    evaluate, meta = _evaluator(checkout, expected_revision, method)
    reused = {}
    recipe = {"method": method}
    if reuse_table is not None:
        prior = Path(reuse_table)
        if prior.resolve() == Path(output).resolve():
            raise ValueError("write an extended table to a different path from its source")
        previous_hash = sha256_file(prior)
        previous, source = load_table(prior)
        if source != meta or sha256_file(prior) != previous_hash:
            raise ValueError("reused momenta must match the authenticated NRPyPN source")
        reused = {case.inputs: case for case in previous}
        recipe.update(reused_table_sha256=previous_hash, reused_rows=sum(row in reused for row in rows))
    cases = [reused[values] if values in reused else evaluate(values) for values in rows]
    content = dict(format=FORMAT, input_order=list(INPUT_ORDER), provenance=meta,
                   cases=[dict(inputs=c.inputs, p_t=c.p_t, p_r=c.p_r) for c in cases])
    # Old tables and tools use provenance equality for the *orbital source*.
    # Record the numerical method separately, under the same content digest.
    if method != "upstream" or reuse_table is not None:
        content["evaluation"] = recipe
    atomic_json(Path(output), {**content, "content_sha256": _digest(content)})
    return cases, meta


def load_table(path, expected_inputs=None):
    """Read a portable table; training can verify row order against its cardinal nodes."""
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if content.pop("content_sha256", None) != _digest(content):
        raise ValueError("NRPyPN case table digest mismatch")
    if content.get("format") != FORMAT or content.get("input_order") != list(INPUT_ORDER):
        raise ValueError("incompatible PN case table format or parameter order")
    meta = content["provenance"]
    if not re.fullmatch(r"[a-f0-9]{40}", meta["nrpypn_revision"]) or _digest(meta["nrpypn_sources"]) != meta["nrpypn_source_sha256"]:
        raise ValueError("invalid NRPyPN case table provenance")
    cases = tuple(PNCase(**row) for row in content["cases"])
    rows = tuple(c.inputs for c in cases)
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("case inputs must be nonempty and unique")
    if expected_inputs is not None and rows != tuple(validate_inputs(v) for v in expected_inputs):
        raise ValueError("case table parameters or ordering differ from the training design")
    return cases, meta


def main(argv=None):
    from . import pn_model

    parser = argparse.ArgumentParser(description="Prepare signed NRPyPN momenta for a target-mass operator.")
    parser.add_argument("--nrpypn-checkout", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", choices=("upstream", "compiled"), default="upstream",
                        help="Evaluate the pinned expressions by upstream substitution or a compiled scalar kernel")
    parser.add_argument("--reuse-table", type=Path,
                        help="Use exact matching rows from this authenticated same-source table")
    design = parser.add_mutually_exclusive_group()
    design.add_argument("--inputs", type=Path, help="Optional JSON array of eight-component evaluation cases")
    design.add_argument("--aligned-split", choices=("training", "validation"),
                        help="Prepare the four-parameter aligned amplitude experiment's joint design")
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    if args.aligned_split:
        from . import pn_aligned_head
        rows = (pn_aligned_head.stratified_rows(cfg) if args.aligned_split == "training"
                else pn_aligned_head.independent_validation_rows(cfg))
        inputs = pn_aligned_head.expand_inputs(rows)
    else:
        inputs = (json.loads(args.inputs.read_text(encoding="utf-8"))
                  if args.inputs else pn_model.training_inputs(cfg))
    cases, meta = prepare_table(inputs, args.nrpypn_checkout, args.output, expected_revision=cfg.nrpypn_revision,
                                method=args.method, reuse_table=args.reuse_table)
    print(f"Prepared {len(cases)} cases from NRPyPN {meta['nrpypn_revision']} in {args.output}", flush=True)


if __name__ == "__main__":
    main()
