"""Run or authenticate an independent TwoPunctures target-ADM solve for one NRPyPN input."""

import argparse
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

from ..solvers.punctures_3d import pn_inputs, pn_model
from .compare import atomic_json
from .reference import sha256_file
from .twopunctures import assert_same_tp_physics, load_tp_reference_metadata, write_tp_reference_metadata


def _case_physics(tp, case, adm_tol):
    bare = [tp.physics["bare_mass_0"], tp.physics["bare_mass_1"]]
    achieved = [tp.spectral["mp_adm"], tp.spectral["mm_adm"]]
    if not math.isfinite(adm_tol) or adm_tol <= 0 or any(not math.isfinite(x) or x <= 0 for x in bare + achieved):
        raise ValueError("invalid TP target tolerance, bare masses or measured ADM masses")
    if any(abs(got - target) > adm_tol for got, target in zip(achieved, case.targets, strict=True)):
        raise ValueError("TwoPunctures did not recover this case's two target ADM masses within tolerance")
    assert_same_tp_physics(tp, case.source_parameters(bare))
    return bare, achieved


def authenticate_target(tp, case, *, pn_table, report, expected_revision):
    """Check the independent solve's physics, target masses, orbit table and reference digest."""
    rows, meta = pn_inputs.load_table(pn_table)
    item = json.loads(Path(report).read_text(encoding="utf-8"))
    index = item["case_index"]
    if (item.get("format") != "twopunctures_target_adm_v1" or type(index) is not int
            or not 0 <= index < len(rows) or rows[index] != case):
        raise ValueError("wrong PN case or target reference report")
    if (item["nrpypn_revision"] != expected_revision or meta["nrpypn_revision"] != expected_revision
            or item["pn_table_sha256"] != sha256_file(Path(pn_table))
            or item["tp_binary_sha256"] != tp.binary_sha256 or item["tp_sidecar_sha256"] != sha256_file(tp.path)):
        raise ValueError("target reference does not match the requested orbit source or authenticated TP field")
    bare, achieved = _case_physics(tp, case, item["adm_tol"])
    values = dict(pn_inputs=list(case.inputs), p_t=case.p_t, p_r=case.p_r, bare_masses=bare,
                  achieved_adm_masses=achieved, target_adm_masses=list(case.targets))
    if any(item[key] != expected for key, expected in values.items()):
        raise ValueError("inconsistent target reference physics or measured masses")
    return item


def generate(cfg, *, pn_table, case_index, tp_solver, output, reference_output, npoints,
             newton_tol, adm_tol, newton_maxit=25, adm_maxit=40, quiet=False, adm_anderson=False, adm_secant=False,
             initial_tp_binary=None, initial_tp_reference=None):
    """Run an independent TP solve from zero or a matching authenticated TP spectrum."""
    rows, provenance = pn_inputs.load_table(pn_table)
    if provenance["nrpypn_revision"] != cfg.nrpypn_revision:
        raise ValueError("PN momenta came from a different NRPyPN revision")
    if not 0 <= case_index < len(rows):
        raise ValueError("case index out of range")
    case = rows[case_index]
    pn_model.validate_query(cfg, case.inputs)
    binary, sidecar = (Path(name).expanduser().resolve() for name in (output, reference_output))
    report = binary.with_suffix(".pn_target.json")
    if binary.parent != sidecar.parent or len({binary, sidecar, report}) != 3:
        raise ValueError("supply distinct binary and TP metadata files in the same directory")
    binary.parent.mkdir(parents=True, exist_ok=True)
    exe = Path(tp_solver).expanduser().resolve()
    m0, m1 = case.targets
    params = case.source_parameters()
    cmd = [str(exe), "--output", str(binary), "--zPunc", repr(params["zPunc"]),
           "--target-adm-0", repr(m0), "--target-adm-1", repr(m1),
           "--adm-tol", repr(adm_tol), "--adm-maxit", str(adm_maxit),
           "--newton-tol", repr(newton_tol), "--newton-maxit", str(newton_maxit)]
    for name, n in zip(("A", "B", "phi"), npoints, strict=True):
        cmd += [f"--npoints-{name}", str(n)]
    for vec in ("P0", "P1", "S0", "S1"):
        for axis in "xyz":
            cmd += [f"--{vec}-{axis}", repr(params[f"{vec}_{axis}"])]
    if quiet:
        cmd.append("--quiet")
    if adm_anderson:
        cmd.append("--adm-anderson")
    if adm_secant:
        cmd.append("--adm-secant")
    continuation = None
    if initial_tp_binary is not None or initial_tp_reference is not None:
        if initial_tp_binary is None or initial_tp_reference is None:
            raise ValueError("supply both initial TP binary and initial TP reference for continuation")
        initial = Path(initial_tp_binary).expanduser().resolve()
        initial_sidecar = Path(initial_tp_reference).expanduser().resolve()
        initial_report = initial.with_suffix(".pn_target.json")
        if {initial, initial_sidecar, initial_report} & {binary, sidecar, report}:
            raise ValueError("continuation outputs must be distinct from their source")
        parent = load_tp_reference_metadata(initial_sidecar, initial)
        parent_record = authenticate_target(parent, case, pn_table=pn_table, report=initial_report,
                                            expected_revision=cfg.nrpypn_revision)
        continuation = dict(tp_binary_sha256=parent.binary_sha256, tp_sidecar_sha256=sha256_file(initial_sidecar),
                            tp_target_report_sha256=sha256_file(initial_report), bare_masses=parent_record["bare_masses"])
        cmd.extend(["--initial-tp-binary", str(initial)])
    start = perf_counter()
    subprocess.run(cmd, check=True)
    seconds = perf_counter() - start
    tp = write_tp_reference_metadata(binary, sidecar)
    bare, achieved = _case_physics(tp, case, adm_tol)
    item = dict(format="twopunctures_target_adm_v1", nrpypn_revision=cfg.nrpypn_revision,
                pn_table_sha256=sha256_file(Path(pn_table)), case_index=case_index, pn_inputs=list(case.inputs),
                target_adm_masses=list(case.targets), bare_masses=bare, achieved_adm_masses=achieved,
                adm_tol=adm_tol, p_t=case.p_t, p_r=case.p_r, tp_binary_sha256=tp.binary_sha256,
                tp_sidecar_sha256=sha256_file(sidecar), tp_solver_sha256=sha256_file(exe),
                tp_solve_seconds=seconds, command=cmd)
    if continuation is not None:
        item["tp_continuation"] = continuation
    atomic_json(report, item)
    return tp, item


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "pn-table", "tp-solver", "output", "reference-output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case-index", type=int, required=True)
    for k, n in (("A", 48), ("B", 48), ("phi", 24)):
        parser.add_argument(f"--npoints-{k}", type=int, default=n)
    parser.add_argument("--newton-tol", type=float, default=2.e-11)
    parser.add_argument("--adm-tol", type=float, default=2.e-11)
    parser.add_argument("--newton-maxit", type=int, default=25)
    parser.add_argument("--adm-maxit", type=int, default=40)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--initial-tp-binary", type=Path, help="Independent TP spectrum used for grid refinement")
    parser.add_argument("--initial-tp-reference", type=Path, help="Authenticated metadata for the initial TP spectrum")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--adm-anderson", action="store_true", help="Use safeguarded Anderson target-mass acceleration")
    method.add_argument("--adm-secant", action="store_true", help="Fit both bare masses with an outer secant on converged fields")
    args = parser.parse_args(argv)
    generate(pn_model.load_config(args.config), pn_table=args.pn_table, case_index=args.case_index,
             tp_solver=args.tp_solver, output=args.output, reference_output=args.reference_output,
             npoints=(args.npoints_A, args.npoints_B, args.npoints_phi), newton_tol=args.newton_tol,
             adm_tol=args.adm_tol, newton_maxit=args.newton_maxit, adm_maxit=args.adm_maxit,
             quiet=args.quiet, adm_anderson=args.adm_anderson, adm_secant=args.adm_secant,
             initial_tp_binary=args.initial_tp_binary, initial_tp_reference=args.initial_tp_reference)


if __name__ == "__main__":
    main()
