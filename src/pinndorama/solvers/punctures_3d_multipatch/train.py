"""CLI entry point for ``punctures_3d_multipatch`` training and blind audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import config, jax_config, multistage


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the 3-patch all-spherical 3D puncture solver."
    )
    parser.add_argument("--config", type=Path, required=True, help="Solver TOML config")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for checkpoints and audit JSON",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Optional compatible checkpoint_final.npz or stage checkpoint to resume",
    )
    parser.add_argument("--Nxx0", type=_positive_int, default=None)
    parser.add_argument("--Nxx1", type=_positive_int, default=None)
    parser.add_argument("--Nxx2", type=_positive_int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--adam-steps", type=_nonnegative_int, default=None)
    parser.add_argument("--ssbroyden-steps", type=_nonnegative_int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run = config.load_for_backend(args.config)
        if any(
            v is not None
            for v in (
                args.Nxx0,
                args.Nxx1,
                args.Nxx2,
                args.seed,
                args.adam_steps,
                args.ssbroyden_steps,
            )
        ):
            override = (
                jax_config.with_overrides
                if isinstance(run, jax_config.NeuralRun)
                else config.with_overrides
            )
            run = override(
                run,
                Nxx0=args.Nxx0,
                Nxx1=args.Nxx1,
                Nxx2=args.Nxx2,
                seed=args.seed,
                adam_steps=args.adam_steps,
                ssbroyden_steps=args.ssbroyden_steps,
            )
        if isinstance(run, jax_config.NeuralRun):
            from . import jax_train

            jax_train.train(run, args.output_dir, args.resume_checkpoint)
            return 0
        result = multistage.train_multistage(
            run,
            args.output_dir,
            resume_checkpoint=args.resume_checkpoint,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    out_dir = Path(args.output_dir).expanduser().resolve()
    audit_path = out_dir / "audit_report.json"
    audit_payload = {
        "config": str(run.source_path) if run.source_path is not None else "",
        "name": run.name,
        "outer_robin_mode": run.loss.outer_robin_mode,
        "checkpoint_path": str(result["checkpoint_path"]),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "diagnostics": result["diagnostics"],
    }
    audit_path.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    diag = result["diagnostics"]
    audit = diag["audit"]
    print(f"Saved {result['checkpoint_path']} (sha256={result['checkpoint_sha256']})")
    print(
        f"Total wall time: {diag['total_elapsed_s']:.2f} s | "
        f"Peak RSS: {diag['peak_rss_mib']:.1f} MiB | "
        f"Audit weighted L2: {audit['audit_total_weighted_l2']:.4e} | "
        f"Outer Robin L2: {audit['audit_outer_robin_weighted_l2']:.4e} | "
        f"min(psi): {audit['min_psi_audit']:.6f}"
    )
    for st in diag["stages"]:
        print(
            f"  Stage {st['stage_index'] + 1:02d}: params={st['n_params']} "
            f"train={st['train_norm_start']:.3e}->{st['train_norm_end']:.3e} "
            f"guard={st['guard_norm_start']:.3e}->{st['guard_norm_end']:.3e} "
            f"dt={st['elapsed_s']:.2f}s cum={st.get('cumulative_elapsed_s', st['elapsed_s']):.2f}s "
            f"rss={st['peak_rss_mib']:.1f}MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
