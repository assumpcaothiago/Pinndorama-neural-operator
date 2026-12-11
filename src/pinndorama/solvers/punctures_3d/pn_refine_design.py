"""Reuse independent cold core fits when appending binaries to a training design."""
import argparse
from pathlib import Path

from . import checkpoint, pn_core_train, pn_model, pn_wide_fit


def import_core_prefix(source, destination, proposals, output):
    if source.core is None or destination.core is None:
        raise ValueError("both configurations must use an independent cold spatial core")
    if Path(output).resolve() == Path(proposals).resolve():
        raise ValueError("the extended partial needs its own output path")
    old_cases, old_provenance = pn_model.load_training_table(source)
    new_cases, new_provenance = pn_model.load_training_table(destination)
    if (old_provenance != new_provenance or source.nrpypn_revision != destination.nrpypn_revision
            or old_provenance["nrpypn_revision"] != source.nrpypn_revision):
        raise ValueError("source and extended design must use the same pinned physics")
    if len(old_cases) >= len(new_cases) or tuple(new_cases[:len(old_cases)]) != tuple(old_cases):
        raise ValueError("the old binary parameters and momenta must form an exact prefix")
    old = pn_wide_fit.identity(source, checkpoint.sha256(source.table_path))
    new = pn_wide_fit.identity(destination, checkpoint.sha256(destination.table_path))
    for key in ("base", "science", "patch", "core"):
        if old[key] != new[key]:
            raise ValueError(f"cannot reuse cold physics fits after changing the {key} configuration")
    data = pn_core_train.read_partial(source, proposals, old)
    if data is None or len(data[0]) != len(old_cases):
        raise ValueError("requires completed cold core proposals for the entire source design")
    weights, nodes, elapsed = data
    lineage = dict(proposal_sha256=checkpoint.sha256(proposals), table_sha256=old["pn_table"],
                   source_config_sha256=old["cfg"])
    nodes = [{**node, "inherited_cold_fit": lineage} for node in nodes]
    return pn_core_train._save(output, weights, nodes, new, elapsed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-config", "config", "core-proposals", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args(argv)
    sha = import_core_prefix(pn_model.load_config(args.source_config), pn_model.load_config(args.config),
                             args.core_proposals, args.output)
    print(f"extended_core_partial_sha256={sha}")


if __name__ == "__main__":
    main()
