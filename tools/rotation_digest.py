"""Cross-machine PT parity: digest rotation matrices, not machine-local files.

File-level sha256 of calibrated.pt also covers capture manifests that record
machine-local paths, pids and retained-sample digests, so two machines can
serve byte-identical Rk/Rv/k_mean from differently hashed files. This prints
the canonical matrix digest (same function the prepare phase logs as
matrix_sha256) plus the schema identity fields, so like-for-like comparison
is explicit. Read-only: no NPU, no serving path, no artifact modification.
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path,
                        help="calibrated.pt artifact files to digest")
    args = parser.parse_args(argv)
    import torch
    from oscar_ascend.rotations import (load_rotation_reference, rotation_matrix_digest,
        rotation_reference_status)
    reference = load_rotation_reference()
    for path in args.artifacts:
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        digest = rotation_matrix_digest(artifact)
        record = {"artifact": str(path.resolve()),
                  "matrix_sha256": digest,
                  "format_version": artifact.get("format_version"),
                  "rotation_variant": artifact.get("rotation_variant"),
                  "source_grouping": artifact.get("source_grouping"),
                  "global_kv_heads": artifact.get("global_kv_heads"),
                  "head_dim": artifact.get("head_dim"),
                  "layers": len(artifact.get("layers", {})),
                  "calibrated": artifact.get("calibrated")}
        status = rotation_reference_status(reference, artifact.get("model_fingerprint"),
                                           artifact.get("calibration_profile"), digest)
        if status is not None:
            record["rotation_matrix_reference"] = status
            if status == "mismatch":
                record["expected_matrix_sha256"] = reference["matrix_sha256"]
        print(json.dumps(record, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
