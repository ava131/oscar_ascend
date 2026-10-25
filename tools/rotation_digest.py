# 档案 trace: cross-machine PT parity digest (2026-10-23); evidence contract in configs/rotation_reference.json; read-only.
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


def provenance_summary(artifact):
    """Existing evidence only: do not open retained samples or launch a model."""
    import torch
    from oscar_ascend.rotations import rotation_matrix_digest
    calibration = artifact.get('calibration', {})
    capture = artifact.get('capture_manifest', {})
    refit = artifact.get('refit_provenance', {})
    keys = ('Rk', 'Rv', 'k_mean')
    components = {}
    bf16_components = {}
    for key in keys:
        layers = {name: {key: entry[key]} for name, entry in artifact['layers'].items()
                  if key in entry}
        if layers:
            components[key] = rotation_matrix_digest({'layers': layers})
            rounded = {name: {key: entry[key].to(torch.bfloat16)}
                       for name, entry in layers.items()}
            bf16_components[key] = rotation_matrix_digest({'layers': rounded})
    return {
        'component_sha256': components,
        'bf16_component_sha256': bf16_components,
        'fit_metadata': {key: calibration.get(key) for key in
                         ('prompt_sha256', 'tokens', 'max_tokens', 'tp_size',
                          'global_q_heads', 'global_kv_heads', 'statistics_device',
                          'model_forward_device', 'created_at_unix')},
        'capture_present': bool(capture),
        'capture_prompt_sha256': capture.get('prompt_sha256'),
        'capture_tokens': capture.get('token_count'),
        'capture_rank_files': [
            {'name': Path(path).name, 'file_sha256': digest}
            for path, digest in sorted(capture.get('rank_sha256', {}).items())],
        'refit_present': bool(refit),
        'refit_operation': refit.get('operation'),
        'source_calibration_profile': refit.get('source_calibration_profile'),
        'import_present': bool(artifact.get('import_provenance')),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path,
                        help="calibrated.pt artifact files to digest")
    parser.add_argument('--provenance', action='store_true',
                        help='include component digests and recorded capture/refit provenance')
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
        if args.provenance:
            record['provenance'] = provenance_summary(artifact)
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
