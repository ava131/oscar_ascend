"""Archive #175/#180: CPU comparison of explicitly matched service tensors.

This is a diagnostic, not a numerical tolerance or model-quality acceptance
gate. Physical page IDs are provenance; collectors must hash logical metadata
separately. A common generated string is not an input-token identity.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re


SCHEMA_VERSION = 1
KEY_FIELDS = ("case", "phase", "step", "layer", "boundary", "rank")
IDENTITY_FIELDS = ("input_token_ids_sha256", "positions_sha256", "logical_metadata_sha256")
MAX_TENSOR_BYTES = 128 * 1024 * 1024
SCOPE = ("CPU comparison of saved tensors with identical declared token/position/logical-metadata identities; "
         "sampled boundaries only, not causal localization or numerical/model-quality acceptance")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _key(record):
    if not isinstance(record, dict):
        raise ValueError("trace record/key must be an object")
    for name in ("case", "boundary"):
        if not isinstance(record.get(name), str) or not record[name]:
            raise ValueError("trace key requires nonempty " + name)
    if record.get("phase") not in ("prefill", "decode", "mixed"):
        raise ValueError("unsupported trace phase")
    for name in ("step", "layer", "rank"):
        if type(record.get(name)) is not int or record[name] < 0:
            raise ValueError("trace key requires nonnegative integer " + name)
    return tuple(record[name] for name in KEY_FIELDS)


def _key_dict(key):
    return dict(zip(KEY_FIELDS, key))


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _read_trace(directory):
    root = Path(directory).resolve(strict=True)
    manifest = root / "trace.json"
    raw = manifest.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported trace schema")
    if not isinstance(value.get("records"), list) or not isinstance(value.get("metadata", {}), dict):
        raise ValueError("trace requires records and metadata objects")
    records = {}
    for record in value["records"]:
        key = _key(record)
        if key in records:
            raise ValueError("duplicate trace key: " + repr(key))
        if record.get("status") not in ("captured", "skipped"):
            raise ValueError("trace record requires captured/skipped status")
        records[key] = record
    declared = value.get("expected_keys")
    expected = set()
    if declared is not None:
        if not isinstance(declared, list):
            raise ValueError("expected_keys must be a list")
        for item in declared:
            key = _key(item)
            if key in expected:
                raise ValueError("duplicate expected trace key")
            expected.add(key)
        if set(records) - expected:
            raise ValueError("record is outside declared trace coverage")
    missing = expected - records.keys()
    skipped = [key for key, record in records.items() if record["status"] == "skipped"]
    complete = (value.get("status") == "completed" and declared is not None and bool(expected)
                and not missing and not skipped)
    coverage = dict(status="complete" if complete else "partial", expected_keys_declared=declared is not None,
                    expected=len(expected) if declared is not None else None, recorded=len(records),
                    captured=sum(r["status"] == "captured" for r in records.values()), skipped=len(skipped),
                    missing=len(missing), source_status=value.get("status"),
                    scope="declared trace selection only; not all model layers or all executions")
    return dict(root=root, manifest=manifest, sha256=hashlib.sha256(raw).hexdigest(),
                metadata=value.get("metadata", {}), records=records, expected=expected, coverage=coverage)


def _tensor(root, record, max_tensor_bytes, protected):
    import torch
    entry = record.get("tensor")
    if not isinstance(entry, dict):
        raise ValueError("missing tensor descriptor")
    relative = entry.get("path")
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("tensor path must be relative")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("tensor path escapes trace directory")
    if path.stat().st_size > max_tensor_bytes:
        raise ValueError("tensor file exceeds diagnostic size bound")
    raw = path.read_bytes()
    if len(raw) > max_tensor_bytes:
        raise ValueError("tensor file exceeds diagnostic size bound")
    if not _digest(entry.get("sha256")) or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("tensor hash mismatch")
    protected[path] = entry["sha256"]
    # Load the exact bytes whose digest was checked, avoiding a second path read.
    tensor = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        raise ValueError("saved payload must be one dense tensor")
    integer_types = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if (tensor.device.type != "cpu" or tensor.is_complex() or tensor.is_quantized
            or not (tensor.is_floating_point() or tensor.dtype in integer_types)):
        raise ValueError("comparison requires a dense real numeric CPU tensor")
    if list(tensor.shape) != entry.get("shape") or str(tensor.dtype) != entry.get("dtype"):
        raise ValueError("tensor shape/dtype differs from descriptor")
    if tensor.numel() * tensor.element_size() > max_tensor_bytes:
        raise ValueError("decoded tensor exceeds diagnostic size bound")
    return tensor.detach().contiguous()


def _pair(key, left, right, max_tensor_bytes, protected):
    row = _key_dict(key)
    a, b = left["records"].get(key), right["records"].get(key)
    if a is None or b is None:
        return dict(row, status="missing", missing_from="both" if a is None and b is None else "left" if a is None else "right")
    if a["status"] != "captured" or b["status"] != "captured":
        return dict(row, status="skipped", left_status=a["status"], right_status=b["status"],
                    left_reason=a.get("reason"), right_reason=b.get("reason"))
    missing_identity = [name for name in IDENTITY_FIELDS if not _digest(a.get(name)) or not _digest(b.get(name))]
    if missing_identity:
        return dict(row, status="identity_unavailable", fields=missing_identity)
    changed_identity = [name for name in IDENTITY_FIELDS if a[name] != b[name]]
    if changed_identity:
        return dict(row, status="input_mismatch", fields=changed_identity)
    row.update({name: a[name] for name in IDENTITY_FIELDS})
    try:
        x = _tensor(left["root"], a, max_tensor_bytes, protected)
        y = _tensor(right["root"], b, max_tensor_bytes, protected)
    except (ValueError, OSError, RuntimeError, TypeError, EOFError, pickle.UnpicklingError) as error:
        return dict(row, status="invalid_tensor", error=f"{type(error).__name__}: {error}")
    if x.shape != y.shape or x.dtype != y.dtype:
        return dict(row, status="tensor_mismatch", left_shape=list(x.shape), right_shape=list(y.shape),
                    left_dtype=str(x.dtype), right_dtype=str(y.dtype))
    if not x.numel():
        return dict(row, status="empty_tensor", shape=list(x.shape), dtype=str(x.dtype))
    import torch
    finite_x, finite_y = torch.isfinite(x), torch.isfinite(y)
    if not bool(finite_x.all()) or not bool(finite_y.all()):
        return dict(row, status="nonfinite", left_nonfinite=int((~finite_x).sum()),
                    right_nonfinite=int((~finite_y).sum()))
    if not x.is_floating_point():
        # Packed codes/tags must be compared exactly. An int64 -> float64
        # conversion would lose adjacent large tags; int64 subtraction can
        # overflow. Bounded chunks of Python integers avoid both errors.
        max_abs = squared = nx2 = ny2 = dot = 0
        xf, yf = x.reshape(-1), y.reshape(-1)
        for start in range(0, xf.numel(), 4096):
            for av, bv in zip(xf[start:start+4096].tolist(), yf[start:start+4096].tolist()):
                av, bv = int(av), int(bv)
                delta = av-bv
                max_abs = max(max_abs, abs(delta))
                squared += delta*delta
                nx2 += av*av
                ny2 += bv*bv
                dot += av*bv
        rms = math.sqrt(squared / x.numel())
        cosine = dot / math.sqrt(nx2*ny2) if nx2 and ny2 else None
        arithmetic = "exact integer differences and reduction sums; floating RMS/cosine"
    else:
        # Float64 arithmetic avoids overflowing when subtracting finite BF16/FP32 values.
        # Scaling keeps the reductions finite even for large finite float64 captures.
        xf, yf = x.reshape(-1).double(), y.reshape(-1).double()
        scale = max(float(xf.abs().max()), float(yf.abs().max()))
        if scale:
            xs, ys = xf / scale, yf / scale
            delta = xs - ys
            max_abs = float(delta.abs().max()) * scale
            rms = float(torch.sqrt(torch.mean(delta.square()))) * scale
            nx, ny = float(torch.linalg.vector_norm(xs)), float(torch.linalg.vector_norm(ys))
            cosine = float(torch.dot(xs, ys) / (nx * ny)) if nx and ny else None
        else:
            max_abs = rms = 0.0
            cosine = None
        arithmetic = "scaled float64"
    metrics = dict(max_abs=max_abs, rms=rms, cosine=cosine)
    if any(v is not None and not math.isfinite(v) for v in metrics.values()):
        return dict(row, status="metric_overflow", shape=list(x.shape), dtype=str(x.dtype))
    return dict(row, status="compared", shape=list(x.shape), dtype=str(x.dtype), numel=x.numel(),
                value_equal=bool(torch.equal(x, y)),
                changed_elements=int((x != y).sum()), metric_arithmetic=arithmetic,
                bitwise_equal=bool(torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8))),
                **metrics)


def compare_traces(left_dir, right_dir, *, max_tensor_bytes=MAX_TENSOR_BYTES):
    """Compare declared matching records; numerical inequality is an observation."""
    if type(max_tensor_bytes) is not int or max_tensor_bytes <= 0:
        raise ValueError("max_tensor_bytes must be a positive integer")
    result = dict(status="failed", scope=SCOPE, quality_acceptance="not_measured", rows=[])
    try:
        left, right = _read_trace(left_dir), _read_trace(right_dir)
        result.update(left=dict(directory=str(left["root"]), manifest_sha256=left["sha256"],
                                metadata=left["metadata"], coverage=left["coverage"]),
                      right=dict(directory=str(right["root"]), manifest_sha256=right["sha256"],
                                 metadata=right["metadata"], coverage=right["coverage"]))
        keys = sorted(left["records"].keys() | right["records"].keys() | left["expected"] | right["expected"])
        protected = {left["manifest"]: left["sha256"], right["manifest"]: right["sha256"]}
        rows = [_pair(key, left, right, max_tensor_bytes, protected) for key in keys]
        counts = Counter(row["status"] for row in rows)
        failures = any(counts[k] for k in ("invalid_tensor", "tensor_mismatch", "nonfinite", "metric_overflow"))
        complete = (bool(rows) and counts["compared"] == len(rows)
                    and left["coverage"]["status"] == right["coverage"]["status"] == "complete")
        earliest = {}
        for row in rows:
            if row["status"] == "compared" and not row["value_equal"]:
                group = tuple(row[name] for name in ("case", "phase", "step", "rank"))
                if group not in earliest or row["layer"] < earliest[group]["layer"]:
                    earliest[group] = {name: row[name] for name in KEY_FIELDS}
        unchanged = all(sha(path) == digest for path, digest in protected.items())
        result.update(status="failed" if failures or not unchanged else "completed" if complete else "partial",
                      counts=dict(counts), compared=counts["compared"], rows=rows, inputs_unchanged=unchanged,
                      earliest_observed_changed_layers=list(earliest.values()),
                      earliest_scope="earliest captured numerical difference among comparable records; not the first causal defect")
    except (ValueError, OSError, TypeError, KeyError) as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    return result


def compare_with_repeats(left_dir, right_dir, *, left_repeat=None, right_repeat=None):
    """Report repeat controls at the same key, never subtract unrelated maxima."""
    cross = compare_traces(left_dir, right_dir)
    controls = {}
    if left_repeat is not None:
        controls["left_repeat"] = compare_traces(left_dir, left_repeat)
    if right_repeat is not None:
        controls["right_repeat"] = compare_traces(right_dir, right_repeat)
    indices = {name: {_key(row): row for row in report["rows"] if row["status"] == "compared"}
               for name, report in controls.items()}
    joined = []
    for row in cross["rows"]:
        if row["status"] != "compared":
            continue
        key = _key(row)
        entry = dict(**_key_dict(key), cross={k: row[k] for k in ("max_abs", "rms", "cosine", "value_equal")})
        for name, index in indices.items():
            control = index.get(key)
            if control is not None and all(control[k] == row[k] for k in IDENTITY_FIELDS):
                entry[name] = {k: control[k] for k in ("max_abs", "rms", "cosine", "value_equal")}
            else:
                entry[name] = None
        joined.append(entry)
    reports = [cross, *controls.values()]
    status = ("failed" if any(r["status"] == "failed" for r in reports)
              else "completed" if all(r["status"] == "completed" for r in reports) and len(controls) == 2
              else "partial")
    return dict(status=status, cross=cross, controls=controls, pointwise=joined,
                scope="matched-key repeat observations, not confidence intervals or a noise tolerance", quality_acceptance="not_measured")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, type=Path)
    parser.add_argument("--right", required=True, type=Path)
    parser.add_argument("--left-repeat", type=Path)
    parser.add_argument("--right-repeat", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    if any(destination.is_relative_to(directory.resolve()) for directory in
           (args.left, args.right, args.left_repeat, args.right_repeat) if directory is not None):
        parser.error("--output must be outside the input trace directories")
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    report = compare_with_repeats(args.left, args.right, left_repeat=args.left_repeat, right_repeat=args.right_repeat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("SERVICE_TRACE_COMPARE " + json.dumps(dict(status=report["status"],
          compared=report["cross"].get("compared", 0), counts=report["cross"].get("counts", {}),
          controls={k: v["status"] for k, v in report["controls"].items()}, report=str(args.output),
          quality_acceptance="not_measured", scope=SCOPE)))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
