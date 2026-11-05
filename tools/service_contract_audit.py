"""Archive #175/#180/#182: explain incompatible diagnostic identities explicitly.

Container order, physical devices and ports are not version labels. This helper
compares the caller's already-normalized contracts exactly; it does not drop
additional fields to manufacture comparability or accept failed measurements.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.probe_model_regression import digest, sha


MAX_REPORT_BYTES = 64 * 1024 * 1024
MAX_DIFFERENCES = 128


def contract_differences(left, right):
    result = []

    def visit(a, b, path):
        if not isinstance(a, (dict, list)) and type(a) is type(b) and a == b:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                name = path + "/" + key.replace("~", "~0").replace("/", "~1")
                if key not in a or key not in b:
                    result.append(dict(path=name, kind="added" if key not in a else "removed",
                        left=a.get(key), right=b.get(key)))
                else:
                    visit(a[key], b[key], name)
        elif isinstance(a, list) and isinstance(b, list):
            for index in range(max(len(a), len(b))):
                name = path + "/" + str(index)
                if index >= len(a) or index >= len(b):
                    result.append(dict(path=name, kind="added" if index >= len(a) else "removed",
                        left=a[index] if index < len(a) else None, right=b[index] if index < len(b) else None))
                else:
                    visit(a[index], b[index], name)
        else:
            result.append(dict(path=path or "/", kind="changed", left=a, right=b))

    visit(left, right, "")
    return result


def compare_previous_contracts(shared, current_contract, current_identity, *, exclude_report=None):
    if digest(current_contract) != current_identity:
        raise ValueError("current comparison contract hash mismatch")
    excluded = Path(exclude_report).resolve() if exclude_report else None
    rows = []
    for path in sorted(Path(shared).glob("oscar-service-check-*/report.json")):
        if excluded is not None and path.resolve() == excluded:
            continue
        row = dict(report=str(path), compatible=False, numerical_comparison_eligible=False)
        rows.append(row)
        try:
            if path.stat().st_size > MAX_REPORT_BYTES:
                raise ValueError("saved service report exceeds audit size bound")
            raw = path.read_bytes()
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("saved service report is not an object")
            row["report_sha256"] = hashlib.sha256(raw).hexdigest()
            if sha(path) != row["report_sha256"]:
                raise ValueError("saved service report changed during read")
            row["original_status"] = value.get("status")
            row["comparison_identity"] = value.get("comparison_identity")
            if "comparison_contract" not in value:
                row.update(status="unavailable", reason="saved report has no comparison contract")
                continue
            contract = value["comparison_contract"]
            if digest(contract) != row["comparison_identity"]:
                raise ValueError("saved comparison contract hash mismatch")
            differences = contract_differences(current_contract, contract)
            row.update(status="verified", compatible=not differences,
                numerical_comparison_eligible=not differences and value.get("status") in {"completed", "partial"}
                    and value.get("inputs_unchanged") is True,
                difference_count=len(differences), differences=differences[:MAX_DIFFERENCES],
                differences_sha256=digest(differences), differences_omitted=max(0, len(differences)-MAX_DIFFERENCES))
        except (OSError, ValueError, TypeError, KeyError) as error:
            row.update(status="invalid", error=f"{type(error).__name__}: {error}")
    return dict(status="completed", reports=rows,
        compatible=sum(row["compatible"] for row in rows),
        incompatible=sum(row.get("status") == "verified" and not row["compatible"] for row in rows),
        invalid=sum(row.get("status") == "invalid" for row in rows),
        scope="CPU contract comparison including failed runs; incompatibility excludes numerical pairing; no container-order/device inference")
