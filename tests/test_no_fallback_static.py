# 档案 #27/#28/#69/#77/#110/#140；H01/H02/H05/H09：扫描可执行语法，
# 只允许已验证为 CPU 的原生 query_start_loc_cpu 镜像转列表，不放行 NPU 回读。
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_production_cannot_import_test_oracle():
    for path in (ROOT / "oscar_ascend").rglob("*.py"):
        if path.name == "reference.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").endswith("reference"), path
            if isinstance(node, ast.Import):
                assert all(not item.name.endswith("reference") for item in node.names), path


def test_no_silent_exception_swallowing():
    for folder in ("oscar_ascend", "tools"):
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    assert not all(isinstance(statement, ast.Pass) for statement in node.body), path


# Verified CPU mirrors may be list-converted only inside these functions.
# "inline" = the same function rejects a non-CPU device before converting.
# "builder" = the metadata builder (from_common -> current_cumulative_lengths
# raises on any non-CPU query_start_loc_cpu; from_common additionally rejects
# a non-CPU seq_lens_cpu_upper_bound) already validated the native CPU mirror
# before the value reaches the function, so operands must still be named CPU
# mirrors. Any other host conversion or NPU readback stays banned.
SANCTIONED_CPU_MIRRORS = {
    "current_attention.py": {"current_cumulative_lengths": "inline"},
    "metadata.py": {"from_common": "inline"},
    "current_only_dispatch.py": {"dispatch_current_suffix": "builder"},
    "mixed_decode_split.py": {"plan_mixed_decode": "inline",
                              "_slice_metadata": "builder"},
}
# Offline diagnostic wrapper, activated only with OSCAR_C16_BREAKDOWN_DIR set
# (impl.py dispatch gate); it copies bounded counters, never serving data,
# and is not part of the online hook path audited here.
DIAGNOSTIC_DEVICE_READBACK = {"c16_breakdown.py"}


def _rejects_non_cpu_device(function) -> bool:
    for node in ast.walk(function):
        if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Attribute)
                and node.left.attr == "type"
                and isinstance(node.left.value, ast.Attribute)
                and node.left.value.attr == "device"):
            if any(isinstance(value, ast.Constant) and value.value == "cpu"
                   for value in node.comparators):
                return True
    return False


def _root_name(expression):
    while isinstance(expression, ast.Subscript):
        expression = expression.value
    return expression.id if isinstance(expression, ast.Name) else None


def test_online_hooks_do_not_copy_device_data_to_host():
    for path in (ROOT / "oscar_ascend/integration").rglob("*.py"):
        if path.name in DIAGNOSTIC_DEVICE_READBACK:
            continue
        tree = ast.parse(path.read_text())
        sanctioned = SANCTIONED_CPU_MIRRORS.get(path.name, {})
        functions = {node.name: node for node in tree.body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for name, proof in sanctioned.items():
            assert name in functions, f"sanctioned CPU mirror helper {name} disappeared: {path}"
            if proof == "inline":
                assert _rejects_non_cpu_device(functions[name]), path
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "tolist":
                    owner = next((name for name in sanctioned
                                  if node in ast.walk(functions[name])), None)
                    assert owner is not None, path
                    if sanctioned[owner] == "builder":
                        root = _root_name(node.func.value)
                        assert root is not None and "cpu" in root.lower(), path
                else:
                    assert node.func.attr not in {"cpu", "numpy", "item"}, path
                if node.func.attr == "to":
                    values = [a.value for a in node.args if isinstance(a, ast.Constant)]
                    assert "cpu" not in values, path


def test_shell_scripts_do_not_copy_or_modify_native_sources():
    for path in (ROOT / "scripts").glob("*.sh"):
        source = path.read_text()
        assert "set -euo pipefail" in source
        if path.name == "setup_cannbot_tools.sh":
            # Root AGENTS.md governance: install-helper overwrites the repo
            # AGENTS.md, and this project script must snapshot and restore
            # that one governance file only. Any other cp stays banned.
            lines = source.splitlines()
            copies = [line for line in lines if re.search(r"(?:^|[;\s])cp(?:\s|$)", line)]
            assert all("AGENTS.md" in line or "AGENTS_SNAPSHOT" in line for line in copies), path
            source = "\n".join(line for line in lines if line not in copies)
        assert not re.search(r"(?:^|[;\s])cp(?:\s|$)", source), path
        assert not any("<<" in line and "|" in line for line in source.splitlines()), path


def test_source_headers_trace_archive():
    paths = []
    for folder in ("oscar_ascend", "tools", "scripts", "tests", "benchmarks", "csrc"):
        paths += [p for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in {".py", ".cpp", ".h", ".cmake", ".sh"}]
    paths += [ROOT / "csrc/CMakeLists.txt"]
    for path in paths:
        header = "\n".join(path.read_text().splitlines()[:18])
        assert any(word in header for word in ("档案", "Archive", "archive")), f"missing historical fault trace: {path}"
