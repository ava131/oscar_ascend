"""Run production OSCAR cache operators on the local Ascend910B4 simulator.

Archive #83/#94/#95/#127/#128/#164/#172: exact A2 target, visible failures,
physical page mappings and unchanged production sources. This is a separate
functional test command; install_serve.sh remains the user's service entry.
Neither CPU-debug nor an Ascend950 npusim run substitutes for this test.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from tools.phase import atomic_json, run_phase, terminal_line


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "csrc/experiments/offload_910b4"
FAMILIES = ("q1", "q4", "c4", "c16")
SOURCES = (
    "store_aligned_int2.cpp", "attention_official_tasks.cpp",
    "attention_cv_official_decode.cpp", "attention_cv_official_cluster4.cpp",
    "attention_cv_official_cluster16.cpp", "merge_lse.cpp",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity() -> dict[str, str]:
    paths = [ROOT / "csrc/kernels" / name for name in SOURCES]
    paths += sorted((ROOT / "csrc/kernels").glob("*.h"))
    paths += sorted(PROJECT.glob("*.py")) + [PROJECT / "CMakeLists.txt"]
    paths += [Path(__file__), ROOT / "tools/official_reference.py",
              ROOT / "oscar_ascend/integration/offload_payload.py",
              ROOT / "configs/acceptance_official_bf16.json",
              ROOT / "configs/acceptance_fp32_dequant_bf16.json"]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def sdk_paths(home: Path, mode: str = "ca") -> dict[str, Path]:
    """Fail closed: only the installed A2 model, never a real driver fallback."""
    home = home.expanduser().resolve()
    if mode not in ("ca", "pv"):
        raise ValueError("simulator mode must be ca (cycle) or pv (functional)")
    machine = platform.machine()
    if machine not in ("x86_64", "aarch64"):
        raise ValueError(f"unsupported CANN host architecture: {machine}")
    arch = home / f"{machine}-linux"
    # CANN's chip-name alias is a useful independent architecture check.
    simulator = arch / "simulator/Ascend910B4/lib"
    if not simulator.is_dir():
        simulator = arch / "simulator/dav_2201/lib"
    if simulator.resolve().parent.name != "dav_2201":
        raise ValueError("Ascend910B4 simulator must resolve to dav_2201 (A2)")
    compilers = [home / "bin/bisheng", home / "compiler/ccec_compiler/bin/bisheng"]
    compiler = next((path for path in compilers if path.is_file()), compilers[0])
    result = {"home": home, "arch": arch, "simulator": simulator.resolve(),
              "runtime": simulator.resolve() / ("libruntime_camodel.so" if mode == "ca" else "libruntime_cmodel.so"),
              "compiler": compiler}
    model_libraries = (["libnpu_drv_camodel.so"] if mode == "ca" else
                       ["libpem_davinci.so", "libnpu_drv_pvmodel.so", "libstars_pv.so", "libmodel_top_pv.so"])
    for path in (result["runtime"], *(result["simulator"] / name for name in model_libraries),
                 result["simulator"] / "config.json",
                 result["simulator"] / "config_stars.json", result["compiler"]):
        if not path.is_file():
            raise FileNotFoundError(f"Ascend910B4 simulator prerequisite missing: {path}")
    return result


def make_simulator_config(simulator: Path, output: Path) -> dict:
    """Only disable instruction dumps; retain the installed model parameters."""
    output.mkdir()
    detail = json.loads((simulator / "config.json").read_text())
    if not isinstance(detail.get("LOG"), dict):
        raise ValueError("installed simulator configuration has no LOG object")
    detail["LOG"]["core_enable_mask"] = ["0x0"]
    atomic_json(output / "config.json", detail)
    # Preserve this byte-for-byte: no smaller/faster simulated topology.
    stars = (simulator / "config_stars.json").read_bytes()
    (output / "config_stars.json").write_bytes(stars)
    return {"detail": detail, "stars": json.loads(stars),
            "changes": {"LOG.core_enable_mask": ["0x0"]},
            "stock_detail_sha256": sha(simulator / "config.json"),
            "stock_stars_sha256": sha(simulator / "config_stars.json")}


def environments(paths: dict[str, Path], config: Path) -> tuple[dict, dict]:
    host = dict(os.environ)
    # SDK loading must occur in the child, after its simulator environment is set.
    for name in ("LD_PRELOAD", "CAMODEL_CONFIG_PATH", "CAMODEL_LOG_PATH", "STARS_LOG_PATH"):
        host.pop(name, None)
    home, arch, sim = paths["home"], paths["arch"], paths["simulator"]
    host.update(ASCEND_HOME_PATH=str(home), ASCEND_CANN_PACKAGE_PATH=str(home),
                ASCEND_TOOLKIT_HOME=str(home), TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                OSCAR_TERMINAL_LOG_MODE="full", PYTHONUNBUFFERED="1")
    host["PATH"] = os.pathsep.join([str(paths["compiler"].parent),
                                    str(home / "bin"), host.get("PATH", "")])
    host["PYTHONPATH"] = os.pathsep.join([str(ROOT), host.get("PYTHONPATH", "")])
    libs = [str(arch / "lib64"), str(home / "lib64"),
            str(home / "compiler/lib64"), str(home / "devlib")]
    host["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [host.get("LD_LIBRARY_PATH", "")])
    child = dict(host)
    child.update(LD_PRELOAD=str(paths["runtime"]), CAMODEL_CONFIG_PATH=str(config),
                 ASCEND_RT_VISIBLE_DEVICES="0", ASCEND_VISIBLE_DEVICES="0",
                 OSCAR_OFFLOAD_SIMULATOR_MODE=("ca" if paths["runtime"].name == "libruntime_camodel.so" else "pv"))
    child["LD_LIBRARY_PATH"] = os.pathsep.join([str(sim), host["LD_LIBRARY_PATH"]])
    return host, child


def host_cxx_headers(environment: dict) -> dict:
    """Use the selected host compiler's headers, not an incomplete newer GCC.

    Bisheng can select a runtime-only GCC installation lacking C++ headers.
    Discover the working host toolchain instead of hardcoding this host's GCC13.
    This changes only the isolated test build's environment.
    """
    compiler = shutil.which(environment.get("CXX", "c++"), path=environment["PATH"])
    if compiler is None:
        raise FileNotFoundError("host C++ compiler is required for the CANN test build")
    probe = subprocess.run([compiler, "-E", "-x", "c++", "-", "-v"],
                           input="#include <cstdint>\n", text=True, capture_output=True,
                           env=environment, timeout=15, check=True)
    headers = []
    inside = False
    for line in probe.stderr.splitlines():
        if "#include <...> search starts here:" in line:
            inside = True
        elif "End of search list." in line:
            inside = False
        elif inside:
            path = Path(line.strip())
            if "/c++/" in str(path) and path.is_dir():
                headers.append(str(path))
    if not headers:
        raise RuntimeError("host C++ standard library include paths could not be verified")
    return {"compiler": compiler, "standard_library_headers": headers}


def compiled_target(build: Path) -> dict:
    """Bind the receipt to the compiler's A2 cube/vector flags, not a label."""
    cache = (build / "CMakeCache.txt").read_text()
    values = dict(line.split("=", 1) for line in cache.splitlines()
                  if "=" in line and not line.startswith(("#", "//")))
    for key in ("SOC_VERSION", "ASCEND_COMPUTE_UNIT"):
        matching = [value for name, value in values.items() if name.split(":", 1)[0] == key]
        if matching != ["ascend910b4"]:
            raise RuntimeError(f"compiled target {key} is not ascend910b4")
    flags = {word for path in build.rglob("flags.make") for word in path.read_text().split()
             if word.startswith("--cce-aicore-arch=")}
    if flags != {"--cce-aicore-arch=dav-c220-cube", "--cce-aicore-arch=dav-c220-vec"}:
        raise RuntimeError(f"compiled cube/vector architecture is not exactly dav-c220: {sorted(flags)}")
    return {"soc": "ascend910b4", "flags": sorted(flags),
            "cmake_cache_sha256": sha(build / "CMakeCache.txt")}


def run(args: argparse.Namespace) -> int:
    if not args.families or any(family not in FAMILIES for family in args.families):
        raise ValueError("at least one supported operator family is required")
    if len(set(args.families)) != len(args.families):
        raise ValueError("duplicate operator families are not allowed")
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 7200:
        raise ValueError("per-case timeout must be finite and in (0, 7200] seconds")
    if not 1 <= args.jobs <= 8:
        raise ValueError("build jobs must be in [1, 8]")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    mode = getattr(args, "simulator_mode", "ca")
    backend = "CANN_dav_2201_PVModel" if mode == "pv" else "CANN_dav_2201_CAModel"
    state = {"schema_version": 1, "status": "running", "soc": "ascend910b4",
             "architecture": "A2/dav-220", "backend": backend, "simulation_mode": mode,
             "requested_families": list(args.families), "phases": [], "cases": {},
             "real_npu": "not_run", "memcache_transport": "not_run",
             "graph": "not_run", "model_quality": "not_run", "performance": "not_measured"}
    report = output / "report.json"
    atomic_json(report, state)

    def phase(name: str, command: list[str], env: dict) -> None:
        limit = args.timeout if name.startswith("simulate_") else min(args.timeout, 900)
        result = run_phase(name, command, cwd=ROOT, log_dir=output / "logs",
                           timeout=limit, env=env)
        state["phases"].append(asdict(result))
        atomic_json(report, state)
        if result.returncode:
            raise ChildProcessError(f"{name} failed with exit {result.returncode}; log={result.log}")

    try:
        paths = sdk_paths(args.ascend_home, mode)
        state["sdk"] = {name: str(path) for name, path in paths.items()}
        state["source_sha256"] = source_identity()
        state["simulator_configuration"] = make_simulator_config(paths["simulator"], output / "config")
        versions = {}
        for name, base in (("compiler", paths["home"] / "share/info/bisheng-compiler"),
                           ("simulator", paths["home"] / "share/info/simulator"),
                           ("asc_devkit", paths["home"] / "compiler")):
            version = base / "version.info"
            if version.is_file():
                versions[name] = version.read_text()
        state["sdk_versions"] = versions
        host, child = environments(paths, output / "config")
        state["host_cxx"] = host_cxx_headers(host)
        host["CPLUS_INCLUDE_PATH"] = os.pathsep.join(
            state["host_cxx"]["standard_library_headers"] + [host.get("CPLUS_INCLUDE_PATH", "")])
        atomic_json(report, state)
        terminal_line(f"[oscar-offload-sim] CONFIGURED soc=ascend910b4 backend={backend} device=simulated:0")
        phase("configure", ["cmake", "-S", str(PROJECT), "-B", str(output / "build"),
                            "-DSOC_VERSION=ascend910b4", f"-DASCEND_HOME_PATH={paths['home']}",
                            f"-DCMAKE_CXX_COMPILER={state['host_cxx']['compiler']}"], host)
        phase("build", ["cmake", "--build", str(output / "build"), "--parallel", str(args.jobs)], host)
        state["compiled_target"] = compiled_target(output / "build")
        libraries = list((output / "build").rglob("liboscar_offload_910b4.so"))
        if len(libraries) != 1:
            raise RuntimeError(f"expected exactly one fresh operator library, found {len(libraries)}")
        library = libraries[0].resolve()
        state["library"] = {"path": str(library), "sha256": sha(library)}
        cases = [(family, family, False) for family in args.families]
        if "q1" in args.families:
            cases.append(("q1_cold", "q1", True))
        for case_name, family, cold in cases:
            fixture, case_output = output / "fixtures" / case_name, output / "cases" / case_name
            fixture_command = [sys.executable, str(PROJECT / "fixture.py"),
                               "--family", family, "--output", str(fixture)]
            if cold:
                fixture_command.append("--cold")
            phase(f"fixture_{case_name}", fixture_command, host)
            phase(f"simulate_{case_name}", [sys.executable, str(PROJECT / "replay.py"),
                                        "--family", family, "--fixture", str(fixture),
                                        "--library", str(library), "--output", str(case_output)], child)
            case = json.loads((case_output / "report.json").read_text())
            if case.get("status") != "passed":
                raise RuntimeError(f"{case_name} did not report successful numerical/protocol checks")
            if (case.get("backend") != backend or case.get("simulation_mode") != mode
                    or case.get("soc") != "ascend910b4"
                    or case.get("family") != family
                    or case.get("library_sha256") != state["library"]["sha256"]):
                raise RuntimeError(f"{case_name} result does not match the selected simulator, SoC, family and library")
            state["cases"][case_name] = case
            atomic_json(report, state)
        if source_identity() != state["source_sha256"] or sha(library) != state["library"]["sha256"]:
            raise RuntimeError("operator/test source or library changed during validation")
        state["status"] = "passed"
        terminal_line(f"[oscar-offload-sim] PASSED families={','.join(args.families)} cases={len(cases)} report={report}")
        return 0
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        terminal_line(f"[oscar-offload-sim] FAILED {state['error']}", stderr=True)
        return 1
    finally:
        atomic_json(report, state)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ascend-home", type=Path,
                        default=os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / f"offload_simulator_{stamp}")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--simulator-mode", choices=("pv", "ca"), default="ca",
                        help="ca: CAModel correctness acceptance (default); pv: diagnostic, failed mixed-kernel qualification on the local SDK")
    parser.add_argument("--timeout", type=float, default=7200,
                        help="Per-complete-case wall deadline (two attention arms); build/fixtures capped at 900s; not device timing")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.families = tuple(dict.fromkeys(args.families))
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        terminal_line(f"[oscar-offload-sim] FAILED {type(exc).__name__}: {exc}", stderr=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
