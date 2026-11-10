"""Archive #83/#94/#95/#127/#128/#164/#172: simulator orchestration contracts.

These are HOST unit tests. SDK files, operator libraries and child reports below
are explicit temporary placeholders, and run_phase is mocked. No case here runs
CAModel, a CANN kernel, Memcache or a NPU, and no acceptance evidence is produced.
"""
from argparse import Namespace
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from tools import test_offload_simulator as runner
from tools.phase import PhaseResult


MODE_LIBRARIES = {
    "ca": ("libruntime_camodel.so", "libnpu_drv_camodel.so"),
    "pv": ("libruntime_cmodel.so", "libpem_davinci.so", "libnpu_drv_pvmodel.so",
           "libstars_pv.so", "libmodel_top_pv.so"),
}


def mode_libraries_fixture(sim, mode):
    for name in MODE_LIBRARIES[mode]:
        (sim / name).write_text("HOST TEST PLACEHOLDER; NOT A LIBRARY")


def sdk_fixture(root, machine="x86_64", *, alias=True, chip="dav_2201", mode="ca"):
    """Create file-presence fixtures only; none is an executable SDK binary."""
    home = root / "host-sdk-fixture"
    sim = home / f"{machine}-linux/simulator/{chip}/lib"
    sim.mkdir(parents=True)
    mode_libraries_fixture(sim, mode)
    (sim / "config.json").write_text(json.dumps({
        "LOG": {"core_enable_mask": ["0xffffffff"], "format": "stock"},
        "topology": {"aic": 20, "aiv": 40}, "timing": {"memory": 17},
    }))
    (sim / "config_stars.json").write_text('{ "topology": {"clusters": 20}, "stock": true }\n')
    compiler = home / "compiler/ccec_compiler/bin/bisheng"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("HOST TEST PLACEHOLDER; NOT EXECUTABLE")
    if alias:
        (sim.parent.parent / "Ascend910B4").symlink_to(sim.parent, target_is_directory=True)
    return home, sim


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
@pytest.mark.parametrize("alias", [True, False])
@pytest.mark.parametrize("mode", ["ca", "pv"])
def test_only_exact_a2_model_is_resolved(tmp_path, monkeypatch, machine, alias, mode):
    monkeypatch.setattr(runner.platform, "machine", lambda: machine)
    home, sim = sdk_fixture(tmp_path, machine, alias=alias, mode=mode)
    actual = runner.sdk_paths(home, mode)
    assert actual["simulator"] == sim.resolve()
    assert actual["runtime"] == sim / MODE_LIBRARIES[mode][0]
    assert actual["simulator"].parent.name == "dav_2201"


def test_helper_without_mode_preserves_explicit_cycle_runtime_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, sim = sdk_fixture(tmp_path)
    mode_libraries_fixture(sim, "pv")
    assert runner.sdk_paths(home) == runner.sdk_paths(home, "ca")
    assert runner.sdk_paths(home)["runtime"].name == "libruntime_camodel.so"


@pytest.mark.parametrize("mode", ["ca", "pv"])
def test_ascend950_model_cannot_satisfy_910b4_alias(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, _ = sdk_fixture(tmp_path, chip="dav_3510", mode=mode)
    with pytest.raises(ValueError, match="dav_2201"):
        runner.sdk_paths(home, mode)


def test_sdk_prefers_modular_bisheng_location(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, _ = sdk_fixture(tmp_path)
    modular = home / "bin/bisheng"
    modular.parent.mkdir()
    modular.write_text("HOST TEST PLACEHOLDER; NOT EXECUTABLE")
    assert runner.sdk_paths(home)["compiler"] == modular


@pytest.mark.parametrize("missing", ["libruntime_camodel.so", "libnpu_drv_camodel.so",
                                    "config.json", "config_stars.json", "bisheng"])
def test_missing_model_prerequisite_never_uses_real_runtime(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, sim = sdk_fixture(tmp_path)
    path = home / "compiler/ccec_compiler/bin/bisheng" if missing == "bisheng" else sim / missing
    path.unlink()
    real_runtime = home / "x86_64-linux/lib64/libruntime.so"
    real_runtime.parent.mkdir()
    real_runtime.write_text("unrelated real-runtime placeholder")
    with pytest.raises(FileNotFoundError, match="simulator prerequisite missing"):
        runner.sdk_paths(home)


@pytest.mark.parametrize("missing", MODE_LIBRARIES["pv"])
def test_each_pv_prerequisite_is_required_even_when_complete_ca_exists(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, sim = sdk_fixture(tmp_path, mode="pv")
    mode_libraries_fixture(sim, "ca")
    (sim / missing).unlink()
    real = home / "x86_64-linux/lib64" / missing
    real.parent.mkdir(parents=True)
    real.write_text("HOST TEST UNRELATED RUNTIME PLACEHOLDER")
    # Neither the cycle model nor a same-named non-A2 library is a fallback.
    with pytest.raises(FileNotFoundError, match="prerequisite missing.*" + missing):
        runner.sdk_paths(home, "pv")


def test_complete_pv_cannot_substitute_for_missing_cycle_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, _ = sdk_fixture(tmp_path, mode="pv")
    with pytest.raises(FileNotFoundError, match="libruntime_camodel.so"):
        runner.sdk_paths(home, "ca")


@pytest.mark.parametrize("mode", ["cpu", "pvmodel", "CA", "", None])
def test_unknown_runtime_mode_is_rejected_without_fallback(tmp_path, mode):
    with pytest.raises(ValueError, match="simulator mode must be ca.*or pv"):
        runner.sdk_paths(tmp_path, mode)


def test_missing_simulator_and_unsupported_host_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.platform, "machine", lambda: "riscv64")
    with pytest.raises(ValueError, match="unsupported CANN host"):
        runner.sdk_paths(tmp_path)
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    with pytest.raises(FileNotFoundError, match="simulator prerequisite missing"):
        runner.sdk_paths(tmp_path)


def test_stock_topology_and_sources_unchanged_except_log_mask(tmp_path):
    _, sim = sdk_fixture(tmp_path)
    before_detail = (sim / "config.json").read_bytes()
    before_stars = (sim / "config_stars.json").read_bytes()
    result = runner.make_simulator_config(sim, tmp_path / "selected-config")
    expected = json.loads(before_detail)
    expected["LOG"]["core_enable_mask"] = ["0x0"]
    assert result["detail"] == expected
    assert result["changes"] == {"LOG.core_enable_mask": ["0x0"]}
    assert json.loads((tmp_path / "selected-config/config.json").read_text()) == expected
    assert (tmp_path / "selected-config/config_stars.json").read_bytes() == before_stars
    assert (sim / "config.json").read_bytes() == before_detail
    assert (sim / "config_stars.json").read_bytes() == before_stars
    assert result["stock_stars_sha256"] == runner.sha(sim / "config_stars.json")


def test_missing_stock_log_object_is_not_invented(tmp_path):
    _, sim = sdk_fixture(tmp_path)
    (sim / "config.json").write_text('{"topology":{"aic":20}}')
    with pytest.raises(ValueError, match="no LOG object"):
        runner.make_simulator_config(sim, tmp_path / "selected-config")


@pytest.mark.parametrize("threads", [2, 24])
def test_model_threads_change_only_existing_pem_fields_without_editing_sdk(tmp_path, threads):
    _, sim = sdk_fixture(tmp_path)
    stock = {"stars": {"ffts_mode": 1},
             "model_top": {"sim_type": 0, "num_aic": 24, "num_aiv": 48},
             "pem": {"parsim": 0, "parsim_thd_limit": 0, "keep": "stock"},
             "memory": {"latency": 17}}
    (sim / "config_stars.json").write_text(json.dumps(stock, indent=3) + "\n")
    before = {name: (sim / name).read_bytes() for name in ("config.json", "config_stars.json")}
    output = tmp_path / "selected-config"
    runner.make_simulator_config(sim, output, threads=threads)
    selected = json.loads((output / "config_stars.json").read_text())
    expected = json.loads(before["config_stars.json"])
    expected["pem"].update(parsim=1, parsim_thd_limit=threads)
    assert selected == expected
    detail = json.loads(before["config.json"])
    detail["LOG"]["core_enable_mask"] = ["0x0"]
    assert json.loads((output / "config.json").read_text()) == detail
    assert {name: (sim / name).read_bytes() for name in before} == before


def test_explicit_zero_threads_keeps_stock_stars_byte_for_byte(tmp_path):
    _, sim = sdk_fixture(tmp_path)
    before = (sim / "config_stars.json").read_bytes()
    runner.make_simulator_config(sim, tmp_path / "selected-config", threads=0)
    assert (tmp_path / "selected-config/config_stars.json").read_bytes() == before


@pytest.mark.parametrize("missing", ["pem", "parsim", "parsim_thd_limit"])
def test_parallel_model_configuration_does_not_invent_unsupported_fields(tmp_path, missing):
    _, sim = sdk_fixture(tmp_path)
    stars = {"model_top": {"sim_type": 0}, "pem": {"parsim": 0, "parsim_thd_limit": 0}}
    if missing == "pem":
        del stars[missing]
    else:
        del stars["pem"][missing]
    (sim / "config_stars.json").write_text(json.dumps(stars))
    with pytest.raises(ValueError, match="pem|parsim"):
        runner.make_simulator_config(sim, tmp_path / "selected-config", threads=2)


@pytest.mark.parametrize("threads", [-1, 25, True, 1.5, "2", None])
def test_invalid_model_threads_fail_before_configuration_creation(tmp_path, threads):
    _, sim = sdk_fixture(tmp_path)
    output = tmp_path / "selected-config"
    with pytest.raises(ValueError, match="thread"):
        runner.make_simulator_config(sim, output, threads=threads)
    assert not output.exists()


@pytest.mark.parametrize("mode", ["ca", "pv"])
def test_preload_is_child_only_and_device_zero_is_simulated(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, sim = sdk_fixture(tmp_path, mode=mode)
    inherited = {"LD_PRELOAD": "/unrelated/inherited.so", "CAMODEL_CONFIG_PATH": "/old/config",
                 "CAMODEL_LOG_PATH": "/old/log", "STARS_LOG_PATH": "/old/stars",
                 "TORCH_DEVICE_BACKEND_AUTOLOAD": "1", "ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7",
                 "OSCAR_OFFLOAD_SIMULATOR_MODE": "unrelated-inherited-mode"}
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    before = dict(os.environ)
    host, child = runner.environments(runner.sdk_paths(home, mode), tmp_path / "selected-config")
    assert dict(os.environ) == before
    for key in ("LD_PRELOAD", "CAMODEL_CONFIG_PATH", "CAMODEL_LOG_PATH", "STARS_LOG_PATH"):
        assert key not in host
    assert child["LD_PRELOAD"] == str(sim / MODE_LIBRARIES[mode][0])
    assert child["OSCAR_OFFLOAD_SIMULATOR_MODE"] == mode
    assert child["CAMODEL_CONFIG_PATH"] == str(tmp_path / "selected-config")
    assert child["ASCEND_RT_VISIBLE_DEVICES"] == child["ASCEND_VISIBLE_DEVICES"] == "0"
    assert host["TORCH_DEVICE_BACKEND_AUTOLOAD"] == child["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert child["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(sim)
    assert str(sim) not in host["LD_LIBRARY_PATH"].split(os.pathsep)


def compiled_fixture(build):
    """CMake text fixtures only; this helper never compiles an operator."""
    build.mkdir(exist_ok=True)
    (build / "CMakeCache.txt").write_text(
        "//HOST UNIT TEST FIXTURE\nSOC_VERSION:UNINITIALIZED=ascend910b4\n"
        "ASCEND_COMPUTE_UNIT:STRING=ascend910b4\n")
    for kind in ("cube", "vec"):
        directory = build / "CMakeFiles" / kind
        directory.mkdir(parents=True)
        (directory / "flags.make").write_text("CXX_FLAGS = --cce-aicore-arch=dav-c220-" + kind + "\n")
    return build


def test_compiled_architecture_requires_a2_soc_and_both_cube_vector_flags(tmp_path):
    build = compiled_fixture(tmp_path / "build")
    assert runner.compiled_target(build) == {
        "soc": "ascend910b4",
        "flags": ["--cce-aicore-arch=dav-c220-cube", "--cce-aicore-arch=dav-c220-vec"],
        "cmake_cache_sha256": runner.sha(build / "CMakeCache.txt"),
    }


@pytest.mark.parametrize("key", ["SOC_VERSION", "ASCEND_COMPUTE_UNIT"])
@pytest.mark.parametrize("failure", ["missing", "wrong", "ambiguous"])
def test_missing_wrong_or_ambiguous_cmake_target_cannot_claim_a2(tmp_path, key, failure):
    build = compiled_fixture(tmp_path / "build")
    cache = build / "CMakeCache.txt"
    lines = cache.read_text().splitlines()
    if failure == "missing":
        lines = [line for line in lines if not line.startswith(key + ":")]
    elif failure == "wrong":
        lines = [line.replace("ascend910b4", "ascend950") if line.startswith(key + ":") else line
                 for line in lines]
    else:
        lines.append(key + ":INTERNAL=ascend950")
    cache.write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError, match=key + " is not ascend910b4"):
        runner.compiled_target(build)


@pytest.mark.parametrize("failure", ["no_flags", "missing_vector", "wrong_arch", "mixed_arch"])
def test_missing_wrong_or_mixed_compiler_architecture_cannot_claim_a2(tmp_path, failure):
    build = compiled_fixture(tmp_path / "build")
    cube = build / "CMakeFiles/cube/flags.make"
    vector = build / "CMakeFiles/vec/flags.make"
    if failure == "no_flags":
        cube.unlink()
        vector.unlink()
    elif failure == "missing_vector":
        vector.unlink()
    elif failure == "wrong_arch":
        vector.write_text("CXX_FLAGS = --cce-aicore-arch=dav-c310-vec\n")
    else:
        vector.write_text(vector.read_text() + "CXX_FLAGS += --cce-aicore-arch=dav-c310-vec\n")
    with pytest.raises(RuntimeError, match="not exactly dav-c220"):
        runner.compiled_target(build)


def test_missing_cmake_cache_cannot_claim_compiled_target(tmp_path):
    with pytest.raises(FileNotFoundError):
        runner.compiled_target(tmp_path)


@pytest.fixture
def orchestration(tmp_path, monkeypatch):
    """Mock child execution; reports are temporary HOST fixtures, not evidence."""
    monkeypatch.setattr(runner.platform, "machine", lambda: "x86_64")
    home, _ = sdk_fixture(tmp_path)
    root = tmp_path / "source-fixture"
    project = root / "csrc/experiments/offload_910b4"
    kernels = root / "csrc/kernels"
    project.mkdir(parents=True)
    kernels.mkdir(parents=True)
    for name in runner.SOURCES:
        (kernels / name).write_text("host source identity fixture: " + name)
    (kernels / "contract.h").write_text("host header identity fixture")
    for name in ("fixture.py", "replay.py", "CMakeLists.txt"):
        (project / name).write_text("host test source identity fixture: " + name)
    (root / "configs").mkdir()
    for name in ("acceptance_official_bf16.json", "acceptance_fp32_dequant_bf16.json"):
        (root / "configs" / name).write_text('{"host_fixture":true}')
    (root / "tools").mkdir()
    (root / "tools/test_offload_simulator.py").write_text("host runner identity fixture")
    (root / "tools/offload_simulator_parallel.py").write_text("host parallel supervisor identity fixture")
    (root / "tools/phase.py").write_text("host phase identity fixture")
    (root / "tools/official_reference.py").write_text("host oracle identity fixture")
    (root / "oscar_ascend/integration").mkdir(parents=True)
    (root / "oscar_ascend/integration/offload_payload.py").write_text("host payload identity fixture")
    for name in ("layout.py", "lifecycle.py"):
        (root / "oscar_ascend" / name).write_text("host geometry identity fixture: " + name)
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "PROJECT", project)
    monkeypatch.setattr(runner, "__file__", str(root / "tools/test_offload_simulator.py"))
    monkeypatch.setattr(runner, "host_cxx_headers", lambda env:
                        {"compiler": "/host-fixture/c++", "standard_library_headers": ["/host-fixture/include/c++/13"]})
    for name in ("bisheng-compiler", "simulator"):
        version = home / "share/info" / name / "version.info"
        version.parent.mkdir(parents=True)
        version.write_text(f"host-fixture-version:{name}")
    args = Namespace(timeout=30, jobs=2, output=tmp_path / "host-orchestration-only",
                     ascend_home=home, families=("q1", "q4"))
    calls = []

    def mock_phase(name, command, *, cwd, log_dir, timeout, env):
        calls.append((name, list(command), dict(env)))
        if name == "build":
            build = args.output / "build"
            compiled_fixture(build)
            (build / "liboscar_offload_910b4.so").write_text("HOST MOCK; NOT AN OPERATOR LIBRARY")
        if name.startswith("fixture_"):
            folder = Path(command[command.index("--output") + 1])
            folder.mkdir(parents=True)
            family = command[command.index("--family") + 1]
            cores = int(command[command.index("--cores") + 1]) if "--cores" in command else 2
            (folder / "manifest.json").write_text(json.dumps({
                "schema": 1, "family": family, "soc": "ascend910b4", "cold": "--cold" in command,
                "geometry": {"cores": cores}, "files": {},
                "host_unit_test_fixture": True}))
        if name.startswith("simulate_"):
            case_name = name.removeprefix("simulate_")
            family = command[command.index("--family") + 1]
            case = args.output / "cases" / case_name
            case.mkdir(parents=True)
            mode = env["OSCAR_OFFLOAD_SIMULATOR_MODE"]
            backend = "CANN_dav_2201_PVModel" if mode == "pv" else "CANN_dav_2201_CAModel"
            library = Path(command[command.index("--library") + 1])
            manifest = Path(command[command.index("--fixture") + 1]) / "manifest.json"
            (case / "report.json").write_text(json.dumps({
                "status": "passed", "family": family, "backend": backend, "soc": "ascend910b4",
                "simulation_mode": mode,
                "library_sha256": runner.sha(library), "fixture_sha256": runner.sha(manifest),
                "checks": {name: True for name in runner.REQUIRED_CHECKS}, "cleanup_errors": [],
                "host_unit_test_fixture": True}))
        return PhaseResult(name, command, 0, 0, False, False, str(log_dir / f"{name}.log"), True)

    monkeypatch.setattr(runner, "run_phase", mock_phase)
    return args, calls, mock_phase


def read_report(args):
    return json.loads((args.output / "report.json").read_text())


@pytest.mark.parametrize("mode", [None, "ca", "pv"], ids=["legacy-default-ca", "explicit-ca", "explicit-pv"])
def test_host_mock_success_binds_all_requested_cases_without_accepting_other_backends(orchestration, mode):
    args, calls, _ = orchestration
    if mode is not None:
        args.simulator_mode = mode
    if mode == "pv":
        mode_libraries_fixture(args.ascend_home / "x86_64-linux/simulator/dav_2201/lib", "pv")
    assert runner.run(args) == 0
    report = read_report(args)
    assert report["status"] == "passed" and set(report["cases"]) == {*args.families, "q1_cold"}
    backend = "CANN_dav_2201_PVModel" if mode == "pv" else "CANN_dav_2201_CAModel"
    assert report["soc"] == "ascend910b4" and report["backend"] == backend
    assert report["simulation_mode"] == (mode or "ca")
    for key in ("real_npu", "memcache_transport", "graph", "model_quality"):
        assert report[key] == "not_run"
    assert report["performance"] == "not_measured"
    assert report["source_sha256"] == runner.source_identity()
    assert "csrc/kernels/store_aligned_int2.cpp" in report["source_sha256"]
    assert "csrc/kernels/contract.h" in report["source_sha256"]
    assert "csrc/experiments/offload_910b4/replay.py" in report["source_sha256"]
    assert "configs/acceptance_official_bf16.json" in report["source_sha256"]
    assert "tools/test_offload_simulator.py" in report["source_sha256"]
    assert "tools/offload_simulator_parallel.py" in report["source_sha256"]
    assert "tools/phase.py" in report["source_sha256"]
    assert "oscar_ascend/layout.py" in report["source_sha256"]
    assert "oscar_ascend/lifecycle.py" in report["source_sha256"]
    assert "tools/official_reference.py" in report["source_sha256"]
    assert "oscar_ascend/integration/offload_payload.py" in report["source_sha256"]
    assert report["sdk_versions"] == {"compiler": "host-fixture-version:bisheng-compiler",
                                      "simulator": "host-fixture-version:simulator"}
    assert report["library"]["sha256"] == runner.sha(Path(report["library"]["path"]))
    assert report["compiled_target"] == runner.compiled_target(args.output / "build")
    for name, command, env in calls:
        if name.startswith("simulate_"):
            assert env["LD_PRELOAD"].endswith("dav_2201/lib/" + MODE_LIBRARIES[mode or "ca"][0])
            assert env["OSCAR_OFFLOAD_SIMULATOR_MODE"] == (mode or "ca")
        else:
            assert "LD_PRELOAD" not in env
    assert "-DSOC_VERSION=ascend910b4" in calls[0][1]


@pytest.mark.parametrize("field", ["backend", "simulation_mode", "soc", "family", "library_sha256", "fixture_sha256"])
@pytest.mark.parametrize("failure", ["missing", "wrong"])
def test_success_child_report_must_match_requested_runtime_and_artifact(orchestration, monkeypatch, field, failure):
    args, _, original = orchestration
    args.simulator_mode = "pv"
    mode_libraries_fixture(args.ascend_home / "x86_64-linux/simulator/dav_2201/lib", "pv")
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "simulate_q1":
            path = args.output / "cases/q1/report.json"
            report = json.loads(path.read_text())
            if failure == "missing":
                del report[field]
            else:
                report[field] = {"backend": "CANN_dav_2201_CAModel", "simulation_mode": "ca", "soc": "ascend950",
                                 "family": "q4", "library_sha256": "0" * 64, "fixture_sha256": "0" * 64}[field]
            path.write_text(json.dumps(report))
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed" and report["cases"] == {}
    assert "does not match" in report["error"] or "fixture" in report["error"]


@pytest.mark.parametrize("check", ["independent_v4_oracle", "all_allocation_canaries", "cv_merge_bitwise_before_after"])
@pytest.mark.parametrize("failure", ["missing", "false", "truthy-integer"])
def test_pass_label_requires_each_numerical_protocol_check_exactly_true(orchestration, monkeypatch, check, failure):
    args, _, original = orchestration
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "simulate_q1":
            path = args.output / "cases/q1/report.json"
            receipt = json.loads(path.read_text())
            if failure == "missing":
                del receipt["checks"][check]
            else:
                receipt["checks"][check] = False if failure == "false" else 1
            path.write_text(json.dumps(receipt))
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed" and report["cases"] == {}
    assert "required numerical/protocol/cleanup checks" in report["error"]


@pytest.mark.parametrize("failure", ["missing-checks", "wrong-checks-type", "missing-cleanup", "failed-cleanup"])
def test_child_must_supply_explicit_checks_and_clean_cleanup_receipt(orchestration, monkeypatch, failure):
    args, _, original = orchestration
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "simulate_q1":
            path = args.output / "cases/q1/report.json"
            receipt = json.loads(path.read_text())
            if failure == "missing-checks":
                del receipt["checks"]
            elif failure == "wrong-checks-type":
                receipt["checks"] = [True] * 13
            elif failure == "missing-cleanup":
                del receipt["cleanup_errors"]
            else:
                receipt["cleanup_errors"] = ["aclrtFree failed"]
            path.write_text(json.dumps(receipt))
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    assert read_report(args)["status"] == "failed" and read_report(args)["cases"] == {}


@pytest.mark.parametrize("field", ["cores", "cold", "family", "soc"])
@pytest.mark.parametrize("failure", ["missing", "wrong"])
def test_generated_manifest_identity_is_validated_before_any_simulation(orchestration, monkeypatch, field, failure):
    args, calls, original = orchestration
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "fixture_q1":
            path = args.output / "fixtures/q1/manifest.json"
            manifest = json.loads(path.read_text())
            container = manifest["geometry"] if field == "cores" else manifest
            if failure == "missing":
                del container[field]
            else:
                container[field] = {"cores": 20, "cold": True, "family": "c16", "soc": "ascend950"}[field]
            path.write_text(json.dumps(manifest))
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed" and report["cases"] == {}
    assert "generated fixture does not match" in report["error"]
    assert not any(name.startswith("simulate_") for name, _, _ in calls)


def test_generated_cold_mode_requires_boolean_not_integer(orchestration, monkeypatch):
    args, calls, original = orchestration
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "fixture_q1":
            path = args.output / "fixtures/q1/manifest.json"
            manifest = json.loads(path.read_text())
            manifest["cold"] = 0  # Equal to False, but not the required boolean.
            path.write_text(json.dumps(manifest))
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    assert not any(name.startswith("simulate_") for name, _, _ in calls)


def test_pv_run_missing_model_library_stops_before_build(orchestration):
    args, calls, _ = orchestration
    args.simulator_mode = "pv"
    sim = args.ascend_home / "x86_64-linux/simulator/dav_2201/lib"
    mode_libraries_fixture(sim, "pv")
    (sim / "libpem_davinci.so").unlink()
    assert runner.run(args) == 1
    assert calls == []
    report = read_report(args)
    assert report["status"] == "failed" and report["backend"] == "CANN_dav_2201_PVModel"
    assert "libpem_davinci.so" in report["error"]


@pytest.mark.parametrize("options,expected", [([], ("ca", 7200)),
                                             (["--simulator-mode", "pv"], ("pv", 7200)),
                                             (["--simulator-mode", "ca"], ("ca", 7200)),
                                             (["--timeout", "1200"], ("ca", 1200))])
def test_cli_defaults_to_cycle_with_explicit_pv_diagnostic_and_complete_case_deadline(monkeypatch, options, expected):
    selected = []
    monkeypatch.setattr(runner.sys, "argv", ["test_offload_simulator"] + options)
    monkeypatch.setattr(runner, "run", lambda args: selected.append((args.simulator_mode, args.timeout,
                        args.simulator_threads, args.kernel_cores, args.case_jobs)) or 0)
    assert runner.main() == 0
    assert selected == [(*expected, 0, 2, 1)]


def test_cli_exposes_three_separate_acceleration_controls(monkeypatch):
    selected = []
    monkeypatch.setattr(runner.sys, "argv", ["test_offload_simulator", "--simulator-threads", "24",
                        "--kernel-cores", "20", "--case-jobs", "2", "--jobs", "3"])
    monkeypatch.setattr(runner, "run", lambda args: selected.append(
        (args.simulator_threads, args.kernel_cores, args.case_jobs, args.jobs)) or 0)
    assert runner.main() == 0
    assert selected == [(24, 20, 2, 3)]


def test_cli_does_not_silently_deduplicate_requested_families(tmp_path, monkeypatch):
    output = tmp_path / "not-created"
    monkeypatch.setattr(runner.sys, "argv", ["test_offload_simulator", "--families", "q1", "q1",
                                            "--output", str(output)])
    monkeypatch.setattr(runner, "sdk_paths", lambda *args, **kwargs: pytest.fail("invalid CLI reached SDK"))
    assert runner.main() == 1
    assert not output.exists()


@pytest.mark.parametrize("attribute,value", [
    ("simulator_threads", -1), ("simulator_threads", 25), ("simulator_threads", True),
    ("simulator_threads", 1.5), ("kernel_cores", 0), ("kernel_cores", 21),
    ("kernel_cores", True), ("kernel_cores", 1.5), ("case_jobs", 0),
    ("case_jobs", 5), ("case_jobs", True), ("case_jobs", 1.5),
])
def test_invalid_acceleration_control_fails_before_output_creation(tmp_path, attribute, value):
    args = Namespace(timeout=30, jobs=2, families=("q1",), output=tmp_path / "not-created")
    setattr(args, attribute, value)
    with pytest.raises(ValueError, match="simulator threads|kernel cores|case jobs"):
        runner.run(args)
    assert not args.output.exists()


def test_pv_diagnostic_cannot_accept_camode_parallel_thread_setting(tmp_path):
    args = Namespace(timeout=30, jobs=2, families=("q1",), output=tmp_path / "not-created",
                     simulator_mode="pv", simulator_threads=2)
    with pytest.raises(ValueError, match="ca mode only"):
        runner.run(args)
    assert not args.output.exists()


def test_parallel_case_specs_are_isolated_and_forward_cores_without_changing_build_jobs(orchestration, monkeypatch):
    args, calls, original = orchestration
    args.families = tuple(runner.FAMILIES)
    args.case_jobs, args.kernel_cores, args.simulator_threads, args.jobs = 2, 20, 2, 3
    stars_path = args.ascend_home / "x86_64-linux/simulator/dav_2201/lib/config_stars.json"
    stars = json.loads(stars_path.read_text())
    stars["pem"] = {"parsim": 0, "parsim_thd_limit": 0}
    stars_path.write_text(json.dumps(stars))
    snapshots = []
    def cases(specs, *, log_dir, timeout, jobs):
        snapshots.append(specs)
        assert jobs == 2 and timeout == args.timeout and log_dir == args.output / "logs"
        assert len([name for name, _, _ in calls if name.startswith("fixture_")]) == 5
        assert not any(name.startswith("simulate_") for name, _, _ in calls)
        assert [spec["name"] for spec in specs[:2]] == ["simulate_c16", "simulate_c4"]
        assert len({spec["cwd"] for spec in specs}) == len({spec["env"]["TMPDIR"] for spec in specs}) == 5
        results = []
        for spec in specs:
            case_name = spec["name"].removeprefix("simulate_")
            assert spec["cwd"] == args.output / "work" / case_name
            assert spec["cwd"].is_dir()
            temporary = Path(spec["env"]["TMPDIR"])
            assert temporary.is_dir() and temporary.is_relative_to(spec["cwd"])
            assert spec["env"]["LD_PRELOAD"].endswith("dav_2201/lib/libruntime_camodel.so")
            results.append(original(spec["name"], spec["command"], cwd=spec["cwd"],
                                    env=spec["env"], log_dir=log_dir, timeout=timeout))
        return results
    monkeypatch.setattr(runner, "run_cases", cases)
    assert runner.run(args) == 0 and len(snapshots) == 1
    report = read_report(args)
    assert report["status"] == "passed" and len(report["cases"]) == 5
    assert {k: report["execution"][k] for k in ("simulator_threads", "kernel_cores", "case_jobs", "build_jobs")} == {
        "simulator_threads": 2, "kernel_cores": 20, "case_jobs": 2, "build_jobs": 3}
    build = next(command for name, command, _ in calls if name == "build")
    assert build[build.index("--parallel") + 1] == "3"
    for name, command, _ in calls:
        if name.startswith("fixture_"):
            assert command[command.index("--cores") + 1] == "20"
    chosen = json.loads((args.output / "config/config_stars.json").read_text())
    assert chosen["pem"] == {"parsim": 1, "parsim_thd_limit": 2}


@pytest.mark.parametrize("failure", ["missing-receipt", "duplicate-receipt", "wrong-phase", "nonzero-exit",
                                    "missing-report", "failed-report", "wrong-fixture", "changed-fixture", "incomplete-cleanup"])
def test_parallel_receipt_or_case_failure_cannot_make_aggregate_pass(orchestration, monkeypatch, failure):
    args, _, original = orchestration
    args.case_jobs = 2
    def cases(specs, *, log_dir, timeout, jobs):
        results = [original(spec["name"], spec["command"], cwd=spec["cwd"], env=spec["env"],
                            log_dir=log_dir, timeout=timeout) for spec in specs]
        if failure == "missing-receipt":
            return results[:-1]
        if failure == "duplicate-receipt":
            return [results[0], results[0], *results[2:]]
        if failure == "wrong-phase":
            return [replace(results[0], phase="simulate_unrequested"), *results[1:]]
        if failure == "nonzero-exit":
            return [replace(results[0], returncode=17),
                    *(replace(result, returncode=130, interrupted=True) for result in results[1:])]
        if failure == "incomplete-cleanup":
            return [replace(results[0], cleanup_complete=False), *results[1:]]
        path = args.output / "cases/q1/report.json"
        if failure == "missing-report":
            path.unlink()
        elif failure == "changed-fixture":
            (args.output / "fixtures/q1/manifest.json").write_text('{"changed":true}')
        else:
            report = json.loads(path.read_text())
            report["status" if failure == "failed-report" else "fixture_sha256"] = (
                "failed" if failure == "failed-report" else "0" * 64)
            path.write_text(json.dumps(report))
        return results
    monkeypatch.setattr(runner, "run_cases", cases)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed" and report["error"]
    if failure == "nonzero-exit":
        assert "exit 17" in report["error"]
        assert [phase["returncode"] for phase in report["phases"] if phase["phase"].startswith("simulate_")] == [17, 130, 130]


def test_sequential_mode_retains_order_with_unique_case_work_directories(orchestration, monkeypatch):
    args, calls, original = orchestration
    def phase(name, command, **kwargs):
        if name.startswith("simulate_"):
            case_name = name.removeprefix("simulate_")
            assert kwargs["cwd"] == args.output / "work" / case_name
            assert kwargs["cwd"].is_dir() and Path(kwargs["env"]["TMPDIR"]).is_dir()
        return original(name, command, **kwargs)
    monkeypatch.setattr(runner, "run_phase", phase)
    monkeypatch.setattr(runner, "run_cases", lambda *args, **kwargs: pytest.fail("legacy serial path called parallel helper"))
    assert runner.run(args) == 0
    assert [name for name, _, _ in calls] == ["configure", "build", "fixture_q1", "simulate_q1",
                                            "fixture_q4", "simulate_q4", "fixture_q1_cold", "simulate_q1_cold"]


def test_zero_exit_with_incomplete_sequential_cleanup_cannot_pass(orchestration, monkeypatch):
    args, _, original = orchestration
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        return replace(result, cleanup_complete=False) if name == "simulate_q1" else result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed" and report["cases"] == {}
    assert "cleanup" in report["error"].lower()


def test_full_matrix_adds_distinct_cold_fixture_but_uses_exact_q1_reader(orchestration):
    args, calls, _ = orchestration
    args.families = tuple(runner.FAMILIES)
    assert runner.run(args) == 0
    report = read_report(args)
    assert set(report["cases"]) == {"q1", "q4", "c4", "c16", "q1_cold"}
    assert report["requested_families"] == list(args.families)
    fixtures = {name: command for name, command, _ in calls if name.startswith("fixture_")}
    assert len(fixtures) == 5
    assert {name for name, command in fixtures.items() if "--cold" in command} == {"fixture_q1_cold"}
    cold = fixtures["fixture_q1_cold"]
    assert cold[cold.index("--family") + 1] == "q1"
    assert Path(cold[cold.index("--output") + 1]) == args.output / "fixtures/q1_cold"
    replay = next(command for name, command, _ in calls if name == "simulate_q1_cold")
    assert replay[replay.index("--family") + 1] == "q1"
    assert Path(replay[replay.index("--fixture") + 1]) == args.output / "fixtures/q1_cold"
    assert Path(replay[replay.index("--output") + 1]) == args.output / "cases/q1_cold"
    assert report["cases"]["q1_cold"]["family"] == "q1"


def test_no_cold_case_is_added_without_q1(orchestration):
    args, calls, _ = orchestration
    args.families = ("q4", "c4")
    assert runner.run(args) == 0
    assert set(read_report(args)["cases"]) == set(args.families)
    assert all("--cold" not in command and not name.endswith("_cold")
               for name, command, _ in calls)


@pytest.mark.parametrize("case_name", ["q4", "q1_cold"])
@pytest.mark.parametrize("failure", ["missing_report", "failed_report", "child_failure"])
def test_missing_or_failed_case_cannot_make_aggregate_pass(orchestration, monkeypatch, failure, case_name):
    args, _, original = orchestration
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "simulate_" + case_name:
            case = args.output / "cases" / case_name / "report.json"
            if failure == "missing_report":
                case.unlink()
            elif failure == "failed_report":
                case.write_text('{"status":"failed","host_unit_test_fixture":true}')
            else:
                result = PhaseResult(name, command, 7, 0, False, False, result.log, True)
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed"
    assert set(report["cases"]) == ({"q1"} if case_name == "q4" else {"q1", "q4"})
    assert report["error"]


@pytest.mark.parametrize("changed", ["kernel", "header", "fixture", "acceptance", "library", "runner", "oracle", "payload", "parallel_helper", "phase", "layout", "lifecycle", "config", "stars"])
def test_source_or_library_change_during_run_rejects_host_report(orchestration, monkeypatch, changed):
    args, _, original = orchestration
    paths = {
        "kernel": runner.ROOT / "csrc/kernels/store_aligned_int2.cpp",
        "header": runner.ROOT / "csrc/kernels/contract.h",
        "fixture": runner.PROJECT / "fixture.py",
        "acceptance": runner.ROOT / "configs/acceptance_official_bf16.json",
        "library": args.output / "build/liboscar_offload_910b4.so",
        "runner": runner.ROOT / "tools/test_offload_simulator.py",
        "oracle": runner.ROOT / "tools/official_reference.py",
        "payload": runner.ROOT / "oscar_ascend/integration/offload_payload.py",
        "parallel_helper": runner.ROOT / "tools/offload_simulator_parallel.py",
        "phase": runner.ROOT / "tools/phase.py",
        "layout": runner.ROOT / "oscar_ascend/layout.py",
        "lifecycle": runner.ROOT / "oscar_ascend/lifecycle.py",
        "config": args.output / "config/config.json",
        "stars": args.output / "config/config_stars.json",
    }
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "simulate_q1_cold":
            paths[changed].write_text("mutated host fixture")
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed" and "changed during validation" in report["error"]


def test_prerequisite_failure_writes_failed_report_without_running_phases(orchestration, monkeypatch):
    args, calls, _ = orchestration
    (args.ascend_home / "x86_64-linux/simulator/dav_2201/lib/libruntime_camodel.so").unlink()
    assert runner.run(args) == 1
    assert calls == []
    assert read_report(args)["status"] == "failed"


def test_wrong_compiled_target_stops_before_any_fixture_or_simulation(orchestration, monkeypatch):
    args, calls, original = orchestration
    def phase(name, command, **kwargs):
        result = original(name, command, **kwargs)
        if name == "build":
            (args.output / "build/CMakeFiles/vec/flags.make").unlink()
        return result
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 1
    report = read_report(args)
    assert report["status"] == "failed" and report["cases"] == {}
    assert "not exactly dav-c220" in report["error"]
    assert [name for name, _, _ in calls] == ["configure", "build"]


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), 7201])
def test_invalid_deadline_rejected_before_output_creation(tmp_path, timeout):
    args = Namespace(timeout=timeout, jobs=2, output=tmp_path / "not-created", families=("q1",))
    with pytest.raises(ValueError, match="timeout"):
        runner.run(args)
    assert not args.output.exists()


@pytest.mark.parametrize("deadline", [30, 900, 901, 7200])
def test_complete_case_budget_does_not_expand_build_or_fixture_deadlines(orchestration, monkeypatch, deadline):
    args, _, original = orchestration
    args.timeout = deadline
    limits = {}
    def phase(name, command, **kwargs):
        limits[name] = kwargs["timeout"]
        return original(name, command, **kwargs)
    monkeypatch.setattr(runner, "run_phase", phase)
    assert runner.run(args) == 0
    assert set(limits) == {"configure", "build", "fixture_q1", "simulate_q1", "fixture_q4",
                           "simulate_q4", "fixture_q1_cold", "simulate_q1_cold"}
    for name, limit in limits.items():
        assert limit == (deadline if name.startswith("simulate_") else min(deadline, 900))


@pytest.mark.parametrize("families", [(), ("Ascend950",), ("q1", "q1")])
def test_empty_invalid_or_duplicate_families_cannot_report_pass(tmp_path, families):
    args = Namespace(timeout=30, jobs=2, output=tmp_path / "not-created", families=families)
    with pytest.raises(ValueError, match="family|families"):
        runner.run(args)
    assert not args.output.exists()


def test_host_header_discovery_checks_selected_compiler_and_real_directories(tmp_path, monkeypatch):
    cpp = tmp_path / "include/c++/13"
    target = tmp_path / "include/x86_64-linux/c++/13"
    cpp.mkdir(parents=True)
    target.mkdir(parents=True)
    environment = {"PATH": "/chosen/toolchain", "CXX": "selected-c++", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    seen = []
    def which(name, *, path):
        assert name == "selected-c++" and path == environment["PATH"]
        return "/chosen/toolchain/selected-c++"
    def probe(command, **kwargs):
        seen.append(command)
        assert command == ["/chosen/toolchain/selected-c++", "-E", "-x", "c++", "-", "-v"]
        assert kwargs["input"] == "#include <cstdint>\n"
        assert kwargs["env"] is environment and kwargs["timeout"] == 15 and kwargs["check"] is True
        return SimpleNamespace(stderr="ignored before search\n#include <...> search starts here:\n"
                               f" {cpp}\n {target}\n /missing/c++/99\n /usr/include\n"
                               "End of search list.\n /not/a/header\n")
    monkeypatch.setattr(runner.shutil, "which", which)
    monkeypatch.setattr(runner.subprocess, "run", probe)
    assert runner.host_cxx_headers(environment) == {
        "compiler": "/chosen/toolchain/selected-c++", "standard_library_headers": [str(cpp), str(target)]}
    assert len(seen) == 1


@pytest.mark.parametrize("failure", ["missing_compiler", "compile_failure", "no_headers"])
def test_host_header_discovery_failure_is_not_ignored(monkeypatch, failure):
    monkeypatch.setattr(runner.shutil, "which", lambda *a, **kw:
                        None if failure == "missing_compiler" else "/host-fixture/c++")
    def probe(command, **kwargs):
        if failure == "compile_failure":
            raise subprocess.CalledProcessError(1, command, stderr="cstdint missing")
        return SimpleNamespace(stderr="#include <...> search starts here:\n /usr/include\nEnd of search list.")
    monkeypatch.setattr(runner.subprocess, "run", probe)
    expected = {"missing_compiler": FileNotFoundError, "compile_failure": subprocess.CalledProcessError,
                "no_headers": RuntimeError}[failure]
    with pytest.raises(expected):
        runner.host_cxx_headers({"PATH": "/host-fixture"})
