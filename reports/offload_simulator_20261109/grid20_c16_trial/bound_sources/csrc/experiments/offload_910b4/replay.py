"""Archive #37-49/#83/#94/#126-128/#145/#148/#164: A2 offload replay.

D.4 four questions: exercise store/prepare/fused FIA/merge; the failed path
materialized full history; unchanged production readers unpack bounded tiles
and these test-only transfers copy packed+snapshot bytes; no timing claim is
made. This child verifies the selected official dav_2201 PVModel or CAModel
before any ACL init. Neither mode can fall back to a physical device.
"""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import traceback

from oscar_ascend.integration.offload_payload import CacheComponent, CacheLayerDescriptor


SIMULATOR_MODES = {
    "ca": ("libruntime_camodel.so", "libnpu_drv_camodel.so", "CANN_dav_2201_CAModel"),
    "pv": ("libruntime_cmodel.so", "libnpu_drv_pvmodel.so", "CANN_dav_2201_PVModel"),
}


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def ints(data, code="i"):
    return tuple(row[0] for row in struct.iter_unpack("<" + code, data))


def compare_float(actual, expected, label):
    require(len(actual) == len(expected), label + " byte count")
    maximum = 0.0
    for index, (a, e) in enumerate(zip(ints(actual, "f"), ints(expected, "f"))):
        if e == -math.inf:
            require(a == -math.inf, f"{label}[{index}] expected -inf, got {a}")
        else:
            require(math.isfinite(a) and math.isfinite(e), f"{label}[{index}] nonfinite")
            delta = abs(a - e)
            require(delta <= .005 + .005 * abs(e),
                    f"{label}[{index}] actual={a} expected={e} exceeds frozen v4 tolerance")
            maximum = max(maximum, delta)
    return {"max_abs": maximum, "atol": .005, "rtol": .005}


def simulator_runtime():
    """Verify the loaded simulator, not merely an environment string."""
    mode = os.environ.get("OSCAR_OFFLOAD_SIMULATOR_MODE", "")
    require(mode in SIMULATOR_MODES, "explicit OSCAR_OFFLOAD_SIMULATOR_MODE=pv|ca required")
    runtime_name, driver_name, backend = SIMULATOR_MODES[mode]
    preload = Path(os.environ.get("LD_PRELOAD", "")).resolve()
    require(preload.is_file() and preload.name == runtime_name
            and preload.parent.parent.name == "dav_2201",
            "explicit dav_2201 " + mode + " simulator preload required")
    config = Path(os.environ.get("CAMODEL_CONFIG_PATH", ""))
    require((config / "config.json").is_file() and (config / "config_stars.json").is_file(),
            "explicit simulator configuration required")
    # Loading ACL is safe only after the process-wide runtime preload is set;
    # all init/device functions remain uncalled until maps have been checked.
    acl = C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
    mapped = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
              if line.split() and line.split()[-1].startswith("/")}
    require(preload in mapped, "selected simulator runtime not present in process maps")
    other_runtime = SIMULATOR_MODES["pv" if mode == "ca" else "ca"][0]
    require(not any(path.name == other_runtime for path in mapped), "both simulator runtimes were loaded")
    runtimes = [path for path in mapped if path.name.startswith("libruntime") and ".so" in path.name]
    # libascendcl DT_NEEDED also maps SDK libruntime.so/common. Those mappings
    # alone do not establish execution: ELF global interposition must bind the
    # real device/memory entrypoints to the selected simulator implementations.
    class DlInfo(C.Structure):
        _fields_ = [("filename", C.c_char_p), ("base", C.c_void_p),
                    ("symbol", C.c_char_p), ("address", C.c_void_p)]

    process, model = C.CDLL(None), C.CDLL(str(preload), mode=C.RTLD_GLOBAL)
    dladdr = process.dladdr
    dladdr.argtypes, dladdr.restype = [C.c_void_p, C.POINTER(DlInfo)], C.c_int
    bindings = {}
    for name in ("rtSetDevice", "rtMalloc", "rtMemcpy", "rtSetSocVersion",
                 "aclrtSetDeviceImpl", "aclrtMallocImpl", "aclrtMemcpyImpl"):
        address = C.cast(getattr(process, name), C.c_void_p).value
        expected = C.cast(getattr(model, name), C.c_void_p).value
        info = DlInfo()
        require(address == expected and dladdr(C.c_void_p(address), C.byref(info)) != 0
                and info.filename and Path(info.filename.decode()).resolve() == preload,
                name + " does not bind to the selected simulator; refusing ACL initialization")
        bindings[name] = str(Path(info.filename.decode()).resolve())
    drivers = [path for path in mapped if path.name.startswith("libnpu_drv")]
    selected_driver = (preload.parent / driver_name).resolve()
    require(selected_driver in drivers, "selected simulator driver is not loaded")
    allowed_drivers = {selected_driver, (preload.parent / "libnpu_drv.so").resolve()}
    require(all(path in allowed_drivers for path in drivers), "a different simulator or real NPU driver was loaded")
    return acl, {"mode": mode, "backend": backend, "preload": str(preload),
                 "selected_driver": str(selected_driver), "mapped_runtimes": sorted(map(str, runtimes)),
                 "global_symbol_bindings": bindings,
                 "mapped_drivers": sorted(map(str, drivers)), "simulated_device": 0}


class Runtime:
    def __init__(self, library, output):
        log = output / ("log_" + os.environ.get("OSCAR_OFFLOAD_SIMULATOR_MODE", "unconfigured"))
        log.mkdir()
        os.environ.update(CAMODEL_LOG_PATH=str(log), STARS_LOG_PATH=str(log))
        self.acl, self.evidence = simulator_runtime()
        self.owners = []
        self.stream = C.c_void_p()
        self.initialized = self.device_set = False
        self.lib = C.CDLL(str(library.resolve()), mode=C.RTLD_GLOBAL)
        self.init = self.api("aclInit", [C.c_char_p])
        self.set_device = self.api("aclrtSetDevice", [C.c_int])
        self.reset = self.api("aclrtResetDevice", [C.c_int])
        self.finalize = self.api("aclFinalize", [])
        self.alloc = self.api("aclrtMalloc", [C.POINTER(C.c_void_p), C.c_size_t, C.c_int])
        self.free = self.api("aclrtFree", [C.c_void_p])
        self.copy = self.api("aclrtMemcpy", [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_int])
        self.sync = self.api("aclrtSynchronizeStream", [C.c_void_p])
        self.destroy = self.api("aclrtDestroyStream", [C.c_void_p])
        create = self.api("aclrtCreateStream", [C.POINTER(C.c_void_p)])
        model = C.CDLL(self.evidence["preload"], mode=C.RTLD_GLOBAL)
        set_soc = model.rtSetSocVersion
        set_soc.argtypes, set_soc.restype = [C.c_char_p], C.c_int
        self.check("rtSetSocVersion Ascend910B4", set_soc(b"Ascend910B4"))
        self.check("aclInit", self.init(None)); self.initialized = True
        self.check("aclrtSetDevice simulator:0", self.set_device(0)); self.device_set = True
        get_soc = self.acl.aclrtGetSocName
        get_soc.argtypes, get_soc.restype = [], C.c_char_p
        soc = get_soc()
        require(soc == b"Ascend910B4", f"runtime selected an unexpected SoC: {soc!r}")
        self.evidence["runtime_soc"] = soc.decode()
        self.check("aclrtCreateStream", create(C.byref(self.stream)))

    def api(self, name, argtypes):
        method = getattr(self.acl, name)
        method.argtypes, method.restype = argtypes, C.c_int
        return method

    @staticmethod
    def check(label, code):
        if code:
            raise RuntimeError(f"{label}: ACL rc={code}")

    def upload(self, address, data):
        host = C.create_string_buffer(data, len(data))
        self.check("host to simulator", self.copy(C.c_void_p(address), len(data), host, len(data), 1))

    def download(self, address, size):
        host = C.create_string_buffer(size)
        self.check("simulator to host", self.copy(host, size, C.c_void_p(address), size, 2))
        return host.raw

    def launch(self, name, cores, pointers, scalars, types):
        method = getattr(self.lib, "aclrtlaunch_" + name)
        method.argtypes = [C.c_uint32, C.c_void_p] + [C.c_void_p] * len(pointers) + types
        method.restype = C.c_uint32
        print("OFFLOAD_SIM_LAUNCH", name, flush=True)
        self.check(name, method(cores, self.stream, *[C.c_void_p(p) for p in pointers], *scalars))
        self.check("synchronize " + name, self.sync(self.stream))
        print("OFFLOAD_SIM_COMPLETE", name, flush=True)

    def close(self):
        errors = []
        for allocation in reversed(self.owners):
            code = self.free(allocation)
            if code:
                errors.append(f"aclrtFree rc={code}")
        if self.stream.value:
            code = self.destroy(self.stream)
            if code:
                errors.append(f"aclrtDestroyStream rc={code}")
        if self.device_set:
            code = self.reset(0)
            if code:
                errors.append(f"aclrtResetDevice rc={code}")
        if self.initialized:
            code = self.finalize()
            if code:
                errors.append(f"aclFinalize rc={code}")
        return errors


class Buffer:
    guard = b"\xd7" * 64

    def __init__(self, runtime, name, data):
        self.runtime, self.name, self.size = runtime, name, len(data)
        self.base = C.c_void_p()
        runtime.check("allocate " + name, runtime.alloc(C.byref(self.base), self.size + 128, 0))
        runtime.owners.append(self.base)
        self.address = self.base.value + 64
        runtime.upload(self.base.value, self.guard + data + self.guard)

    def read(self):
        data = self.runtime.download(self.base.value, self.size + 128)
        require(data[:64] == self.guard and data[-64:] == self.guard, self.name + " allocation canary changed")
        return data[64:-64]

    def write(self, data):
        require(len(data) == self.size, self.name + " replacement byte count")
        self.runtime.upload(self.address, data)

    def check_guards(self):
        require(self.runtime.download(self.base.value, 64) == self.guard and
                self.runtime.download(self.address + self.size, 64) == self.guard,
                self.name + " allocation canary changed")

    # The same production descriptor classes can own simulator GM without
    # importing torch/NPU. No byte_view is used by this pointer transport.
    def data_ptr(self):
        return self.address

    def untyped_storage(self):
        return self

    def nbytes(self):
        return self.size

    def storage_offset(self):
        return 0

    def element_size(self):
        return 1


def execute(args, report):
    manifest = json.loads((args.fixture / "manifest.json").read_text())
    require(manifest["schema"] == 1 and manifest["soc"] == "ascend910b4"
            and manifest["family"] == args.family and manifest["dequant_mode"] == 0,
            "fixture identity mismatch")
    require((manifest["atol"], manifest["rtol"]) == (.005, .005), "frozen tolerance changed")
    files = {}
    for name, identity in manifest["files"].items():
        payload = (args.fixture / (name + ".bin")).read_bytes()
        require(len(payload) == identity["size"] and hashlib.sha256(payload).hexdigest() == identity["sha256"],
                name + " fixture identity changed")
        files[name] = payload
    report.update(fixture_sha256=hashlib.sha256((args.fixture / "manifest.json").read_bytes()).hexdigest(),
                  library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(), scope=manifest["scope"])
    runtime = Runtime(args.library, args.output)
    report["runtime"] = runtime.evidence
    report["backend"] = runtime.evidence["backend"]
    report["simulation_mode"] = runtime.evidence["mode"]
    buffers = {}

    def buf(name, data):
        result = Buffer(runtime, name, data)
        buffers[name] = result
        return result

    try:
        g = manifest["geometry"]
        n, hq, hk, dim = (g[name] for name in ("n", "hq", "hk", "dim"))
        segments = 3 * g["splits"]
        tasks = n * hk * segments
        for name in ("pool", "q", "ck", "cv", "rv", "table", "slots", "starts", "lens",
                     "store_k", "store_v", "store_slots", "store_positions"):
            buf(name, files[name])
        sizes = {"qr": n * hq * dim * 2, "q_status": n * hq * 4,
                 "store_status": len(files["store_slots"]) // 8 * hk * 4,
                 "tasks": tasks * 128, "positions": n * 8,
                 "partial": n * hq * segments * dim * 4, "lse": n * hq * segments * 4,
                 "status": tasks * 8, "output": n * hq * dim * 4, "output_lse": n * hq * 4,
                 "merge_status": n * hq * 4, "stats": g["cores"] * 64,
                 "workspace": g["cores"] * {"q1": 1146880, "q4": 1146880,
                                              "c4": 2494464, "c16": 7487488}[args.family]}
        for name, size in sizes.items():
            buf(name, b"\x85" * size)
        pool = buffers["pool"]
        addresses = {name: value.address for name, value in buffers.items()}
        addresses.update(wk=pool.address + g["snapshot_offset"],
                         wv=pool.address + g["snapshot_offset"] + g["key_bytes"],
                         tags=pool.address + g["snapshot_offset"] + g["key_bytes"] + g["value_bytes"])
        pointer_identity = dict(addresses)
        components = tuple(CacheComponent(owner=pool, num_blocks=g["blocks"], **item)
                           for item in manifest["components"])
        descriptor = CacheLayerDescriptor("full", "oscar_full", g["blocks"], components, ())
        source_ids, target_ids = manifest["transfer_source_ids"], manifest["transfer_target_ids"]
        descriptor.validate_block_mapping(descriptor, source_ids, target_ids)
        source_ranges, target_ranges = descriptor.ranges(source_ids), descriptor.ranges(target_ids)
        local_ranges = descriptor.ranges(manifest["local_prefix_ids"])
        i64 = C.c_int64

        def store(key="store_k", count=1, status="store_status", offset=0):
            row_bytes = hk * dim * 2
            runtime.launch("oscar_store_aligned_int2_kernel", g["cores"],
                [addresses[key] + offset * row_bytes, addresses["store_v"] + offset * row_bytes,
                 addresses[key] + offset * row_bytes, addresses["store_v"] + offset * row_bytes,
                 addresses["store_slots"] + offset * 8, addresses["store_positions"] + offset * 8,
                 addresses["pool"], addresses["wk"], addresses["wv"], addresses["tags"],
                 addresses[status] + offset * hk * 4],
                [count, hk, dim, g["block"], g["blocks"],
                 g["packed_offset"], g["packed_stride"], g["snapshot_stride"] // 2,
                 g["snapshot_stride"] // 2, g["snapshot_stride"] // 8,
                 g["sink"], g["recent"] + g["speculative"], .96, .92], [i64] * 12 + [C.c_float] * 2)

        writer = manifest["writer"]
        require(writer["live_rows"] == sum(chunk["end"] - chunk["begin"] for chunk in writer["chunks"])
                and writer["live_rows"] + writer["independently_preseeded_packed_rows"] == g["context"]
                and writer["all_snapshots_produced_by_real_writer"] is True,
                "writer/preseed scope accounting differs")
        for chunk in writer["chunks"]:
            store(count=chunk["tokens"], offset=chunk["offset_rows"])
        report["writer"] = writer
        written = pool.read()
        (args.output / "writer_pool.bin").write_bytes(written)
        require(written == files["expected_pool"], "production writer differs from independent packed/snapshot bytes")
        require(not any(ints(buffers["store_status"].read())), "writer status must be exactly zero including poisoned padding")
        report["checks"]["writer_packed_snapshots_and_unused_bytes_exact"] = True
        # Live nonfinite input must not publish even one packed/snapshot byte.
        buf("bad_key", b"\xc0\x7f" + files["store_k"][2:])
        buf("bad_store_status", b"\x85" * (hk * 4))
        addresses.update(bad_key=buffers["bad_key"].address, bad_store_status=buffers["bad_store_status"].address)
        store("bad_key", 1, "bad_store_status")
        require(ints(buffers["bad_store_status"].read()) == (2,), "live nonfinite writer status")
        require(pool.read() == written, "failed writer mutated cache")
        report["checks"]["writer_nonfinite_no_publication"] = True

        def query(source="q", target="qr", status="q_status"):
            runtime.launch("oscar_copy_validate_bf16_query_kernel", g["cores"],
                           [addresses[k] for k in (source, "slots", target, status)], [n, hq, dim], [i64] * 3)

        query()
        require(buffers["qr"].read() == files["expected_qr"], "query copy/padding bytes differ")
        require(not any(ints(buffers["q_status"].read())), "query status")
        buf("bad_q", b"\xc0\x7f" + files["q"][2:])
        buf("bad_qr", b"\x85" * sizes["qr"]); buf("bad_qstatus", b"\x85" * sizes["q_status"])
        addresses.update({k: buffers[k].address for k in ("bad_q", "bad_qr", "bad_qstatus")})
        query("bad_q", "bad_qr", "bad_qstatus")
        require(ints(buffers["bad_qstatus"].read()) == (2,) + (0,) * (n * hq - 1), "query exact nonfinite/padding status")
        require(buffers["bad_qr"].read()[-hq * dim * 2:] == b"\0" * (hq * dim * 2), "query poisoned padding escaped")
        report["checks"]["query_nonfinite_and_padding"] = True

        def prepare():
            buffers["tasks"].write(b"\x85" * sizes["tasks"])
            buffers["positions"].write(b"\x85" * sizes["positions"])
            slot_context = args.family == "q1"
            runtime.launch("oscar_prepare_official_attention_tasks_kernel", g["cores"],
                [addresses[k] for k in ("starts", "lens", "slots", "tasks", "positions")],
                [1, n, hq, hk, g["sink"], g["recent"], g["splits"], True,
                 addresses["table"] if slot_context else 0, g["columns"] if slot_context else 0, slot_context],
                [i64] * 7 + [C.c_bool, C.c_void_p, i64, C.c_bool])
            require(buffers["tasks"].read() == files["expected_tasks"], "native prepare task ownership differs")
            require(buffers["positions"].read() == files["expected_positions"], "prepare logical positions differ")

        kernel = {"q1": "oscar_attention_cv_official_decode_q1_kernel",
                  "q4": "oscar_attention_cv_official_decode_kernel",
                  "c4": "oscar_attention_cv_official_cluster4_kernel",
                  "c16": "oscar_attention_cv_official_cluster16_kernel"}[args.family]
        cv_attrs = [n, hq, hk, dim, 1, g["columns"], tasks, g["block"], g["blocks"],
                    g["packed_offset"], g["packed_stride"], g["snapshot_stride"] // 2,
                    g["snapshot_stride"] // 8, g["sink"], g["recent"], g["speculative"],
                    g["splits"], dim**-.5, 0]

        def attention(label):
            prepare()
            immutable_pool = pool.read()
            for name in ("partial", "lse", "status", "workspace", "stats", "output", "output_lse", "merge_status"):
                buffers[name].write(b"\x85" * sizes[name])
            order = ["q", "qr", "ck", "cv", "rv", "pool", "table", "wk", "wv", "tags", "tasks",
                     "partial", "lse", "status", "workspace"]
            if args.family in ("c4", "c16"):
                order.append("stats")
            runtime.launch(kernel, g["cores"], [addresses[k] for k in order], cv_attrs,
                           [i64] * 17 + [C.c_float, C.c_int32])
            result = {name: buffers[name].read() for name in ("partial", "lse", "status")}
            for name, data in result.items():
                (args.output / (label + "_" + name + ".bin")).write_bytes(data)
            require(not any(ints(result["status"])), label + " nonzero CV status")
            runtime.launch("oscar_merge_lse_kernel", g["cores"],
                           [addresses[k] for k in ("partial", "lse", "output", "output_lse", "merge_status")],
                           [n * hq, segments, dim], [i64] * 3)
            result.update({name: buffers[name].read() for name in ("output", "output_lse", "merge_status")})
            for name in ("output", "output_lse", "merge_status"):
                (args.output / (label + "_" + name + ".bin")).write_bytes(result[name])
            require(not any(ints(result["merge_status"])), label + " nonzero merge status")
            report.setdefault("numerics", {})[label] = {
                name: compare_float(result[name], files["expected_" + name], label + " " + name)
                for name in ("partial", "lse", "output", "output_lse")}
            require(result["partial"][-hq * segments * dim * 4:] == b"\0" * (hq * segments * dim * 4), "padding partial nonzero")
            require(result["lse"][-hq * segments * 4:] == struct.pack("<f", -math.inf) * hq * segments, "padding LSE")
            require(result["output"][-hq * dim * 4:] == b"\0" * (hq * dim * 4), "padding merged output")
            require(result["output_lse"][-hq * 4:] == struct.pack("<f", -math.inf) * hq, "padding merged LSE")
            if args.family in ("c4", "c16"):
                stats = ints(buffers["stats"].read(), "q")
                cluster_size = 4 if args.family == "c4" else 16
                counts = [sum(stats[index::8]) for index in (0, 1, 2, 6)]
                require(counts == [hk, hk * cluster_size, hk * g["splits"], hk * cluster_size],
                        label + " actual mature cluster/C1 ownership differs: " + str(counts))
                report.setdefault("cluster_ownership", {})[label] = counts
            require(pool.read() == immutable_pool, label + " reader modified packed/snapshot bytes")
            require(buffers["tasks"].read() == files["expected_tasks"], label + " reader modified tasks")
            for value in buffers.values():
                value.check_guards()
            return result

        baseline = attention("before")
        saved = [runtime.download(item.address, item.size_bytes) for item in source_ranges]
        local = [runtime.download(item.address, item.size_bytes) for item in local_ranges]
        expected_after = bytearray(written)
        for index, (src, dst, payload) in enumerate(zip(source_ranges, target_ranges, saved)):
            require(src.address != dst.address and src.size_bytes == dst.size_bytes, "relocation geometry")
            (args.output / f"saved_{index}_{src.component_name}.bin").write_bytes(payload)
            runtime.upload(src.address, b"\xa9" * src.size_bytes)
            expected_after[src.offset_bytes:src.offset_bytes + src.size_bytes] = b"\xa9" * src.size_bytes
            require(runtime.download(src.address, src.size_bytes) == b"\xa9" * src.size_bytes, "source was not overwritten")
            runtime.upload(dst.address, payload)
            expected_after[dst.offset_bytes:dst.offset_bytes + dst.size_bytes] = payload
            require(runtime.download(dst.address, dst.size_bytes) == payload, "restored component bytes differ")
        require(pool.read() == bytes(expected_after), "relocation touched unused/shared bytes")
        require([runtime.download(item.address, item.size_bytes) for item in local_ranges] == local,
                "mixed local prefix changed during remote restore")
        buffers["table"].write(files["target_table"])
        buffers["slots"].write(files["target_slots"])
        restored = attention("after")
        require(restored == baseline, "restored attention/status/LSE differ bitwise from resident state")
        require(all(addresses[name] == address for name, address in pointer_identity.items()), "cache/operator address rebinding")
        for name in ("q", "ck", "cv", "rv", "starts", "lens", "store_k", "store_v", "store_slots", "store_positions"):
            require(buffers[name].read() == files[name], name + " readonly input changed")
        report["checks"].update(prepare_logical_identity_before_after=True, saved_source_overwritten=True,
            descriptor_components_restored_exactly=True, unused_bytes_and_local_prefix_unchanged=True,
            cv_merge_bitwise_before_after=True, independent_v4_oracle=True, padding_zero_and_negative_infinity=True,
            stable_addresses=True, all_allocation_canaries=True, readonly_inputs=True)
        report["transfer"] = {"source_ids": source_ids, "target_ids": target_ids,
                              "local_prefix_ids": manifest["local_prefix_ids"],
                              "component_bytes": [item.size_bytes for item in source_ranges],
                              "bytes": sum(item.size_bytes for item in source_ranges)}
        save_json(args.output / "report.json", report)
    finally:
        cleanup = runtime.close()
        report["cleanup_errors"] = cleanup
        require(not cleanup, "; ".join(cleanup))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("q1", "q4", "c4", "c16"), required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    mode = os.environ.get("OSCAR_OFFLOAD_SIMULATOR_MODE", "")
    backend = SIMULATOR_MODES.get(mode, (None, None, "unconfigured_simulator"))[2]
    report = {"schema": 1, "status": "running", "family": args.family,
              "backend": backend, "simulation_mode": mode, "soc": "ascend910b4", "checks": {},
              "real_npu": "not_run", "performance": "not_measured", "graph": "not_run",
              "memcache_transport": "not_run", "model_quality": "not_run", "final_bf16_inverse": "not_run"}
    save_json(args.output / "report.json", report)
    try:
        execute(args, report)
        report["status"] = "passed"
        print("OFFLOAD_SIM_PASSED", args.family, flush=True)
        return 0
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
        return 1
    finally:
        save_json(args.output / "report.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
