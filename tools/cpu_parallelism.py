# Archive #84/#166: size worker-local startup pools without changing OMP or
# the parent's serving/fork defaults. #85: build jobs do not alter artifacts.
"""Host CPU capacity for the direct install/serve entry point (stdlib only)."""
import os
from pathlib import Path


def available_cpus():
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    # cgroup v2: check the visible root and the process's group and ancestors.
    root = Path("/sys/fs/cgroup")
    groups = {root}
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                relative = Path(line[3:].lstrip("/"))
                if ".." not in relative.parts:
                    group = root / relative
                    groups.update([group, *(p for p in group.parents if p.is_relative_to(root))])
    except OSError:
        pass  # Non-Linux hosts still have cpu_count/affinity.
    for group in groups:
        try:
            quota, period = (group / "cpu.max").read_text().split()
            if quota != "max":
                count = min(count, max(1, int(quota) // int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            continue
    # Conventional cgroup v1 mount (v2 hosts do not have these files).
    try:
        quota = int((root / "cpu/cpu.cfs_quota_us").read_text())
        period = int((root / "cpu/cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            count = min(count, max(1, quota // period))
    except (OSError, ValueError):
        pass
    return max(1, count)


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise ValueError("must be a positive integer")
    return value


def launch_policy(config, build_jobs=None, cpu_threads=None):
    cpus = available_cpus()
    workers = positive_int(config["tensor_parallel_size"]) * positive_int(config["data_parallel_size"])
    # Respect an explicit OMP choice unless the startup-only CLI overrides it.
    startup = (cpu_threads if cpu_threads is not None else
               positive_int(os.environ["OMP_NUM_THREADS"]) if "OMP_NUM_THREADS" in os.environ else
               max(1, cpus // workers))
    return {"available_cpus": cpus, "build_jobs": build_jobs or cpus,
            "startup_threads_per_worker": startup,
            "serving_threads": "restore worker's original PyTorch setting"}
