"""Summarize host phase observations; durations overlap and must not be summed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    values = defaultdict(list)
    malformed = 0
    for path in sorted(args.directory.glob("flight-*.jsonl*")):
        if "captures" in path.name:
            continue
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    malformed += 1
                    continue
                if row.get("event") == "offload_phase":
                    values[(row.get("rank"), row["phase"])].append(row["host_elapsed_s"] * 1000)
    print("Host milliseconds, separated by rank; phases overlap, not device timings.")
    for (rank, name), samples in sorted(values.items(), key=lambda item: str(item[0])):
        samples.sort()
        pct = lambda p: samples[min(len(samples)-1, int((len(samples)-1)*p))]
        print(json.dumps(dict(rank=rank, phase=name, count=len(samples),
                              mean_ms=sum(samples)/len(samples), p50_ms=pct(.5),
                              p95_ms=pct(.95), p99_ms=pct(.99), max_ms=samples[-1])))
    print(f"Malformed lines: {malformed}; retained logs may be truncated by rotation.")


if __name__ == "__main__":
    main()
