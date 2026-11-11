"""Standalone vLLM MTP analysis. Archive #177: observed counts are not timings."""
import argparse
import json
import re
from pathlib import Path


def analyze(path):
    samples, warnings = [], []
    for number, line in enumerate(Path(path).read_text(errors="replace").splitlines(), 1):
        if "SpecDecoding metrics:" not in line:
            continue
        counts = re.search(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens", line)
        if not counts:
            warnings.append({"line": number, "reason": "missing counters"})
            continue
        accepted, drafted = map(int, counts.groups())
        if accepted > drafted:
            warnings.append({"line": number, "reason": "invalid counters"})
            continue
        samples.append({"line": number, "accepted": accepted, "drafted": drafted,
                        "source": line})
    a = sum(x["accepted"] for x in samples)
    d = sum(x["drafted"] for x in samples)
    return {"source": str(path), "accepted": a, "drafted": d,
            "acceptance": a / d if d else None, "samples": samples,
            "warnings": warnings,
            "scope": "logged intervals only; exact draft-event counts unavailable"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "baseline", "candidate", "output"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    if bool(args.log) == bool(args.baseline or args.candidate) or (not args.log and not (args.baseline and args.candidate)):
        parser.error("use --log or both --baseline and --candidate")
    result = {"log": analyze(args.log)} if args.log else {
        "baseline": analyze(args.baseline), "candidate": analyze(args.candidate)}
    if not args.log:
        b, c = result["baseline"]["acceptance"], result["candidate"]["acceptance"]
        result["acceptance_change_percentage_points"] = 100 * (c-b) if b is not None and c is not None else None
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: {a:b for a,b in v.items() if a != "samples"}
                      if isinstance(v, dict) else v for k,v in result.items()}, indent=2))


if __name__ == "__main__":
    main()
