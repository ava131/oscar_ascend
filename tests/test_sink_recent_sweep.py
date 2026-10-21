"""Archive #94/#95/#125/#148: configuration reaches existing candidate launch.
Paper Table 5 supplies pairs; no NPU or performance assertion is made here.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.sweep_sink_recent import ROOT, PAPER_PAIRS, generate, values


class SweepTests(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(values("0,32:128:32,64"), [0, 32, 64, 96, 128])
        for text in ("-1", "3:1", "0:4:0", "", "1:2:3:4"):
            with self.assertRaises(argparse.ArgumentTypeError):
                values(text)

    def test_manual_launch_plan_and_preserved_configuration(self):
        original = json.loads((ROOT / "configs/target.json").read_text())
        with tempfile.TemporaryDirectory(prefix="sweep space '") as temporary:
            output = Path(temporary) / "bundle"
            generate(original, output, PAPER_PAIRS)
            for sink, recent in PAPER_PAIRS:
                stem = f"sink-{sink}_recent-{recent}"
                config = json.loads((output / f"{stem}.json").read_text())
                self.assertEqual(config, dict(original, sink_tokens=sink, recent_tokens=recent))
                result = subprocess.run(["bash", str(output / f"{stem}.sh"), "--plan"],
                                        cwd="/tmp", text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                plan = json.loads(result.stdout[result.stdout.index("{"):])
                self.assertEqual(plan["variant"], "candidate")
                self.assertTrue(plan["optimizations"]["bf16_attention"])
                self.assertEqual(plan["target_devices"], original["devices"])
                self.assertEqual(plan["port"], original["port"])
            scores = output / "results.csv"
            scores.write_text("my manual results")
            with self.assertRaises(ValueError):
                generate(original, output, PAPER_PAIRS)
            self.assertEqual(scores.read_text(), "my manual results")

    def test_shipped_grid(self):
        folder = ROOT / "scripts/sink_recent_sweep"
        manifest = json.loads((folder / "manifest.json").read_text())
        pairs = {(r["sink"], r["recent"]) for r in manifest["runs"]}
        self.assertEqual(len(pairs), 17)
        self.assertTrue(set(PAPER_PAIRS) <= pairs)
        for row in manifest["runs"]:
            subprocess.run(["bash", "-n", str(folder / row["script"])], check=True)


if __name__ == "__main__":
    unittest.main()
