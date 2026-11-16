import csv
import io
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import analyze_longbench_results as analysis


def round_log(index, accuracy):
    return (
        f"[2026-11-05 23:59:00,000] Current exp folder: outputs/{index}\n"
        "[2026-11-05 23:59:05,000] Start warmup, run with concurrency: 32\n"
        "[2026-11-05 23:59:15,250] Warmup finished Total Count: 1\n"
        "[2026-11-05 23:59:16,000] Debug mode, run with concurrency: 32\n"
        "[2026-11-06 00:00:16,500] Api infer task time elapsed: 71.50s\n"
        f"Task model/LongBenchv2: {{'accuracy': {accuracy}, 'accuracy_easy': 75.123456789}}\n"
        f"LongBenchv2 324293 accuracy gen {accuracy:.2f}\n"
        f"| LongBenchv2 | 324293 | accuracy | gen | {accuracy:.2f} |\n"
        f"[2026-11-06 00:00:20,000] write summary to /workspace/outputs/{index}/summary/s.txt\n"
    )


def test_csv_statistics_ties_and_times(tmp_path, capsys):
    log = tmp_path / "benchmark.log"
    log.write_text("".join(round_log(i, a) for i, a in enumerate([10, 20, 40, 40])))
    assert analysis.main([str(log)]) == 0
    output = capsys.readouterr().out
    assert "Highest round 3:" in output and "Highest round 4:" in output
    assert "Lowest round 1:" in output and "Round count: 4" in output
    with log.with_name("benchmark-rounds.csv").open() as stream:
        rounds = list(csv.DictReader(stream))
    assert len(rounds) == 4
    assert rounds[0]["accuracy_easy"] == "75.123456789"
    assert rounds[0]["output_dir"] == "/workspace/outputs/0"
    assert rounds[0]["warmup_seconds"] == "10.25"
    assert rounds[0]["testing_seconds"] == "60.5"
    assert rounds[0]["round_elapsed_seconds"] == "80.0"
    assert rounds[0]["api_infer_reported_seconds"] == "71.5"
    with log.with_name("benchmark-analysis.csv").open() as stream:
        stats = list(csv.DictReader(stream))
    assert float(stats[0]["mean_acc"]) == 27.5
    assert float(stats[0]["median_acc"]) == 30
    assert float(stats[0]["mean_acc_without_highest_lowest"]) == 30
    assert stats[0]["highest_rounds"] == "[3, 4]"
    assert stats[0]["trimmed_out_rounds"] == "[1, 4]"
    assert float(stats[0]["mean_acc_without_lowest_highest_10pct"]) == 27.5
    assert stats[0]["trimmed_10pct_out_rounds"] == "[]"
    assert "Trim 10%/end" in output and "27.500000" in output
    assert stats[0]["top_10pct_mean_acc"] == ""
    assert stats[0]["bottom_10pct_scores"] == "[]"
    assert "Top 10%: 0 rounds" in output and "N/A" in output


@pytest.mark.parametrize("count", [1, 9, 10, 19, 20, 101])
def test_ten_percent_trim_uses_overall_ranking(count):
    rounds = [dict(scores={"accuracy": float(i), "accuracy_easy": float(i * i)})
              for i in range(count)]
    stats, _ = analysis.summarize(rounds)
    trim = count // 10
    retained = list(range(trim, count - trim))
    for row, values in zip(stats, (retained, [i * i for i in retained])):
        assert row["trim_10pct_count_per_tail"] == trim
        assert row["mean_acc_without_lowest_highest_10pct"] == pytest.approx(sum(values) / len(values))


def test_ten_percent_csv_records_tied_tail_rounds(tmp_path):
    log = tmp_path / "ties.log"
    log.write_text("".join(round_log(i, 50) for i in range(20)))
    assert analysis.main([str(log)]) == 0
    with log.with_name("ties-analysis.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["trimmed_10pct_out_rounds"] == "[1, 2, 19, 20]"
    assert rows[0]["trim_10pct_count_per_tail"] == "2"
    assert float(rows[0]["mean_acc_without_lowest_highest_10pct"]) == 50
    assert rows[0]["bottom_10pct_rounds"] == "[1, 2]"
    assert rows[0]["top_10pct_rounds"] == "[19, 20]"


def test_tail_scores_means_and_directories(tmp_path, capsys):
    log = tmp_path / "tails.log"
    log.write_text("".join(round_log(i, 19 - i) for i in range(20)))
    assert analysis.main([str(log)]) == 0
    output = capsys.readouterr().out
    assert "Bottom 10%: 2 rounds" in output
    assert "Top 10%: 2 rounds" in output
    assert "0.500000" in output
    assert "18.500000" in output
    with log.with_name("tails-analysis.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["bottom_10pct_scores"] == "[0, 1]"
    assert rows[0]["top_10pct_scores"] == "[18, 19]"
    assert rows[0]["top_10pct_rounds"] == "[2, 1]"
    assert rows[0]["top_10pct_output_dirs"] == '["/workspace/outputs/1", "/workspace/outputs/0"]'
    assert float(rows[0]["top_10pct_mean_acc"]) == 18.5
    assert float(rows[1]["bottom_10pct_mean_acc"]) == pytest.approx(75.123456789)


def test_bash_entry_colors_and_csv_stability(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/analyze_longbench_results.sh"
    log = tmp_path / "benchmark with spaces.log"
    log.write_text(round_log(1, 40))
    env = dict(os.environ, OSCAR_PYTHON=sys.executable, NO_COLOR="1")
    def run(*args):
        return subprocess.run(["bash", str(script), str(log), *args], cwd=tmp_path,
                              env=env, capture_output=True, text=True)
    plain = run()
    assert plain.returncode == 0, plain.stderr
    assert "\x1b[" not in plain.stdout
    assert "00:00:10.250" in plain.stdout and "00:01:00.500" in plain.stdout
    assert "Overall analysis (%)" in plain.stdout
    assert str(log.parent / "benchmark with spaces-analysis.csv") in plain.stdout
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.csv")}
    colored = run("--color", "always")
    assert colored.returncode == 0 and "\x1b[1;36m" in colored.stdout
    assert analysis.ANSI.sub(b"", colored.stdout.encode()).decode() == plain.stdout
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob("*.csv")}
    never = run("--color", "never")
    assert never.returncode == 0 and "\x1b[" not in never.stdout
    assert run("--invalid-option").returncode != 0


def test_auto_color_obeys_terminal_and_environment(monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    assert analysis.color_enabled("auto")
    monkeypatch.setenv("TERM", "dumb")
    assert not analysis.color_enabled("auto")
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "")
    assert not analysis.color_enabled("auto")


@pytest.mark.parametrize("count", [1, 2])
def test_small_sample_missing_times_and_incomplete_round(tmp_path, count):
    path = tmp_path / "a.log"
    path.write_text("".join(f"Current exp folder: r{i}\nTask m/LongBenchv2: {{'accuracy': 0}}\n"
                            for i in range(count)) + "Current exp folder: unfinished\n")
    warnings = []
    rounds = analysis.parse_log(path, warnings.append)
    stats, _ = analysis.summarize(rounds)
    assert stats[0]["mean_acc_without_highest_lowest"] is None
    assert rounds[0]["warmup_seconds"] is None
    assert len(warnings) == 1 and "unfinished" in warnings[0]


@pytest.mark.parametrize("body,match", [
    ("Task m/LongBenchv2: {'accuracy': 20}\n", "missing Current"),
    ("Current exp folder: r\nTask m/LongBenchv2: {'accuracy'}\n", "expected score dictionary"),
    ("Current exp folder: r\nTask m/LongBenchv2: {'accuracy': True}\n", "finite percentages"),
    ("Current exp folder: r\nTask m/LongBenchv2: {'accuracy': 101}\n", "finite percentages"),
    (round_log(1, 20) + round_log(1, 30), "repeated output"),
    (round_log(1, 20).replace("/workspace/outputs/1/", "/workspace/outputs/2/"), "mismatch"),
    ("Current exp folder: r\nTask m/LongBenchv2: {'accuracy': 10}\n"
     "Task m/LongBenchv2: {'accuracy': 20}\n", "conflicting"),
])
def test_invalid_evidence_fails(tmp_path, body, match):
    path = tmp_path / "a.log"
    path.write_text(body)
    with pytest.raises(ValueError, match=match):
        analysis.parse_log(path, lambda _: None)


def test_bounded_reads_and_ansi():
    class BoundedStream(io.BytesIO):
        def readline(self, size=-1):
            assert 0 < size <= analysis.LINE_LIMIT + 1
            return super().readline(size)

    noise = b"x" * (analysis.LINE_LIMIT * 5) + b"\n"
    stream = BoundedStream(noise + b"\x1b[32mCurrent exp folder: r\x1b[0m\n")
    assert list(analysis.relevant_lines(stream)) == [(2, "Current exp folder: r")]
    with pytest.raises(ValueError, match="exceeds"):
        list(analysis.relevant_lines(BoundedStream(b"Current exp folder: " + noise)))


FAILED_ROUND = (
    "[2026-11-13 09:27:23,603] [ais_bench] [INFO] Current exp folder: outputs/default/20261113_092706\n"
    "[2026-11-13 09:34:03,093] [ais_bench] [INFO] Warmup finished Total Count: 1 Success Count: 0 Failed Count: 1\n"
    "[2026-11-13 09:40:17,387] [ais_bench] [WARNING] Task vllm-api-stream-chat/LongBenchv2: No predictions found.\n"
)


def test_failed_round_excluded_and_later_scores_preserved(tmp_path, capsys):
    path = tmp_path / "mixed.log"
    path.write_text(FAILED_ROUND + round_log(1, 40) + FAILED_ROUND)
    assert analysis.main([str(path)]) == 0
    captured = capsys.readouterr()
    assert captured.err.count("No predictions found (failed round)") == 2
    with path.with_name("mixed-rounds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["accuracy"] == "40"
    assert rows[0]["output_dir"] == "/workspace/outputs/1"


def test_failed_only_log_has_no_statistics(tmp_path, capsys):
    path = tmp_path / "failed.log"
    path.write_text(FAILED_ROUND)
    assert analysis.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert "No predictions found (failed round)" in captured.err
    assert "no full-precision LongBenchv2 rounds found" in captured.err
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.parametrize("score_first", [False, True])
def test_no_predictions_cannot_hide_conflicting_scores(tmp_path, score_first):
    header, warning = FAILED_ROUND.split("[2026-11-13 09:40:17,387]", 1)
    score = "Task m/LongBenchv2: {'accuracy': 20}\n"
    path = tmp_path / "conflict.log"
    path.write_text(header + (score + warning if score_first else warning + score))
    with pytest.raises(ValueError, match="conflicting"):
        analysis.parse_log(path, lambda _: None)


def test_real_six_round_fixture():
    path = Path(__file__).resolve().parents[1] / "logs/bf16_acc_baseline_pc_output4k_20261105.log"
    if not path.exists():
        pytest.skip("local raw example unavailable")
    rounds = analysis.parse_log(path, lambda _: None)
    stats, _ = analysis.summarize(rounds)
    assert len(rounds) == 6
    assert stats[0]["mean_acc"] == pytest.approx(62.46719160104987)
    assert rounds[0]["warmup_seconds"] == pytest.approx(55.952)
    assert rounds[0]["testing_seconds"] == pytest.approx(1655.583)
