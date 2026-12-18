"""eval/run_eval.py: the fast mode on SRT files, the full mode with the fake model."""
import json
from pathlib import Path

from app.engine import Engine
from app.subtitles import Cue, to_srt
from eval import run_eval
from tests.fakes import FakeWhisper

ROOT = Path(__file__).resolve().parent.parent


def write_srt(path, *cues):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_srt([Cue(s, e, t) for s, e, t in cues]), encoding="utf-8")
    return path


def test_fast_mode_writes_json_and_markdown(tmp_path):
    a = write_srt(tmp_path / "ours" / "talk.srt", (0.9, 2.0, "Hello there."), (3.0, 4.0, "Bye."))
    b = write_srt(tmp_path / "ours" / "other.srt", (0.0, 1.0, "No reference for this one."))
    write_srt(tmp_path / "ref" / "talk.srt", (1.0, 2.0, "Hello there."), (3.2, 4.0, "Bye."))
    out_json, out_md = tmp_path / "report.json", tmp_path / "report.md"

    code = run_eval.main(["fast", str(a), str(b), "--ref-dir", str(tmp_path / "ref"),
                          "--json", str(out_json), "--md", str(out_md)])

    assert code == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "fast"
    rows = {r["name"]: r for r in report["rows"]}
    assert rows["talk"]["cues"] == 2
    assert rows["talk"]["start_offset_ms_mean"] == 150.0
    assert "start_offset_ms_mean" not in rows["other"]
    table = out_md.read_text(encoding="utf-8")
    assert table.splitlines()[0].startswith("| file |")
    assert "| talk |" in table and "| other |" in table
    assert "150.0" in table


def test_fast_mode_vertical_style(tmp_path):
    a = write_srt(tmp_path / "reel.srt", (0.0, 3.0, "a" * 39))
    report = run_eval.fast([a], style="vertical")
    assert report["rows"][0]["over_line_limit"] == 1.0
    assert report["rows"][0]["over_duration"] == 1.0


def test_markdown_shows_shares_as_percent_and_missing_as_dash():
    report = {"mode": "fast", "rows": [{"name": "x", "variant": "file", "cues": 4, "over_line_limit": 0.25,
                                        "over_cps": None, "over_duration": 0.0}]}
    row = run_eval.to_markdown(report).splitlines()[2]
    assert "25.0%" in row and "0.0%" in row and "| - |" in row


def test_the_checked_in_sample_runs(tmp_path):
    samples = ROOT / "eval" / "samples"
    srts = sorted((samples / "app").glob("*.srt"))
    assert srts
    report = run_eval.fast(srts, ref_dir=samples / "reference")
    assert all(r["cues"] > 0 for r in report["rows"])
    assert all(r["start_offset_ms_mean"] is not None for r in report["rows"])


def test_full_mode_with_and_without_onset_correction(tmp_path, media):
    engine = Engine(model_factory=FakeWhisper, detect_device=lambda: "cpu",
                    models_dir=tmp_path / "models", download=lambda size, on_progress: size)
    write_srt(tmp_path / "ref" / "one track.srt", (0.1, 1.0, "Hello there."), (1.1, 2.0, "This is a test."))

    report = run_eval.full([media["one"]], ref_dir=tmp_path / "ref", model="fast", engine=engine)

    assert report["mode"] == "full"
    assert report["model"] == "fast"
    assert [r["variant"] for r in report["rows"]] == ["whisper", "onset correction"]
    for row in report["rows"]:
        assert row["name"] == "one track"
        assert row["cues"] == 2
        assert row["audio_s"] > 0
        assert row["wall_s"] >= 0
        assert row["rtf"] == round(row["wall_s"] / row["audio_s"], 4)
        assert row["start_offset_ms_mean"] == 100.0
    # one warm-up on silence (loads the model), then one transcription of the clip
    assert len(FakeWhisper.calls) == 2
    assert all(c["word_timestamps"] and c["vad_filter"] for c in FakeWhisper.calls)


def test_full_mode_can_write_the_cues(tmp_path, media):
    engine = Engine(model_factory=FakeWhisper, detect_device=lambda: "cpu",
                    models_dir=tmp_path / "models", download=lambda size, on_progress: size)
    run_eval.full([media["one"]], model="fast", engine=engine, srt_dir=tmp_path / "srt")
    text = (tmp_path / "srt" / "one track.srt").read_text(encoding="utf-8")
    assert "Hello there." in text and "-->" in text
