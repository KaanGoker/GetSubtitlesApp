"""eval/report.py: tables from result files, written between markers."""
import pytest

from eval import report


def lang_summary(wer=0.1, rtf=0.05):
    starts = {"n": 9, "median_ms": -120.0, "p90_abs_ms": 400.0, "early_100_share": 0.5, "no_start": 1}
    aligned = {"n": 9, "median_ms": -30.0, "p90_abs_ms": 200.0, "early_100_share": 0.1, "no_start": 1}
    lines = {"cues": 20, "over_line_limit": 0.0, "over_cps": 0.25, "over_duration": 0.05}
    return {"utterances": 10, "text": {"wer": wer, "cer": wer / 2}, "start_raw_clear": starts,
            "start_aligned_clear": aligned, "lines": {"default": lines, "vertical": lines},
            "words_in_silence": ["Thanks"], "audio_s": 120.0, "wall_s": 6.0, "align_s": 0.6, "rtf": rtf,
            "gpu_memory_above_baseline_mib": 900}


def run(model, device="cuda"):
    return {"model": model, "device": device, "devices_used": [device], "compute_type": "float16",
            "languages": {"nl": lang_summary(), "en": lang_summary(wer=0.05)},
            "utterances": {"en": [{"file": "a.wav", "hyp": "Hello 12 there", "words": 3, "sub": 1, "del": 0,
                                   "ins": 0, "offset_aligned_ms": 700.0},
                                  {"file": "a.wav", "hyp": "there", "words": 3, "sub": 0, "del": 2, "ins": 0,
                                   "offset_aligned_ms": 1500.0}],
                           "nl": [{"file": "b.wav", "hyp": "", "words": 2, "sub": 0, "del": 2, "ins": 0,
                                   "offset_aligned_ms": None}]}}


MANIFEST = {"languages": {"en": {"utterances": [{"file": "a.wav", "text": "Hello twelve there."}]},
                          "nl": {"utterances": [{"file": "b.wav", "text": "Goede morgen."}]}}}


def test_main_table_orders_models_and_languages_and_formats_numbers():
    table = report.fleurs_table([run("turbo"), run("fast")])
    rows = table.splitlines()[2:]
    assert [r.split(" | ")[0:2] for r in rows] == [["| fast", "en"], ["| fast", "nl"],
                                                   ["| turbo", "en"], ["| turbo", "nl"]]
    assert "| 5.0% | 2.5% | -120 / -30 | 400 / 200 | 50.0% / 10.0% | 1 |" in rows[0]
    assert rows[0].endswith("| 0.050 | 900 |")


def test_readme_table_leaves_out_cpu_runs():
    table = report.readme_table([run("fast"), run("fast", device="cpu")])
    assert "(CPU)" not in table
    assert len(table.splitlines()) == 4


def test_speed_table_pools_languages():
    row = report.speed_table([run("fast")]).splitlines()[2]
    assert "| 4.0 | 0.050 | 10.0% | 900 |" in row


def test_error_counts_find_numbers_drops_and_far_starts():
    c = report.error_counts(run("fast"), MANIFEST)
    assert c["en"]["edits"] == 3 and c["en"]["number_edits"] == 1
    assert c["en"]["late_or_early_500"] == 2
    assert c["nl"]["dropped"] == 1 and c["nl"]["edits"] == 2
    assert c["en"]["words_in_silence"] == 1
    assert c["en"]["silence_not_in_any_ref"] == 1        # "Thanks" is in no reference
    assert c["en"]["opening_dropped"] == 0 and c["en"]["first_words_moved_back"] == 1


def test_worst_gives_the_reference_text():
    assert report.worst(run("fast"), MANIFEST, "nl", n=1)[0]["ref"] == "Goede morgen."


def test_replace_block_keeps_the_markers_and_the_rest():
    text = "intro\n<!-- eval:main -->\nold\n<!-- /eval:main -->\nend\n"
    assert report.replace_block(text, "main", "new\n") == "intro\n<!-- eval:main -->\nnew\n<!-- /eval:main -->\nend\n"
    with pytest.raises(ValueError):
        report.replace_block(text, "other", "x")


def test_write_updates_only_files_with_markers(tmp_path):
    a = tmp_path / "a.md"
    a.write_text("<!-- eval:readme -->\n<!-- /eval:readme -->\n", encoding="utf-8")
    b = tmp_path / "b.md"
    b.write_text("nothing here\n", encoding="utf-8")
    report.write([a, b], [run("fast")], None, MANIFEST)
    assert "| fast | en | 5.0% |" in a.read_text(encoding="utf-8")
    assert b.read_text(encoding="utf-8") == "nothing here\n"


def test_onset_table():
    side = {"median_ms": 0.0, "p90_abs_ms": 10.0, "over_100ms": 0}
    check = {"en": {"utterances": 60, "clear": 49, "rise_10db": side, "rise_20db": side,
                    "silero": {"median_ms": 30.0, "p90_abs_ms": 162.0, "over_100ms": 8},
                    "speaking_rate_cps_median": 16.2, "speaking_rate_over_17_share": 0.35}}
    row = report.onset_table(check).splitlines()[2]
    assert row == "| en | 49 / 60 | 0, 10 | 0, 10 | 30, 162, 8 | 16.2 | 35.0% |"


def test_a_late_first_cue_with_many_words_left_out_is_a_missing_opening():
    r = {"languages": {"en": {"words_in_silence": []}},
         "utterances": {"en": [{"file": "a.wav", "hyp": "there", "words": 5, "sub": 0, "del": 4, "ins": 0,
                                "offset_aligned_ms": 1500.0}]}}
    manifest = {"languages": {"en": {"utterances": [{"file": "a.wav", "text": "One two three four there."}]}}}
    c = report.error_counts(r, manifest)["en"]
    assert c["opening_dropped"] == 1 and c["first_words_moved_back"] == 0
