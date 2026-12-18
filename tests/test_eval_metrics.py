"""eval/metrics.py on small hand-made subtitle files."""
import pytest

from app import subtitles
from app.subtitles import Cue, build_default_cues, to_srt
from eval import metrics
from eval.metrics import measure, parse_srt


def srt(*cues):
    """An SRT text from (start, end, text) tuples."""
    return to_srt([Cue(s, e, t) for s, e, t in cues])


# ---------- reading SRT ----------

def test_parse_srt_reads_times_and_multiline_text():
    text = "﻿1\r\n00:00:01,000 --> 00:00:02,500\r\nHello\r\nthere\r\n\r\n2\r\n00:01:00,250 --> 00:01:01,000\r\nBye\r\n"
    cues = parse_srt(text)
    assert cues == [Cue(1.0, 2.5, "Hello\nthere"), Cue(60.25, 61.0, "Bye")]


def test_parse_srt_reads_what_the_app_writes():
    original = [Cue(0.0, 1.2, "One line"), Cue(1.2, 3.0, "First line\nsecond line")]
    assert parse_srt(to_srt(original)) == original


def test_parse_srt_skips_blocks_without_times():
    assert parse_srt("garbage\n\n1\n00:00:00,000 --> 00:00:01,000\nOk\n") == [Cue(0.0, 1.0, "Ok")]


# ---------- limits come from the app ----------

def test_limits_are_the_app_constants():
    assert metrics.LIMITS["default"]["chars"] == subtitles.MAX_LINE_CHARS
    assert metrics.LIMITS["default"]["duration"] == subtitles.MAX_CUE_DURATION_S
    assert metrics.LIMITS["vertical"]["chars"] == subtitles.VERT_MAX_CHARS_PER_LINE
    assert metrics.LIMITS["vertical"]["duration"] == subtitles.VERT_MAX_DURATION_S
    assert metrics.LIMITS["default"]["lines"] == 2
    assert metrics.LIMITS["vertical"]["lines"] == 1
    assert metrics.MAX_CPS == 17


# ---------- counts and shares ----------

def test_empty_file_has_no_shares():
    m = measure([])
    assert m["cues"] == 0
    assert m["over_line_limit"] is None and m["over_cps"] is None and m["over_duration"] is None


def test_line_limits_default_style():
    ok = "a" * 42 + "\n" + "b" * 42
    too_long = "a" * 43
    three_lines = "a\nb\nc"
    cues = [Cue(0, 6, ok), Cue(10, 13, too_long), Cue(20, 21, three_lines), Cue(30, 31, "fine")]
    m = measure(cues)
    assert m["cues"] == 4
    assert m["over_line_limit"] == 0.5


def test_line_limits_vertical_style():
    cues = [Cue(0, 3, "a" * 38), Cue(5, 8, "a" * 39), Cue(10, 11, "two\nlines")]
    m = measure(cues, style="vertical")
    assert m["over_line_limit"] == pytest.approx(2 / 3, abs=1e-4)


def test_characters_per_second():
    # 34 characters in 2 seconds is 17 per second: at the limit, not over it.
    at_limit = Cue(0.0, 2.0, "a" * 34)
    over = Cue(5.0, 7.0, "a" * 35)
    # A line break is not a character on screen.
    split = Cue(10.0, 12.0, "a" * 17 + "\n" + "b" * 17)
    m = measure([at_limit, over, split])
    assert m["over_cps"] == pytest.approx(1 / 3, abs=1e-4)


def test_zero_length_cue_counts_as_too_fast():
    assert measure([Cue(1.0, 1.0, "hi")])["over_cps"] == 1.0


def test_duration_limits_survive_millisecond_rounding():
    default = parse_srt(srt((0.0, 7.0, "a"), (10.0, 17.001, "b")))
    assert measure(default)["over_duration"] == 0.5
    vertical = parse_srt(srt((0.0, 2.2, "a"), (5.0, 7.3, "b")))
    assert measure(vertical, style="vertical")["over_duration"] == 0.5


def test_unknown_style_is_refused():
    with pytest.raises(ValueError):
        measure([], style="square")


# ---------- start offsets against a reference ----------

def test_start_offsets_against_a_reference():
    ours = [Cue(0.9, 2.0, "Hello there."), Cue(3.0, 4.0, "Bye.")]
    ref = [Cue(1.0, 2.0, "Hello there."), Cue(3.2, 4.0, "Bye.")]
    m = measure(ours, reference=ref)
    assert m["reference_cues"] == 2
    assert m["matched"] == 2
    assert m["start_offset_ms_mean"] == pytest.approx(150.0)
    assert m["start_offset_ms_median"] == pytest.approx(150.0)
    assert m["start_offset_ms_signed_mean"] == pytest.approx(-150.0)   # ours start early


def test_median_differs_from_mean():
    ours = [Cue(0.0, 1.0, "a"), Cue(2.0, 3.0, "b"), Cue(4.0, 5.0, "c")]
    ref = [Cue(0.1, 1.0, "a"), Cue(2.1, 3.0, "b"), Cue(4.7, 5.0, "c")]
    m = measure(ours, reference=ref)
    assert m["start_offset_ms_median"] == pytest.approx(100.0)
    assert m["start_offset_ms_mean"] == pytest.approx(300.0)


def test_reference_cue_takes_the_cue_it_overlaps_most():
    ours = [Cue(0.0, 1.05, "first"), Cue(1.05, 3.0, "second")]
    ref = [Cue(1.0, 3.0, "second")]
    m = measure(ours, reference=ref)
    assert m["matched"] == 1
    assert m["start_offset_ms_mean"] == pytest.approx(50.0)


def test_reference_cue_with_no_overlap_is_unmatched():
    ours = [Cue(0.0, 1.0, "a")]
    ref = [Cue(0.2, 1.0, "a"), Cue(5.0, 6.0, "missing")]
    m = measure(ours, reference=ref)
    assert m["reference_cues"] == 2
    assert m["matched"] == 1
    assert m["start_offset_ms_mean"] == pytest.approx(200.0)


def test_no_reference_means_no_offset_fields():
    assert "start_offset_ms_mean" not in measure([Cue(0, 1, "a")])


# ---------- the app's own cue list ----------

def test_measure_takes_the_app_cue_list():
    words = [{"text": f" word{i}", "start": i * 0.3, "end": i * 0.3 + 0.25} for i in range(40)]
    segment = {"text": "".join(w["text"] for w in words), "start": 0.0, "end": 12.0, "words": words}
    cues = build_default_cues([segment])
    m = measure(cues)
    assert m["cues"] == len(cues) > 1
    assert m["over_line_limit"] == 0.0
    assert m["over_duration"] == 0.0
