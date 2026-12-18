"""The .ass writer: styles for wide and vertical video, sized to the picture."""
import re
import struct

from app.ass import FONT_FAMILY, FONT_FILE, to_ass
from app.subtitles import Cue


def header(text, key):
    return re.search(rf"^{key}: (.+)$", text, re.M).group(1)


def style(text):
    """The Default style line as a dict of its fields."""
    names = [n.strip() for n in re.search(r"^\[V4\+ Styles\]\nFormat: (.+)$", text, re.M).group(1).split(",")]
    values = re.search(r"^Style: (.+)$", text, re.M).group(1).split(",")
    return dict(zip(names, values))


def dialogues(text):
    return [line.split(",", 9) for line in text.splitlines() if line.startswith("Dialogue: ")]


def font_family_names(path):
    """The family names (name ID 1) inside a TrueType file."""
    data = path.read_bytes()
    count = struct.unpack(">H", data[4:6])[0]
    tables = {data[12 + 16 * i:16 + 16 * i]: struct.unpack(">II", data[20 + 16 * i:28 + 16 * i])
              for i in range(count)}
    offset, _ = tables[b"name"]
    _, records, strings = struct.unpack(">HHH", data[offset:offset + 6])
    names = set()
    for i in range(records):
        pid, _, _, nid, length, start = struct.unpack(">HHHHHH", data[offset + 6 + 12 * i:offset + 18 + 12 * i])
        raw = data[offset + strings + start:offset + strings + start + length]
        if nid == 1:
            names.add(raw.decode("utf-16-be" if pid in (0, 3) else "latin-1"))
    return names


CUES = [Cue(0.0, 1.5, "Hello there."), Cue(1.5, 3.25, "Two lines\nof text.")]


def test_a_wide_video_gets_its_own_size_and_two_lines_at_the_bottom():
    text = to_ass(CUES, "default", (1280, 720))
    assert header(text, "PlayResX") == "1280" and header(text, "PlayResY") == "720"
    s = style(text)
    assert s["Alignment"] == "2"                                 # bottom centre
    assert int(s["MarginV"]) < 720 * 0.1
    assert 30 <= int(s["Fontsize"]) <= 45                        # about 5.5% of the height


def test_vertical_style_sits_in_the_lower_centre_above_the_app_buttons():
    text = to_ass(CUES, "vertical", (1080, 1920))
    assert header(text, "PlayResX") == "1080" and header(text, "PlayResY") == "1920"
    s = style(text)
    assert s["Alignment"] == "2"
    assert 1920 * 0.15 <= int(s["MarginV"]) <= 1920 * 0.3
    # one line of 38 characters fits the width
    assert int(s["Fontsize"]) * 0.52 * 38 <= 1080 - int(s["MarginL"]) - int(s["MarginR"])


def test_without_a_known_size_the_style_picks_its_usual_frame():
    assert header(to_ass(CUES, "default"), "PlayResX") == "1920"
    assert header(to_ass(CUES, "default"), "PlayResY") == "1080"
    assert header(to_ass(CUES, "vertical"), "PlayResX") == "1080"
    assert header(to_ass(CUES, "vertical"), "PlayResY") == "1920"


def test_the_font_named_in_the_style_is_the_bundled_file():
    s = style(to_ass(CUES))
    assert s["Fontname"] == FONT_FAMILY
    assert FONT_FILE.is_file()
    assert FONT_FAMILY in font_family_names(FONT_FILE)


def test_the_look_matches_the_page_preview_white_text_on_a_dark_box():
    s = style(to_ass(CUES))
    assert s["PrimaryColour"] == "&H00FFFFFF"
    assert s["BorderStyle"] == "3"                               # an opaque box behind the text
    assert s["OutlineColour"].endswith("000000")


def test_dialogue_lines_carry_times_in_centiseconds_and_line_breaks():
    lines = dialogues(to_ass(CUES))
    assert [(d[1], d[2]) for d in lines] == [("0:00:00.00", "0:00:01.50"), ("0:00:01.50", "0:00:03.25")]
    assert lines[1][9] == "Two lines\\Nof text."
    assert lines[0][3] == "Default"


def test_long_times_and_rounding():
    lines = dialogues(to_ass([Cue(3725.996, 3726.5, "x")]))
    assert (lines[0][1], lines[0][2]) == ("1:02:06.00", "1:02:06.50")


def test_text_that_looks_like_an_override_tag_is_shown_as_it_is():
    line = dialogues(to_ass([Cue(0, 1, r"a {\b1} b \N c")]))[0][9]
    assert "{\\b1}" not in line
    assert "\\{" in line and "\\}" in line
    assert "\\N c" not in line            # a typed backslash N is not a line break


def test_empty_cues_are_dropped_and_overlaps_cut_like_the_srt():
    lines = dialogues(to_ass([Cue(0, 2, "first"), Cue(1, 3, "second"), Cue(4, 5, "  ")]))
    assert [(d[1], d[2], d[9]) for d in lines] == [("0:00:00.00", "0:00:01.00", "first"),
                                                   ("0:00:01.00", "0:00:03.00", "second")]


def test_unicode_text_survives():
    assert dialogues(to_ass([Cue(0, 1, "Günaydın, İstanbul")]))[0][9] == "Günaydın, İstanbul"
