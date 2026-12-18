"""Reels captions: one to three words at a time, big, with the spoken word highlighted."""
import re
import struct

import pytest

from app.ass import REELS_FONT_FILE, to_ass
from app.reels import REELS_MAX_CHARS, REELS_MAX_WORDS, build_reels_cues
from app.subtitles import Cue, to_srt, to_vtt
from tests.test_ass import dialogues, font_family_names, header, style

EM = 1000 / 1336     # libass sizes the font by its full height; one em is 0.75 of the size


def w(text, start, end, probability=0.9):
    return {"text": text, "start": start, "end": end, "probability": probability}


def spoken(sentence, start=0.0, per_word=0.3, gap=0.0):
    out, t = [], start
    for token in sentence.split():
        out.append(w(" " + token, t, t + per_word))
        t += per_word + gap
    return out


# ---------- grouping ----------

def test_captions_hold_one_to_three_words_of_at_most_16_characters():
    words = spoken("so today I want to show you how the whole thing works from start to the end of it")
    cues = build_reels_cues(words)
    for c in cues:
        assert 1 <= len(c.words) <= REELS_MAX_WORDS == 3
        assert len(c.text) <= REELS_MAX_CHARS == 16
    assert " ".join(c.text for c in cues) == " ".join(t.strip() for t in (x["text"] for x in words))


def test_a_word_is_never_split_and_a_long_word_stands_alone():
    long_word = "Bundesverfassungsgericht"
    cues = build_reels_cues([w(" das", 0, 0.3), w(" " + long_word, 0.3, 1.5), w(" sagt", 1.5, 1.8)])
    assert [c.text for c in cues] == ["das", long_word, "sagt"]


def test_a_sentence_end_or_comma_closes_a_caption():
    cues = build_reels_cues(spoken("Yes. We can, really go"))
    assert [c.text for c in cues] == ["Yes.", "We can,", "really go"]


def test_a_pause_in_the_speech_closes_a_caption():
    words = [w(" one", 0, 0.3), w(" two", 0.3, 0.6), w(" three", 1.6, 1.9)]
    assert [c.text for c in build_reels_cues(words)] == ["one two", "three"]


def test_no_single_word_is_left_behind_when_two_and_two_fit():
    cues = build_reels_cues(spoken("This is a test."))
    assert [c.text for c in cues] == ["This is", "a test."]


def test_turkish_text_keeps_its_letters():
    cues = build_reels_cues(spoken("Günaydın İstanbul, şöyle çığlık"))
    assert [c.text for c in cues] == ["Günaydın", "İstanbul,", "şöyle çığlık"]


def test_japanese_tokens_get_no_spaces():
    words = [w("今日", 0, 0.3), w("は", 0.3, 0.5), w("いい", 0.5, 0.8)]
    assert [c.text for c in build_reels_cues(words)] == ["今日はいい"]


def test_captions_keep_their_words_and_times():
    words = spoken("hello big world", start=2.0)
    (cue,) = build_reels_cues(words)
    assert cue.start == 2.0 and cue.words == words
    assert cue.end == pytest.approx(2.9 + 0.4)       # the last word end, held a little


def test_a_caption_stays_until_the_next_one_when_the_gap_is_short():
    words = [w(" one.", 0, 0.3), w(" two.", 0.5, 0.8), w(" three.", 3.0, 3.3)]
    cues = build_reels_cues(words)
    assert cues[0].end == 0.5                       # filled up to the next caption
    assert cues[1].end == pytest.approx(1.2)        # held a little, then the screen is clear
    assert cues[2].end == pytest.approx(3.7)


def test_empty_words_give_no_captions():
    assert build_reels_cues([]) == []
    assert build_reels_cues([w(" ", 0, 1)]) == []


# ---------- .ass with the spoken word highlighted ----------

YELLOW = r"{\1c&H0AD6FF&}"
WHITE = r"{\1c&HFFFFFF&}"


def reels_cue(text, start, times):
    """A caption whose words start at the given times, each 0.2 s long."""
    tokens = text.split()
    return Cue(start, times[-1] + 0.3, text, [w(" " + t, s, s + 0.2) for t, s in zip(tokens, times)])


def test_each_word_gets_its_own_event_with_that_word_in_yellow():
    cue = reels_cue("one two three", 1.0, [1.0, 1.4, 1.8])
    events = dialogues(to_ass([cue], "reels", (1080, 1920)))
    assert [(e[1], e[2]) for e in events] == [("0:00:01.00", "0:00:01.40"), ("0:00:01.40", "0:00:01.80"),
                                              ("0:00:01.80", "0:00:02.10")]
    assert events[0][9] == f"{YELLOW}one{WHITE} two three"
    assert events[1][9] == f"one {YELLOW}two{WHITE} three"
    assert events[2][9] == f"one two {YELLOW}three{WHITE}"


def test_the_first_word_is_lit_from_the_start_of_the_caption():
    cue = reels_cue("late start", 0.5, [0.8, 1.1])
    events = dialogues(to_ass([cue], "reels"))
    assert events[0][1] == "0:00:00.50" and YELLOW + "late" in events[0][9]


def test_a_caption_without_words_is_shown_plain():
    events = dialogues(to_ass([Cue(0, 1, "no words here")], "reels"))
    assert len(events) == 1 and events[0][9] == "no words here"


def test_typed_tags_in_a_highlighted_caption_stay_text():
    cue = Cue(0, 1, r"a {\b1} b", [w(" a", 0, 0.5), w(" b", 0.5, 1)])
    for e in dialogues(to_ass([cue], "reels")):
        assert "{\\b1}" not in e[9] and "\\{" in e[9]


def test_overlapping_captions_are_cut_like_the_srt():
    a = reels_cue("one two", 0.0, [0.0, 0.5])
    b = reels_cue("three", 0.6, [0.6])
    events = dialogues(to_ass([a, b], "reels"))
    assert max(e[2] for e in events if "one" in e[9]) == "0:00:00.60"


def test_a_word_too_long_for_the_width_is_made_smaller():
    cue = reels_cue("Bundesverfassungsgerichtsurteil", 0, [0])
    text = dialogues(to_ass([cue], "reels", (1080, 1920)))[0][9]
    font = int(style(to_ass([cue], "reels", (1080, 1920)))["Fontsize"])
    size = int(re.search(r"\\fs(\d+)", text).group(1))
    assert size < font
    assert size * EM * 0.58 * len(cue.text) <= 1080 * 0.8 + 1


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (720, 1280)])
def test_reels_text_is_big_bold_with_a_thick_outline_and_fits_the_width(size):
    width, height = size
    text = to_ass([Cue(0, 1, "x")], "reels", size)
    assert header(text, "PlayResX") == str(width) and header(text, "PlayResY") == str(height)
    s = style(text)
    font = int(s["Fontsize"])
    assert font * EM >= 0.045 * height                    # letters of the old vertical line: about 2%
    assert font * EM * 0.58 * 16 <= width - int(s["MarginL"]) - int(s["MarginR"])
    assert s["Bold"] == "-1" and s["BorderStyle"] == "1"
    assert int(s["Outline"]) >= font * 0.1
    assert s["Alignment"] == "2"
    assert s["PrimaryColour"] == "&H00FFFFFF"


def test_tall_frames_keep_the_captions_above_the_app_buttons():
    s = style(to_ass([Cue(0, 1, "x")], "reels", (1080, 1920)))
    assert 1920 * 0.25 <= int(s["MarginV"]) <= 1920 * 0.35         # lower middle, clear of the caption bar
    assert int(s["MarginL"]) >= 1080 * 0.1 and int(s["MarginR"]) >= 1080 * 0.1   # clear of the side buttons


def test_without_a_known_size_reels_picks_a_tall_frame():
    text = to_ass([Cue(0, 1, "x")], "reels")
    assert header(text, "PlayResX") == "1080" and header(text, "PlayResY") == "1920"


def test_the_bold_font_file_carries_the_family_name_of_the_style():
    assert REELS_FONT_FILE.is_file()
    assert style(to_ass([Cue(0, 1, "x")], "reels"))["Fontname"] in font_family_names(REELS_FONT_FILE)


def test_the_bold_font_has_turkish_letters():
    """Read the format 4 table of cmap: the characters the font draws."""
    data = REELS_FONT_FILE.read_bytes()
    count = struct.unpack(">H", data[4:6])[0]
    tables = {data[12 + 16 * i:16 + 16 * i]: struct.unpack(">II", data[20 + 16 * i:28 + 16 * i]) for i in range(count)}
    offset, _ = tables[b"cmap"]
    n = struct.unpack(">H", data[offset + 2:offset + 4])[0]
    codes = set()
    for i in range(n):
        pid, eid, sub = struct.unpack(">HHI", data[offset + 4 + 8 * i:offset + 12 + 8 * i])
        at = offset + sub
        if struct.unpack(">H", data[at:at + 2])[0] == 4:
            segs = struct.unpack(">H", data[at + 6:at + 8])[0] // 2
            ends = struct.unpack(f">{segs}H", data[at + 14:at + 14 + 2 * segs])
            starts = struct.unpack(f">{segs}H", data[at + 16 + 2 * segs:at + 16 + 4 * segs])
            for s, e in zip(starts, ends):
                codes.update(range(s, e + 1))
    assert all(ord(ch) in codes for ch in "ğĞıİşŞçÇöÖüÜ")


def test_the_other_styles_are_unchanged_by_reels():
    s = style(to_ass([Cue(0, 1, "x")], "vertical", (1080, 1920)))
    assert s["BorderStyle"] == "3" and s["Fontsize"] == "49"


# ---------- plain files ----------

def test_srt_and_vtt_of_reels_captions_are_the_short_captions_without_tags():
    cues = build_reels_cues(spoken("This is a test."))
    srt, vtt = to_srt(cues), to_vtt(cues)
    assert "This is\n" in srt and "a test.\n" in srt and "{" not in srt
    assert "a test.\n" in vtt and "\\" not in vtt


def test_a_caption_with_too_many_words_or_letters_is_one_plain_event():
    """One event per word, each holding the whole text, grows with words times letters: a long
    caption (an edited file, not one the app made) gets no highlight."""
    many = " ".join(f"w{i}" for i in range(40))
    cue = Cue(0, 4, many, [w(f" w{i}", i * 0.1, i * 0.1 + 0.1) for i in range(40)])
    events = dialogues(to_ass([cue], "reels"))
    assert len(events) == 1 and "\\1c" not in events[0][9]
    long_text = "x" * 300 + " y"
    cue = Cue(0, 4, long_text, [w(" " + "x" * 300, 0, 2), w(" y", 2, 4)])
    events = dialogues(to_ass([cue], "reels"))
    assert len(events) == 1 and "\\1c" not in events[0][9]


def test_a_word_whisper_gives_in_pieces_stays_in_one_caption():
    """Whisper writes six-year-old as " six", "-year", "-old": the pieces without a space are one word."""
    words = spoken("words of a", start=0) + [w(" six", 0.9, 1.0), w("-year", 1.0, 1.1), w("-old", 1.1, 1.2),
                                              w(" boy.", 1.2, 1.5)]
    cues = build_reels_cues(words)
    assert [c.text for c in cues] == ["words of", "a six-year-old", "boy."]
    assert [x["text"] for x in cues[1].words] == [" a", " six", "-year", "-old"]     # each piece keeps its time


def test_a_piece_word_is_lit_piece_by_piece():
    cue = Cue(0, 1, "Mm-hmm.", [w(" Mm", 0, 0.5), w("-hmm.", 0.5, 1)])
    events = dialogues(to_ass([cue], "reels"))
    assert [e[9] for e in events] == [f"{YELLOW}Mm{WHITE}-hmm.", f"Mm{YELLOW}-hmm.{WHITE}"]
