"""Translated subtitles: cues joined into sentences, and a translated sentence put back on its time."""
import pytest

from app.retime import (
    PAUSE_BREAK_S,
    build_translated_cues,
    join_sentences,
    map_words,
    target_words,
)
from app.subtitles import MAX_CPS, MAX_CUE_DURATION_S, MAX_LINE_CHARS, VERT_MAX_CHARS_PER_LINE, Cue, cps


def spoken(sentence, start=0.0, per_word=0.4, gap=0.0):
    """Words the way Whisper returns them: a leading space on each word."""
    out, t = [], start
    for token in sentence.split():
        out.append({"text": " " + token, "start": t, "end": t + per_word, "probability": 0.9})
        t += per_word + gap
    return out


def cue_of(words):
    return Cue(words[0]["start"], words[-1]["end"], "".join(w["text"] for w in words).strip(), words)


# ---------- joining cues into sentences ----------

def test_a_sentence_spread_over_two_cues_is_joined():
    words = spoken("We went to the market and bought some bread.")
    cues = [cue_of(words[:5]), cue_of(words[5:])]
    sentences = join_sentences(cues)
    assert [s["text"] for s in sentences] == ["We went to the market and bought some bread."]
    assert sentences[0]["start"] == 0.0 and sentences[0]["end"] == pytest.approx(9 * 0.4)


def test_two_sentences_in_one_cue_are_split():
    words = spoken("Hello there. How are you?")
    sentences = join_sentences([cue_of(words)])
    assert [s["text"] for s in sentences] == ["Hello there.", "How are you?"]
    assert sentences[1]["start"] == pytest.approx(0.8)


def test_a_quote_after_the_full_stop_still_ends_the_sentence():
    words = spoken('He said "stop." Then he left.')
    assert [s["text"] for s in join_sentences([cue_of(words)])] == ['He said "stop."', "Then he left."]


def test_a_long_pause_ends_a_sentence_without_punctuation():
    words = spoken("so we waited", per_word=0.3) + spoken("and then it rained", start=0.9 + PAUSE_BREAK_S + 0.1)
    assert [s["text"] for s in join_sentences([cue_of(words)])] == ["so we waited", "and then it rained"]


def test_a_very_long_run_without_punctuation_is_cut():
    words = spoken(" ".join(["word"] * 150), per_word=0.2)
    sentences = join_sentences([cue_of(words)])
    assert len(sentences) > 1
    assert sum(len(s["words"]) for s in sentences) == 150


def test_edited_cues_without_words_get_words_spread_over_their_time():
    cues = [Cue(1.0, 3.0, "Fixed by hand,\nand longer now."), Cue(3.5, 5.0, "Second one.")]
    sentences = join_sentences(cues)
    assert [s["text"] for s in sentences] == ["Fixed by hand, and longer now.", "Second one."]
    first = sentences[0]["words"]
    assert first[0]["start"] == 1.0 and first[-1]["end"] == 3.0
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(first, first[1:]))


def test_words_that_no_longer_match_the_text_are_not_used():
    words = spoken("Hello there.")
    cue = Cue(0.0, 0.8, "Hi there.", words)          # the text was edited, the words were not
    assert join_sentences([cue])[0]["text"] == "Hi there."


def test_empty_cues_give_no_sentence():
    assert join_sentences([Cue(0, 1, "  ")]) == []


# ---------- putting a translation back on the time ----------

def test_target_words_keep_a_leading_space_like_whisper_words():
    assert target_words("Merhaba dünya.", no_spaces=False) == [" Merhaba", " dünya."]


def test_target_words_of_a_language_without_spaces_are_characters():
    assert target_words("你好。OK", no_spaces=True) == ["你", "好", "。", "OK"]


def test_mapped_words_cover_the_sentence_in_order():
    sentence = join_sentences([cue_of(spoken("One two three four."))])[0]
    words = map_words("Bir iki üç dört beş altı.", sentence)
    assert "".join(w["text"] for w in words).strip() == "Bir iki üç dört beş altı."
    assert words[0]["start"] == pytest.approx(0.0)
    assert words[-1]["end"] == pytest.approx(1.6)
    for a, b in zip(words, words[1:]):
        assert a["start"] < a["end"] <= b["start"] + 1e-9


def test_a_pause_in_the_speech_stays_a_pause_between_translated_words():
    words = spoken("We stopped", per_word=0.5) + spoken("then we went on", start=2.5, per_word=0.5)
    sentence = join_sentences([cue_of(words)])[0]
    mapped = map_words("Wir hielten an dann gingen wir weiter", sentence)
    gaps = [b["start"] - a["end"] for a, b in zip(mapped, mapped[1:])]
    assert max(gaps) > 1.0


def test_longer_translation_takes_the_same_time_share():
    sentence = join_sentences([cue_of(spoken("Yes.", per_word=1.0))])[0]
    words = map_words("Ja, natuurlijk.", sentence)
    assert words[0]["start"] == 0.0 and words[-1]["end"] == pytest.approx(1.0)


# ---------- the rebuilt cues keep the app's rules ----------

LONG_EN = ("This is a fairly long sentence that people say when they explain something slowly, "
           "with many words and a few commas, so that it needs more than one subtitle.")
LONG_TR = ("Bu, insanların bir şeyi yavaşça açıklarken söylediği oldukça uzun bir cümledir, "
           "birçok kelime ve birkaç virgül içerir, bu yüzden birden fazla altyazıya ihtiyaç duyar.")


def sentences_of(text, per_word=0.35):
    return join_sentences([cue_of(spoken(text, per_word=per_word))])


def test_default_style_keeps_two_lines_of_42_and_seven_seconds():
    sentences = sentences_of(LONG_EN)
    cues = build_translated_cues(sentences, [LONG_TR], "default")
    assert len(cues) > 1
    for c in cues:
        lines = c.text.split("\n")
        assert len(lines) <= 2 and all(len(line) <= MAX_LINE_CHARS for line in lines)
        assert c.end - c.start <= MAX_CUE_DURATION_S
    assert " ".join(c.text.replace("\n", " ") for c in cues) == LONG_TR
    assert cues[0].start == sentences[0]["start"]


def test_vertical_style_keeps_one_short_line():
    cues = build_translated_cues(sentences_of(LONG_EN), [LONG_TR], "vertical")
    for c in cues:
        assert "\n" not in c.text and len(c.text) <= VERT_MAX_CHARS_PER_LINE
    assert " ".join(c.text for c in cues) == LONG_TR


def test_cues_are_cut_on_word_boundaries_in_time_order():
    cues = build_translated_cues(sentences_of(LONG_EN), [LONG_TR], "default")
    words = LONG_TR.split()
    assert sum(len(c.text.split()) for c in cues) == len(words)
    for a, b in zip(cues, cues[1:]):
        assert a.end <= b.start + 1e-9


def test_each_sentence_starts_its_own_cue():
    text = "Hello there. How are you?"
    cues = build_translated_cues(sentences_of(text), ["Merhaba.", "Nasılsın?"], "default")
    assert [c.text for c in cues] == ["Merhaba.", "Nasılsın?"]
    assert cues[1].start == pytest.approx(0.7)


def test_a_line_too_fast_to_read_takes_time_from_the_silence_after_it():
    words = spoken("Go now.", per_word=0.3) + spoken("Next.", start=4.0)
    sentences = join_sentences([cue_of(words)])
    cues = build_translated_cues(sentences, ["Vertrek nu onmiddellijk alstublieft.", "Volgende."], "default")
    first = cues[0]
    assert cps(first.text, first.start, first.end) <= MAX_CPS
    assert first.end <= cues[1].start


def test_more_time_is_never_taken_from_the_next_line():
    words = spoken("Go now.", per_word=0.3) + spoken("Next.", start=0.6)
    sentences = join_sentences([cue_of(words)])
    cues = build_translated_cues(sentences, ["Vertrek nu onmiddellijk alstublieft.", "Volgende."], "default")
    assert cues[0].end <= cues[1].start + 1e-9


def test_an_empty_translation_leaves_no_cue():
    cues = build_translated_cues(sentences_of("Hello there. How are you?"), ["", "Nasılsın?"], "default")
    assert [c.text for c in cues] == ["Nasılsın?"]


def test_translated_cues_carry_no_word_probabilities():
    cues = build_translated_cues(sentences_of("Hello there."), ["Merhaba."], "default")
    assert cues[0].words == []


def test_reels_style_gives_short_captions_that_keep_their_words_for_the_highlight():
    cues = build_translated_cues(sentences_of(LONG_EN), [LONG_TR], "reels")
    assert len(cues) > 3
    for cue in cues:
        assert 1 <= len(cue.words) <= 3
        assert "".join(w["text"] for w in cue.words).strip() == cue.text
    assert all(a.end <= b.start for a, b in zip(cues, cues[1:]))
