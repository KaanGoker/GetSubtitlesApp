"""eval/metrics.py: text normalization, word and character error rates, start offset summaries."""
import pytest

from eval.metrics import align_tokens, normalize, offset_stats, rates, text_errors


# ---------- normalization ----------

def test_normalize_drops_case_and_punctuation():
    assert normalize("Hello, World! How are you?") == "hello world how are you"


def test_normalize_turns_apostrophes_and_hyphens_into_spaces():
    assert normalize("L'homme est grand-père.", "fr") == "l homme est grand père"
    assert normalize("Ankara'da", "tr") == "ankara da"


def test_normalize_keeps_accents_digits_and_sharp_s():
    assert normalize("Ça coûte 12,5 €. Straße", "fr") == "ça coûte 12 5 straße"


def test_normalize_turkish_dotted_and_dotless_i():
    assert normalize("İstanbul IŞIK", "tr") == "istanbul ışık"
    # Other languages use the usual mapping
    assert normalize("IŞIK", "en") == "işik"


def test_normalize_unicode_forms_match():
    composed, decomposed = "café", "café"
    assert normalize(composed) == normalize(decomposed)


def test_normalize_collapses_white_space_and_quotes():
    assert normalize('  "Quoted"\n\ttext  ') == "quoted text"


# ---------- alignment and error counts ----------

def test_align_tokens_counts_each_kind_of_error():
    ops = align_tokens("one two three four five".split(), "one too three five".split())
    assert ops == [("ok", "one", "one"), ("sub", "two", "too"), ("ok", "three", "three"),
                   ("del", "four", None), ("ok", "five", "five")]
    assert align_tokens(["a", "b"], ["a", "b", "c"])[-1] == ("ins", None, "c")


def test_align_tokens_finds_the_fewest_edits():
    ops = align_tokens("the cat sat on the mat".split(), "the bat sat on mat today".split())
    assert sum(op != "ok" for op, _, _ in ops) == 3


def test_align_tokens_on_empty_sides():
    assert align_tokens([], ["a", "b"]) == [("ins", None, "a"), ("ins", None, "b")]
    assert align_tokens(["a"], []) == [("del", "a", None)]
    assert align_tokens([], []) == []


def test_text_errors_counts_words_and_characters():
    e = text_errors("The cat sat.", "the bat sat")
    assert (e["words"], e["sub"], e["del"], e["ins"]) == (3, 1, 0, 0)
    assert e["chars"] == len("the cat sat")
    assert e["char_edits"] == 1


def test_rates_pool_over_utterances():
    a = text_errors("one two three four", "one two three four")
    b = text_errors("five six", "five")
    r = rates([a, b])
    assert r["wer"] == pytest.approx(1 / 6)
    assert r["cer"] == pytest.approx(4 / (len("one two three four") + len("five six")))
    assert r["words"] == 6


def test_rates_of_nothing_are_none():
    assert rates([]) == {"words": 0, "wer": None, "cer": None, "sub": 0, "del": 0, "ins": 0}


def test_insertion_only_wer_can_pass_one():
    assert rates([text_errors("yes", "yes yes yes")])["wer"] == pytest.approx(2.0)


# ---------- start offsets ----------

def test_offset_stats():
    s = offset_stats([-0.2, -0.05, 0.0, 0.1, 0.3])
    assert s["n"] == 5
    assert s["mean_ms"] == pytest.approx(30.0)
    assert s["median_ms"] == pytest.approx(0.0)
    assert s["mean_abs_ms"] == pytest.approx(130.0)
    assert s["early_share"] == pytest.approx(0.4)        # starts before the speech
    assert s["early_100_share"] == pytest.approx(0.2)    # more than 100 ms before
    assert s["p90_abs_ms"] == pytest.approx(260.0)       # linear between 200 and 300


def test_offset_stats_skips_missing_and_handles_none():
    assert offset_stats([None, None])["n"] == 0
    assert offset_stats([None, None])["median_ms"] is None
    assert offset_stats([None, 0.05])["n"] == 1
