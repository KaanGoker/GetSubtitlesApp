"""Translated subtitles on the time of the speech. Pure functions, no model and no files.

The cues are joined into sentences (on their punctuation and word times), each sentence is
translated whole, and its translation is spread over the time the sentence was spoken: every
translated word gets the share of time its share of characters has, and a pause between two
spoken words stays a pause between the translated words around the same place. The cues are then
built again with the app's own rules, so a translation reads like the original subtitles.
"""
import re
from typing import List

from app.subtitles import (MAX_CPS, MAX_CUE_DURATION_S, SENTENCE_END, VERT_MAX_DURATION_S, Cue,
                           build_default_cues, build_vertical_cues)
from app.reels import build_reels_cues

PAUSE_BREAK_S = 2.0         # a silence this long ends a sentence, punctuation or not
SOFT_BREAK_WORDS = 40       # from here on, a comma ends a sentence too
MAX_SENTENCE_WORDS = 60     # a translation model reads one sentence; a run this long is cut
CLOSERS = "\"'”’»)]"
MIN_WORD_S = 0.02
NO_SPACES = {"zh", "ja", "th", "lo", "km", "my", "yue"}   # languages written without spaces between words


def _flat(text: str) -> str:
    return " ".join(text.split())


def _ends_sentence(text: str) -> bool:
    return text.strip().rstrip(CLOSERS)[-1:] in SENTENCE_END


def _cue_words(cue: Cue) -> List[dict]:
    """The cue's own words when they still match its text; otherwise its text, word by word,
    spread over its time by length (a line edited by hand has no word times)."""
    words = [w for w in cue.words or [] if w["text"].strip()]
    if words and _flat("".join(w["text"] for w in words)) == _flat(cue.text):
        return [{"text": w["text"], "start": float(w["start"]), "end": float(w["end"])} for w in words]
    tokens = cue.text.split()
    total = sum(len(t) + 1 for t in tokens)
    out, at = [], 0
    for t in tokens:
        start = cue.start + (cue.end - cue.start) * at / total
        at += len(t) + 1
        out.append({"text": " " + t, "start": start, "end": cue.start + (cue.end - cue.start) * at / total})
    if out:
        out[-1]["end"] = cue.end
    return out


def join_sentences(cues: List[Cue]) -> List[dict]:
    """The speech of the cues as sentences: {"text", "start", "end", "words"}."""
    sentences, current = [], []

    def flush():
        if current:
            sentences.append({"text": _flat("".join(w["text"] for w in current)),
                              "start": current[0]["start"], "end": current[-1]["end"],
                              "words": list(current)})
            current.clear()

    for cue in cues:
        for w in _cue_words(cue):
            if current and w["start"] - current[-1]["end"] >= PAUSE_BREAK_S:
                flush()
            current.append(w)
            last = w["text"].strip()[-1:]
            if (_ends_sentence(w["text"]) or len(current) >= MAX_SENTENCE_WORDS
                    or (len(current) >= SOFT_BREAK_WORDS and last in ",;:")):
                flush()
    flush()
    return sentences


# ---------- a translation back on the time ----------

_TOKEN = re.compile(r"[0-9A-Za-zÀ-ɏ]+(?:['’.,-][0-9A-Za-zÀ-ɏ]+)*|\S")


def target_words(text: str, no_spaces: bool = False) -> List[str]:
    """The words of a translation as Whisper writes words: a leading space where the text has one.
    A language written without spaces is cut into characters (Latin words and numbers stay whole)."""
    if not no_spaces:
        return [" " + t for t in text.split()]
    return [(" " if m.start() and text[m.start() - 1].isspace() else "") + m.group()
            for m in _TOKEN.finditer(text)]


def _layout(words: List[str]):
    """Where each word sits in its text, in characters: [(start, end)], and the length.
    A space between two words counts as one character."""
    spans, at = [], 0
    for i, w in enumerate(words):
        if i and w[:1].isspace():
            at += 1
        piece = w.strip()
        spans.append((at, at + len(piece)))
        at += len(piece)
    return spans, at


def map_words(text: str, sentence: dict, no_spaces: bool = False) -> List[dict]:
    """The translation of a sentence as timed words over the sentence's speech."""
    source = sentence["words"]
    src_spans, src_len = _layout([w["text"] for w in source])
    texts = target_words(text, no_spaces)
    if not texts:
        return []
    tgt_spans, tgt_len = _layout(texts)

    def boundary(x: float):
        """The time a cut between two translated words gets, at source position x: inside a
        spoken word its share of that word; between two spoken words, the pause (end, start)."""
        for k, (a, b) in enumerate(src_spans):
            if x < a:                   # between word k-1 and word k
                return source[k - 1]["end"], source[k]["start"]
            if x <= b:
                w = source[k]
                t = w["start"] + (w["end"] - w["start"]) * ((x - a) / (b - a) if b > a else 1.0)
                return t, t
        return source[-1]["end"], source[-1]["end"]

    scale = src_len / tgt_len if tgt_len else 0.0
    starts, ends = [source[0]["start"]], []
    for j in range(len(texts) - 1):
        cut = (tgt_spans[j][1] + tgt_spans[j + 1][0]) / 2 * scale
        end, start = boundary(cut)
        ends.append(end)
        starts.append(start)
    ends.append(source[-1]["end"])

    words, last_end = [], source[0]["start"]
    for t, s, e in zip(texts, starts, ends):
        s = max(s, last_end)
        e = max(e, s + MIN_WORD_S)
        words.append({"text": t, "start": s, "end": e})
        last_end = e
    words[-1]["end"] = max(sentence["end"], words[-1]["start"] + MIN_WORD_S)
    return words


def _ease_reading_speed(cues: List[Cue], max_duration: float) -> List[Cue]:
    """A cue too fast to read stays on screen longer, into the silence after it, never into the next cue."""
    for i, c in enumerate(cues):
        need = len(_flat(c.text)) / MAX_CPS + 0.001
        if c.end - c.start >= need:
            continue
        limit = cues[i + 1].start if i + 1 < len(cues) else c.start + need
        c.end = max(c.end, min(c.start + need, limit, c.start + max_duration))
    return cues


def build_translated_cues(sentences: List[dict], translations: List[str], style: str,
                          no_spaces: bool = False) -> List[Cue]:
    """Cues for the translated sentences, with the same rules as the original subtitles."""
    segments = []
    for sentence, text in zip(sentences, translations):
        text = _flat(text or "")
        words = map_words(text, sentence, no_spaces) if text and sentence["words"] else []
        if words:
            segments.append({"text": text, "start": words[0]["start"], "end": words[-1]["end"], "words": words})
    if style == "reels":           # short captions keep their words: the spoken word is lit
        built = build_reels_cues([w for s in segments for w in s["words"]])
        for a, b in zip(built, built[1:]):
            a.end = min(a.end, b.start)
        return built
    if style == "vertical":
        built, longest = build_vertical_cues([w for s in segments for w in s["words"]]), VERT_MAX_DURATION_S
    else:
        built, longest = build_default_cues(segments), MAX_CUE_DURATION_S
    cues = [Cue(c.start, c.end, c.text, []) for c in built]
    for a, b in zip(cues, cues[1:]):
        a.end = min(a.end, b.start)
    return _ease_reading_speed(cues, longest)
