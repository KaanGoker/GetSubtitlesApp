"""Reels captions: one to three words at a time, for phone videos (Reels, TikTok, Shorts).

The words are grouped by phrase: a caption never runs past the end of a sentence, a comma or a
pause in the speech. Inside a phrase the words are split into as few captions as fit, and a
single word left alone is avoided when two and two fit. Each caption keeps its words, so the
spoken word can be highlighted (app/ass.py, the page preview).
"""
from typing import List

from app.subtitles import PUNCT_BREAK, Cue

REELS_MAX_WORDS = 3
REELS_MAX_CHARS = 16       # about what fits one line of big text across a phone screen
REELS_PAUSE_S = 0.5        # a pause this long between two words starts a new caption
REELS_HOLD_S = 0.4         # a caption stays this long after its last word, unless the next one comes
LONE_WORD_COST = 0.6       # a caption of one word counts as 1.6 captions, so two and two beats three and one


def _text(words: List[dict]) -> str:
    return "".join(w["text"] for w in words).strip()


def _phrases(words: List[dict]) -> List[List[dict]]:
    """Runs of words with no punctuation break and no pause inside."""
    phrases, current = [], []
    for i, word in enumerate(words):
        current.append(word)
        last = i + 1 == len(words)
        if (last or word["text"].strip()[-1:] in PUNCT_BREAK
                or words[i + 1]["start"] - word["end"] >= REELS_PAUSE_S):
            phrases.append(current)
            current = []
    return phrases


def _fits(words: List[dict]) -> bool:
    return len(words) == 1 or (len(words) <= REELS_MAX_WORDS and len(_text(words)) <= REELS_MAX_CHARS)


def _split_phrase(words: List[dict]) -> List[List[dict]]:
    """The fewest captions that fit, with as few lone words as possible (a small dynamic program)."""
    n = len(words)
    best = [0.0] + [float("inf")] * n
    cut = [0] * (n + 1)
    for end in range(1, n + 1):
        for start in reversed(range(max(0, end - REELS_MAX_WORDS), end)):   # ties: fuller captions first
            if not _fits(words[start:end]):
                continue
            cost = best[start] + 1 + (LONE_WORD_COST if end - start == 1 else 0)
            if cost < best[end]:
                best[end], cut[end] = cost, start
    groups, end = [], n
    while end:
        groups.append(words[cut[end]:end])
        end = cut[end]
    return groups[::-1]


def _whole_words(words: List[dict]) -> List[dict]:
    """Whisper gives some words in pieces (" six", "-year", "-old"): in text with spaces, a piece without
    a space before it joins the word before, so a caption never ends inside a word. Text without spaces
    (Japanese, Chinese) keeps every piece as a word."""
    spaced = any(w["text"][:1].isspace() for w in words)
    out = []
    for w in words:
        if spaced and out and not w["text"][:1].isspace():
            last = out[-1]
            out[-1] = dict(last, text=last["text"] + w["text"], end=w["end"], pieces=last["pieces"] + [w])
        else:
            out.append(dict(w, pieces=[w]))
    return out


def build_reels_cues(words: List[dict]) -> List[Cue]:
    words = _whole_words([w for w in words if w["text"].strip()])
    groups = [g for phrase in _phrases(words) for g in _split_phrase(phrase)]
    cues = []
    for i, group in enumerate(groups):
        end = group[-1]["end"] + REELS_HOLD_S
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0]["start"])
        pieces = [piece for word in group for piece in word["pieces"]]
        cues.append(Cue(group[0]["start"], max(end, group[-1]["end"]), _text(group), pieces))
    return cues
