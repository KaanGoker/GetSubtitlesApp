"""Numbers for one subtitle file: how many cues, how many break the reading limits, and how far
the starts sit from a reference file. Also the word and character error rates of a transcript.

The limits are the app's own (app/subtitles.py). Only the reading speed limit is set here,
because the app has none: 17 characters per second, a common limit for adult viewers.
"""
import re
import statistics
import unicodedata
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from app.subtitles import (
    MAX_CUE_DURATION_S,
    MAX_LINE_CHARS,
    VERT_MAX_CHARS_PER_LINE,
    VERT_MAX_DURATION_S,
    Cue,
)

MAX_CPS = 17
LIMITS = {
    "default": {"chars": MAX_LINE_CHARS, "lines": 2, "duration": MAX_CUE_DURATION_S},       # 16:9
    "vertical": {"chars": VERT_MAX_CHARS_PER_LINE, "lines": 1, "duration": VERT_MAX_DURATION_S},  # 9:16
}
ROUNDING_S = 0.0005   # SRT times are whole milliseconds

_TIME = r"(\d+):(\d{2}):(\d{2})[,.](\d{3})"
_TIMING = re.compile(_TIME + r"\s*-->\s*" + _TIME)


# ---------- reading SRT ----------

def _seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(text: str) -> List[Cue]:
    """The cues of an SRT text. Blocks without a timing line are skipped."""
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip("\n").split("\n")
        for i, line in enumerate(lines):
            m = _TIMING.search(line)
            if m:
                g = m.groups()
                body = "\n".join(lines[i + 1:]).strip()
                cues.append(Cue(_seconds(*g[:4]), _seconds(*g[4:]), body))
                break
    return cues


def read_srt(path) -> List[Cue]:
    return parse_srt(Path(path).read_text(encoding="utf-8-sig"))


# ---------- one cue ----------

def cps(cue: Cue) -> float:
    """Characters per second; a line break is not counted."""
    chars = len(cue.text.replace("\n", ""))
    duration = cue.end - cue.start
    return chars / duration if duration > 0 else float("inf")


def over_lines(cue: Cue, style: str = "default") -> bool:
    limit = LIMITS[style]
    lines = cue.text.split("\n")
    return len(lines) > limit["lines"] or any(len(line) > limit["chars"] for line in lines)


def over_duration(cue: Cue, style: str = "default") -> bool:
    return cue.end - cue.start > LIMITS[style]["duration"] + ROUNDING_S


# ---------- starts against a reference ----------

def start_offsets(cues: Sequence[Cue], reference: Sequence[Cue]) -> List[Optional[float]]:
    """For each reference cue, our start minus its start, in seconds, taken from the cue of ours
    that overlaps it most; None when no cue of ours overlaps it."""
    out = []
    for ref in reference:
        best, best_overlap = None, 0.0
        for cue in cues:
            overlap = min(cue.end, ref.end) - max(cue.start, ref.start)
            if overlap > best_overlap:
                best, best_overlap = cue, overlap
        out.append(None if best is None else best.start - ref.start)
    return out


# ---------- the whole file ----------

def _share(flags: List[bool]) -> Optional[float]:
    return round(sum(flags) / len(flags), 4) if flags else None


def measure(cues: Sequence[Cue], style: str = "default",
            reference: Optional[Sequence[Cue]] = None) -> dict:
    """The numbers for one file. Shares are 0 to 1; None when there are no cues."""
    if style not in LIMITS:
        raise ValueError(f"Unknown style: {style}")
    cues = [c for c in cues if c.text.strip()]
    out = {
        "style": style,
        "cues": len(cues),
        "over_line_limit": _share([over_lines(c, style) for c in cues]),
        "over_cps": _share([cps(c) > MAX_CPS + 1e-9 for c in cues]),
        "over_duration": _share([over_duration(c, style) for c in cues]),
    }
    if reference is not None:
        reference = [c for c in reference if c.text.strip()]
        offsets = [o for o in start_offsets(cues, reference) if o is not None]
        ms = [abs(o) * 1000 for o in offsets]
        out.update({
            "reference_cues": len(reference),
            "matched": len(offsets),
            "start_offset_ms_mean": round(statistics.mean(ms), 1) if ms else None,
            "start_offset_ms_median": round(statistics.median(ms), 1) if ms else None,
            "start_offset_ms_signed_mean": round(statistics.mean(offsets) * 1000, 1) if offsets else None,
        })
    return out


# ---------- transcript accuracy ----------

def normalize(text: str, language: str = "") -> str:
    """The text compared for the error rates: Unicode NFKC, lower case (Turkish dotted and dotless
    i kept apart for "tr"), every punctuation mark and symbol replaced by a space (so "l'homme" is
    "l homme" and "12,5" is "12 5"), white space collapsed. Accents, digits and "ß" stay; numbers
    are not spelled out, so "12" against "twelve" is an error."""
    text = unicodedata.normalize("NFKC", text)
    if language == "tr":
        text = text.replace("İ", "i").replace("I", "ı")
    text = text.lower()
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    return " ".join(text.split())


def align_tokens(ref: Sequence, hyp: Sequence) -> List[tuple]:
    """The cheapest edit path from ref to hyp (Levenshtein, every edit costs 1), as a list of
    (op, ref_token, hyp_token) with op "ok", "sub", "del" (missing from hyp) or "ins" (extra in hyp)."""
    n, m = len(ref), len(hyp)
    cost = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]),
                             cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def _edits(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance, one row at a time (for characters, where the path is not needed)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j - 1] + (r != h), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[-1]


def text_errors(ref: str, hyp: str, language: str = "") -> dict:
    """Word errors (substituted, deleted, inserted) and character edits of one utterance, after
    normalize. Characters include the single spaces between words."""
    r, h = normalize(ref, language), normalize(hyp, language)
    ops = align_tokens(r.split(), h.split())
    count = {op: sum(1 for o, _, _ in ops if o == op) for op in ("sub", "del", "ins")}
    return {"words": len(r.split()), **count, "chars": len(r), "char_edits": _edits(r, h)}


def rates(errors: Sequence[dict]) -> dict:
    """WER and CER pooled over utterances: all edits divided by all reference words (characters)."""
    words = sum(e["words"] for e in errors)
    chars = sum(e["chars"] for e in errors)
    out = {"words": words, **{k: sum(e[k] for e in errors) for k in ("sub", "del", "ins")}}
    out["wer"] = (out["sub"] + out["del"] + out["ins"]) / words if words else None
    out["cer"] = sum(e["char_edits"] for e in errors) / chars if chars else None
    return out


def offset_stats(offsets: Sequence[Optional[float]]) -> dict:
    """Summary of start offsets in seconds (ours minus true; negative is early), in ms.
    None entries (no cue start found) are left out and counted by the caller."""
    x = np.array([o for o in offsets if o is not None], dtype=float) * 1000
    if not len(x):
        return {"n": 0, "mean_ms": None, "median_ms": None, "mean_abs_ms": None, "p90_abs_ms": None,
                "early_share": None, "early_100_share": None}
    return {
        "n": int(len(x)),
        "mean_ms": round(float(x.mean()), 1),
        "median_ms": round(float(np.median(x)), 1),
        "mean_abs_ms": round(float(np.abs(x).mean()), 1),
        "p90_abs_ms": round(float(np.percentile(np.abs(x), 90)), 1),
        "early_share": round(float((x < 0).mean()), 4),
        "early_100_share": round(float((x < -100).mean()), 4),
    }
