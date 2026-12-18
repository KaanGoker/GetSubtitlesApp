"""Score the files transcribe.py wrote: WER and CER with jiwer, speed, memory, the app's subtitle
rules and word time checks. Needs jiwer and transformers (for Whisper's text normalizer), so it
runs in a tools environment, not the app's.

    python eval/flemish/score.py runs/*.json --json FLEMISH.json --md table.md

Normalization, the same for reference and hypothesis: Whisper's BasicTextNormalizer with accents
kept (lower case, text in brackets dropped, every symbol and punctuation mark becomes a space),
then runs of spaces become one. Numbers are not spelled out: "15" and "vijftien" count as an error.

A second, lenient score (wer_lenient) takes out spelling conventions, because the Flemish model
writes the CGN way (numbers as words, no accents, compounds without hyphens): accents removed,
hyphens and apostrophes dropped inside words ("Zuid-Afrika" = "zuidafrika", "da's" = "das"),
and clips whose reference holds a digit left out (their count is in lenient_clips).
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import jiwer
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

_normalize = BasicTextNormalizer(remove_diacritics=False)
_plain = BasicTextNormalizer(remove_diacritics=True)


def normalize(text: str) -> str:
    return " ".join(_normalize(text).split())


def lenient(text: str) -> str:
    text = re.sub(r"(?<=\w)[-'\u2019](?=\w)", "", text)
    return " ".join(_plain(text).split())


def score(run: dict) -> dict:
    refs = [normalize(c["reference"]) for c in run["clips"]]
    hyps = [normalize(c["hypothesis"]) for c in run["clips"]]
    keep = [i for i, r in enumerate(refs) if r]
    refs, hyps = [refs[i] for i in keep], [hyps[i] for i in keep]
    words = jiwer.process_words(refs, hyps)
    chars = jiwer.process_characters(refs, hyps)
    plain = [(lenient(c["reference"]), lenient(c["hypothesis"])) for c in run["clips"]
             if not re.search(r"\d", c["reference"]) and lenient(c["reference"])]
    loose = jiwer.process_words([r for r, _ in plain], [h for _, h in plain])
    clips = run["clips"]
    rules = [c["rules"] for c in clips if c["rules"]["cues"]]
    cues = sum(r["cues"] for r in rules)

    def share(key):
        return round(sum(r[key] * r["cues"] for r in rules if r[key] is not None) / cues, 4) if cues else None

    checks = {k: sum(c["words"][k] for c in clips) for k in clips[0]["words"]}
    shifts = [s for c in clips for s in c["onset_shift_ms"]]
    moved = [s for s in shifts if s > 0]
    before, peak = run.get("gpu_used_before_mib"), run.get("gpu_peak_mib")
    raw = [c["hypothesis"] for c in clips if c["hypothesis"]]
    return {
        "set": Path(run["manifest"]).stem, "model": run["model"], "device": run["device"],
        "compute_type": run["compute_type"], "clips": len(clips), "scored_clips": len(refs),
        "reference_words": sum(len(r.split()) for r in refs),
        "audio_min": round(run["audio_s"] / 60, 1),
        "wer": round(100 * words.wer, 2), "cer": round(100 * chars.cer, 2),
        "wer_lenient": round(100 * loose.wer, 2), "lenient_clips": len(plain),
        "substitutions": words.substitutions, "deletions": words.deletions, "insertions": words.insertions,
        "rtf": round(run["wall_s"] / run["audio_s"], 4),
        "gpu_peak_mib": peak, "gpu_before_mib": before,
        "gpu_model_mib": (peak - before) if (peak is not None and before is not None) else None,
        "detected_language": sorted({c["language"] for c in clips}),
        "cues": cues, "over_line_limit": share("over_line_limit"), "over_cps": share("over_cps"),
        "over_duration": share("over_duration"),
        "word_checks": checks,
        "onset_moved_share": round(len(moved) / len(shifts), 4) if shifts else None,
        "onset_moved_ms_median": round(statistics.median(moved), 1) if moved else None,
        "onset_moved_ms_max": max(moved) if moved else None,
        "empty_hypotheses": sum(1 for h in hyps if not h),
        "with_punctuation": round(sum(1 for h in raw if any(ch in h for ch in ".,?!")) / len(raw), 4) if raw else None,
        "with_capitals": round(sum(1 for h in raw if any(ch.isupper() for ch in h)) / len(raw), 4) if raw else None,
    }


def to_markdown(rows) -> str:
    head = ("| Set | Model | Clips | Audio min | WER % | CER % | Lenient WER % | RTF | GPU MiB | Over line | Over cps "
            "| Over duration | Bad word times | Onsets moved (median ms) | Punctuation |")
    out = [head, "|" + "---|" * 15]
    for r in rows:
        bad = sum(v for k, v in r["word_checks"].items() if k != "words")
        out.append(f"| {r['set']} | {r['model']} | {r['clips']} | {r['audio_min']} | {r['wer']} | {r['cer']} | {r['wer_lenient']} ({r['lenient_clips']}) "
                   f"| {r['rtf']} | {r['gpu_model_mib']} | {r['over_line_limit']} | {r['over_cps']} "
                   f"| {r['over_duration']} | {bad} of {r['word_checks']['words']} "
                   f"| {r['onset_moved_share']} ({r['onset_moved_ms_median']}) | {r['with_punctuation']} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args(argv)
    rows = [score(json.loads(p.read_text(encoding="utf-8"))) for p in args.runs]
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    table = to_markdown(rows)
    if args.md:
        args.md.write_text(table + "\n", encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
