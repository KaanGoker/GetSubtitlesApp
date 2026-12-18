"""Tables from the result files in eval/results/, for RESULTS.md and the README.

    python -m eval.report            # rewrites the marked tables in eval/results/RESULTS.md and README.md

Every number in those tables comes from the JSON files; the text around them is written by hand.
A table sits between <!-- eval:NAME --> and <!-- /eval:NAME --> and is replaced as a whole.
"""
import json
import re
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
MODEL_ORDER = ["fast", "balanced", "turbo", "best"]
LANG_ORDER = ["en", "nl", "fr", "de", "tr"]


def _pct(x: Optional[float], digits: int = 1) -> str:
    return "-" if x is None else f"{x * 100:.{digits}f}%"


def _num(x, digits: int = 0) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _pair(a, b, fmt) -> str:
    return f"{fmt(a)} / {fmt(b)}"


def _table(head: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def model_label(report: dict) -> str:
    return report["model"] + (" (CPU)" if report.get("device") == "cpu" else "")


def _rows(reports: List[dict]):
    reports = sorted(reports, key=lambda r: (r.get("device") == "cpu",
                                             MODEL_ORDER.index(r["model"]) if r["model"] in MODEL_ORDER else 99))
    for r in reports:
        for lang in sorted(r["languages"], key=lambda l: LANG_ORDER.index(l) if l in LANG_ORDER else 99):
            yield r, lang, r["languages"][lang]


def fleurs_table(reports: List[dict]) -> str:
    """One row per model and language: accuracy, start offsets (clear starts only), line rules, speed."""
    head = ["model", "lang", "utts", "WER", "CER", "start median ms (Whisper / aligned)",
            "start p90 abs ms (Whisper / aligned)", "over 100 ms early (Whisper / aligned)", "no start",
            "over lines", "over 17 cps", "over 7 s", "RTF", "GPU MiB"]
    rows = []
    for r, lang, s in _rows(reports):
        raw, al = s["start_raw_clear"], s["start_aligned_clear"]
        d = s["lines"]["default"]
        rows.append([
            model_label(r), lang, str(s["utterances"]), _pct(s["text"]["wer"]), _pct(s["text"]["cer"]),
            _pair(raw["median_ms"], al["median_ms"], _num), _pair(raw["p90_abs_ms"], al["p90_abs_ms"], _num),
            _pair(raw["early_100_share"], al["early_100_share"], _pct), str(al["no_start"]),
            _pct(d["over_line_limit"]), _pct(d["over_cps"]), _pct(d["over_duration"]),
            _num(s["rtf"], 3), _num(s["gpu_memory_above_baseline_mib"]),
        ])
    return _table(head, rows)


def readme_table(reports: List[dict]) -> str:
    """The short table of the README: accuracy and start offsets per model and language."""
    head = ["model", "lang", "WER", "CER", "start median ms (Whisper / aligned)",
            "over 100 ms early (Whisper / aligned)", "RTF"]
    rows = []
    for r, lang, s in _rows(reports):
        if r.get("device") == "cpu":
            continue
        raw, al = s["start_raw_clear"], s["start_aligned_clear"]
        rows.append([model_label(r), lang, _pct(s["text"]["wer"]), _pct(s["text"]["cer"]),
                     _pair(raw["median_ms"], al["median_ms"], _num),
                     _pair(raw["early_100_share"], al["early_100_share"], _pct), _num(s["rtf"], 3)])
    return _table(head, rows)


def speed_table(reports: List[dict]) -> str:
    """Speed and memory per model run, over all its languages."""
    head = ["model", "device", "compute type", "audio min", "RTF (transcribe + align)", "align share",
            "peak GPU MiB above idle"]
    rows = []
    for r in sorted(reports, key=lambda r: (r.get("device") == "cpu", MODEL_ORDER.index(r["model"]))):
        langs = r["languages"].values()
        audio = sum(s["audio_s"] for s in langs)
        wall = sum(s["wall_s"] for s in langs)
        align = sum(s["align_s"] for s in langs)
        mem = [s["gpu_memory_above_baseline_mib"] for s in langs if s["gpu_memory_above_baseline_mib"] is not None]
        rows.append([model_label(r), "+".join(r.get("devices_used", [r["device"]])), r["compute_type"],
                     _num(audio / 60, 1), _num(wall / audio if audio else None, 3),
                     _pct(align / wall if wall else None), _num(max(mem) if mem else None)])
    return _table(head, rows)


def vertical_table(reports: List[dict]) -> str:
    head = ["model", "lang", "cues", "over 1 line of 38", "over 17 cps", "over 2.2 s"]
    rows = []
    for r, lang, s in _rows(reports):
        if r.get("device") == "cpu":
            continue
        v = s["lines"]["vertical"]
        rows.append([model_label(r), lang, str(v["cues"]), _pct(v["over_line_limit"]), _pct(v["over_cps"]),
                     _pct(v["over_duration"])])
    return _table(head, rows)


# ---------- where it goes wrong ----------

def _has_digit(token: Optional[str]) -> bool:
    return token is not None and any(ch.isdigit() for ch in token)


def error_counts(report: dict, manifest: dict) -> dict:
    """Per language: edits that touch a number, words in silence (and those of them found in no
    reference sentence, so likely invented rather than placed early), dropped and half-dropped
    utterances, utterances whose first cue starts more than 1 s late (with 3 or more words left out:
    the opening is missing; with fewer: the first words were timed early and joined the cue of the
    sentence before), starts more than 500 ms off, and all edits."""
    from eval.metrics import align_tokens, normalize
    out = {}
    for lang, utts in report["utterances"].items():
        texts = {u["file"]: u["text"] for u in manifest["languages"][lang]["utterances"]}
        c = {"edits": 0, "number_edits": 0, "dropped": 0, "half_dropped": 0, "opening_dropped": 0, "first_words_moved_back": 0,
             "late_or_early_500": 0}
        vocab = {w for t in texts.values() for w in normalize(t, lang).split()}
        for u in utts:
            ref, hyp = normalize(texts[u["file"]], lang).split(), normalize(u["hyp"], lang).split()
            ops = [o for o in align_tokens(ref, hyp) if o[0] != "ok"]
            c["edits"] += len(ops)
            c["number_edits"] += sum(_has_digit(r) or _has_digit(h) for _, r, h in ops)
            c["dropped"] += not hyp
            c["half_dropped"] += bool(hyp) and u["del"] >= 0.5 * u["words"]
            off = u["offset_aligned_ms"]
            c["late_or_early_500"] += off is not None and abs(off) > 500
            late = off is not None and off > 1000
            c["opening_dropped"] += late and u["del"] >= 3
            c["first_words_moved_back"] += late and u["del"] < 3
        silence = report["languages"][lang]["words_in_silence"]
        c["words_in_silence"] = len(silence)
        c["silence_not_in_any_ref"] = sum(any(w not in vocab for w in normalize(t, lang).split()) or
                                          not normalize(t, lang) for t in silence)
        out[lang] = c
    return out


def error_table(reports: List[dict], manifest: dict) -> str:
    head = ["model", "lang", "word edits", "edits on numbers", "words in silence (not in any ref)",
            "dropped utts", "half dropped", "first cue 1 s+ late: opening missing", "first cue 1 s+ late: first words in the cue before",
            "start off by 500 ms+"]
    rows = []
    for r in sorted(reports, key=lambda r: MODEL_ORDER.index(r["model"])):
        if r.get("device") == "cpu":
            continue
        counts = error_counts(r, manifest)
        for lang in sorted(counts, key=LANG_ORDER.index):
            c = counts[lang]
            rows.append([model_label(r), lang, str(c["edits"]), str(c["number_edits"]),
                         f"{c['words_in_silence']} ({c['silence_not_in_any_ref']})", str(c["dropped"]),
                         str(c["half_dropped"]), str(c["opening_dropped"]), str(c["first_words_moved_back"]),
                         str(c["late_or_early_500"])])
    return _table(head, rows)


def worst(report: dict, manifest: dict, lang: str, n: int = 5) -> List[dict]:
    """The n utterances with the most word edits, with their reference text."""
    texts = {u["file"]: u["text"] for u in manifest["languages"][lang]["utterances"]}
    utts = sorted(report["utterances"][lang], key=lambda u: -(u["sub"] + u["del"] + u["ins"]))[:n]
    return [{**u, "ref": texts[u["file"]]} for u in utts]


def onset_table(check: dict) -> str:
    head = ["lang", "clear / all", "rise 10 dB: median, p90 abs ms", "rise 20 dB: median, p90 abs ms",
            "Silero: median, p90 abs ms, over 100 ms", "readers' speed, median cps", "readers over 17 cps"]
    rows = []
    for lang in sorted(check, key=lambda l: LANG_ORDER.index(l) if l in LANG_ORDER else 99):
        c = check[lang]
        f = lambda k: f"{_num(c[k]['median_ms'])}, {_num(c[k]['p90_abs_ms'])}"
        rows.append([lang, f"{c['clear']} / {c['utterances']}", f("rise_10db"), f("rise_20db"),
                     f"{f('silero')}, {c['silero']['over_100ms']}", _num(c["speaking_rate_cps_median"], 1),
                     _pct(c["speaking_rate_over_17_share"])])
    return _table(head, rows)


def real_video_table(report: dict) -> str:
    head = ["file", "variant", "audio s", "cues", "over lines", "over 17 cps", "over 7 s", "RTF"]
    rows = [[r["name"], r["variant"], _num(r["audio_s"], 1), str(r["cues"]), _pct(r["over_line_limit"]),
             _pct(r["over_cps"]), _pct(r["over_duration"]), _num(r["rtf"], 3)] for r in report["rows"]]
    return _table(head, rows)


# ---------- writing the tables into the documents ----------

def replace_block(text: str, name: str, content: str) -> str:
    """text with the part between <!-- eval:name --> and <!-- /eval:name --> set to content."""
    pattern = re.compile(rf"(<!-- eval:{re.escape(name)} -->\n).*?(<!-- /eval:{re.escape(name)} -->)", re.S)
    if not pattern.search(text):
        raise ValueError(f"no block named {name}")
    return pattern.sub(lambda m: m.group(1) + content + m.group(2), text)


def load(results: Path = RESULTS):
    fleurs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results.glob("fleurs-*.json"))]
    real = results / "real-video.json"
    return fleurs, (json.loads(real.read_text(encoding="utf-8")) if real.exists() else None)


def load_check(results: Path = RESULTS) -> Optional[dict]:
    path = results / "onset-check.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def blocks(fleurs: List[dict], real: Optional[dict], manifest: dict, check: Optional[dict] = None) -> dict:
    gpu = [r for r in fleurs if r.get("device") != "cpu"]
    out = {"main": fleurs_table(gpu), "readme": readme_table(gpu), "speed": speed_table(fleurs),
           "vertical": vertical_table(gpu), "errors": error_table(gpu, manifest)}
    if real:
        out["real"] = real_video_table(real)
    if check:
        out["onset"] = onset_table(check)
    return out


def write(paths: List[Path], fleurs: List[dict], real: Optional[dict], manifest: dict,
          check: Optional[dict] = None) -> None:
    content = blocks(fleurs, real, manifest, check)
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for name, table in content.items():
            if f"<!-- eval:{name} -->" in text:
                text = replace_block(text, name, table)
        path.write_text(text, encoding="utf-8")


def main(argv=None) -> int:
    from eval.fleurs import load_manifest
    fleurs, real = load()
    write([RESULTS / "RESULTS.md", ROOT / "README.md"], fleurs, real, load_manifest(), load_check())
    return 0


if __name__ == "__main__":
    sys.exit(main())
