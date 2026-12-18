"""Run the eval and write a JSON report and a Markdown table.

Fast mode, on subtitle files (this is what CI runs):
    python -m eval.run_eval fast eval/samples/app/*.srt --ref-dir eval/samples/reference

Full mode, on audio or video clips, with a real Whisper model (local only, not in CI):
    python -m eval.run_eval full clips/*.mp4 --ref-dir refs --model fast --language en

FLEURS mode, on the clips eval/fleurs.py builds (local only): word and character error rates,
start offsets against the true speech starts, line rules, speed and graphics memory:
    python -m eval.run_eval fleurs DATA --model turbo --json eval/results/fleurs-turbo.json

A reference file has the same name as the SRT or the clip, with .srt: refs/talk.srt for talk.mp4.
"""
import argparse
import json
import platform
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import List, Optional

from app.subtitles import build_default_cues, build_vertical_cues, to_srt
from eval.metrics import LIMITS, MAX_CPS, measure, offset_stats, rates, read_srt, text_errors


def _reference(ref_dir: Optional[Path], name: str):
    if ref_dir is None:
        return None
    path = Path(ref_dir) / f"{name}.srt"
    return read_srt(path) if path.exists() else None


# ---------- fast mode: subtitle files ----------

def fast(srt_paths: List[Path], ref_dir: Optional[Path] = None, style: str = "default") -> dict:
    rows = []
    for path in map(Path, srt_paths):
        cues = read_srt(path)
        rows.append({"name": path.stem, "variant": "file",
                     **measure(cues, style=style, reference=_reference(ref_dir, path.stem))})
    return {"mode": "fast", "style": style, "max_cps": MAX_CPS, "limits": LIMITS[style], "rows": rows}


# ---------- full mode: clips through the app's engine ----------

def build_cues(segments: List[dict], style: str):
    """The cues the app makes from Whisper's segments (the same choice as app/main.py)."""
    words = [w for s in segments for w in s["words"]]
    if style == "vertical" and words:
        return build_vertical_cues(words)
    return build_default_cues(segments)


def _silence(path: Path, seconds: float = 1.0) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def full(clips: List[Path], ref_dir: Optional[Path] = None, style: str = "default", model: str = "fast",
         language: Optional[str] = None, engine=None, srt_dir: Optional[Path] = None) -> dict:
    """Each clip is transcribed once; its cues are measured without and with the onset correction
    (app/align.py), so both variants share the same Whisper output. srt_dir: also write the
    corrected cues of each clip there, as <name>.srt, to read them."""
    from app.align import snap_to_speech
    from app.audio import extract_wav
    if engine is None:
        from app.engine import Engine
        engine = Engine()

    rows = []
    run = {"device": None, "compute_type": None}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Load (and on the first run download) the model before any clock starts.
        warm = engine.transcribe(_silence(tmp / "warmup.wav"), model_choice=model, language=language or "en",
                                 task="transcribe")
        run = {"device": warm["device"], "compute_type": warm["compute_type"]}

        for clip in map(Path, clips):
            wav = tmp / "clip.wav"
            extract_wav(clip, wav)
            t0 = time.perf_counter()
            result = engine.transcribe(wav, model_choice=model, language=language, task="transcribe")
            transcribe_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            aligned = snap_to_speech(result["segments"], wav)
            align_s = time.perf_counter() - t1

            if srt_dir is not None:
                Path(srt_dir).mkdir(parents=True, exist_ok=True)
                (Path(srt_dir) / f"{clip.stem}.srt").write_text(to_srt(build_cues(aligned, style)),
                                                                encoding="utf-8")
            reference = _reference(ref_dir, clip.stem)
            audio_s = round(float(result["duration"]), 3)
            for variant, segments, wall in (("whisper", result["segments"], transcribe_s),
                                            ("onset correction", aligned, transcribe_s + align_s)):
                wall_s = round(wall, 3)
                rows.append({
                    "name": clip.stem, "variant": variant, "language": result["language"],
                    "audio_s": audio_s, "wall_s": wall_s,
                    "rtf": round(wall_s / audio_s, 4) if audio_s > 0 else None,
                    **measure(build_cues(segments, style), style=style, reference=reference),
                })
    return {"mode": "full", "style": style, "model": model, "language": language or "auto",
            "max_cps": MAX_CPS, "limits": LIMITS[style], "machine": platform.platform(), **run, "rows": rows}


# ---------- FLEURS mode: clips with known speech starts ----------

def parse_smi_memory(text: str) -> Optional[int]:
    """MiB in use on the first GPU, from nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits."""
    first = text.strip().split("\n")[0].strip() if text.strip() else ""
    return int(first) if first.isdigit() else None


def _smi_memory() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_smi_memory(out)


class GpuMemory:
    """Samples the GPU's used memory every interval seconds and keeps the highest value. nvidia-smi
    sees the whole card, so other programs on the GPU count too: the baseline is read before the
    model loads and the report gives the peak above it."""

    def __init__(self, interval: float = 0.1):
        self.interval, self.peak = interval, None
        self._stop = threading.Event()
        self._thread = None

    def read(self) -> Optional[int]:
        return _smi_memory()

    def start(self):
        self.peak = self.read()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.wait(self.interval):
            value = self.read()
            if value is not None and (self.peak is None or value > self.peak):
                self.peak = value

    def stop(self) -> Optional[int]:
        self._stop.set()
        if self._thread:
            self._thread.join()
        return self.peak


def _ms(seconds: Optional[float]) -> Optional[float]:
    return None if seconds is None else round(seconds * 1000, 1)


def bench(data: Path, model: str = "fast", languages: Optional[List[str]] = None, device: Optional[str] = None,
          max_clips: Optional[int] = None, engine=None, gpu_memory=True) -> dict:
    """Run the clips of data/clips/<lang>/ through the app's engine and measure them against their
    layout (eval/clips.py): error rates per utterance, start offsets of the first cue of each
    utterance without and with app/align.py, the line rules on all cues, speed and peak memory."""
    from app.align import snap_to_speech
    from eval import clips
    data = Path(data)
    languages = languages or sorted(p.name for p in (data / "clips").iterdir() if p.is_dir())
    if engine is None:
        from app.engine import Engine
        engine = Engine(detect_device=(lambda: "cpu")) if device == "cpu" else Engine()
    meter = GpuMemory() if gpu_memory is True else (gpu_memory or None)
    baseline = meter.read() if meter else None

    with tempfile.TemporaryDirectory() as tmp:
        warm = engine.transcribe(_silence(Path(tmp) / "warmup.wav"), model_choice=model, language=languages[0],
                                 task="transcribe")
    report = {"mode": "fleurs", "model": model, "device": warm["device"], "compute_type": warm["compute_type"],
              "machine": platform.platform(), "gpu_memory_baseline_mib": baseline,
              "max_cps": MAX_CPS, "languages": {}, "utterances": {}}
    devices = set()

    for lang in languages:
        lay_all = json.loads((data / "clips" / lang / "layout.json").read_text(encoding="utf-8"))
        names = sorted(lay_all)[:max_clips] if max_clips is not None else sorted(lay_all)
        utts, errors, silence = [], [], []
        cues = {"default": [], "vertical": []}
        audio_s = transcribe_s = align_s = 0.0
        if meter:
            meter.start()
        for name in names:
            lay, wav = lay_all[name], data / "clips" / lang / f"{name}.wav"
            for u in lay:
                u["window"] = tuple(u["window"])
            t0 = time.perf_counter()
            result = engine.transcribe(wav, model_choice=model, language=lang, task="transcribe")
            transcribe_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            aligned = snap_to_speech(result["segments"], wav)
            align_s += time.perf_counter() - t1
            devices.add(result["device"])
            with wave.open(str(wav)) as w:
                audio_s += w.getnframes() / w.getframerate()

            raw_cues, aligned_cues = build_cues(result["segments"], "default"), build_cues(aligned, "default")
            cues["default"] += aligned_cues
            cues["vertical"] += build_cues(aligned, "vertical")
            raw_off, aligned_off = clips.pair_starts(raw_cues, lay), clips.pair_starts(aligned_cues, lay)
            words = [w for seg in result["segments"] for w in seg["words"]]
            texts, in_silence = clips.assign_words(words, lay)
            silence += [w["text"].strip() for w in in_silence]
            for u, hyp, r, a in zip(lay, texts, raw_off, aligned_off):
                e = text_errors(u["text"], hyp, lang)
                errors.append(e)
                utts.append({"id": u["id"], "file": u["file"], "clip": name, "hyp": hyp,
                             "words": e["words"], "sub": e["sub"], "del": e["del"], "ins": e["ins"],
                             "chars": e["chars"], "char_edits": e["char_edits"],
                             "onset_clear": u.get("onset_clear", True),
                             "offset_raw_ms": _ms(r), "offset_aligned_ms": _ms(a)})
        peak = meter.stop() if meter else None

        def starts(key, only_clear=False):
            chosen = [u for u in utts if u["onset_clear"] or not only_clear]
            values = [None if u[key] is None else u[key] / 1000 for u in chosen]
            return {**offset_stats(values), "no_start": sum(v is None for v in values)}

        wall_s = transcribe_s + align_s
        report["languages"][lang] = {
            "utterances": len(utts),
            "clips": len(names),
            "text": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rates(errors).items()},
            "start_raw": starts("offset_raw_ms"),
            "start_aligned": starts("offset_aligned_ms"),
            "start_raw_clear": starts("offset_raw_ms", only_clear=True),
            "start_aligned_clear": starts("offset_aligned_ms", only_clear=True),
            "words_in_silence": silence,
            "lines": {style: measure(cues[style], style=style) for style in cues},
            "audio_s": round(audio_s, 2),
            "transcribe_s": round(transcribe_s, 2),
            "align_s": round(align_s, 2),
            "wall_s": round(wall_s, 2),
            "rtf": round(wall_s / audio_s, 4) if audio_s else None,
            "gpu_memory_peak_mib": peak,
            "gpu_memory_above_baseline_mib": (peak - baseline) if peak is not None and baseline is not None else None,
        }
        report["utterances"][lang] = utts
    report["devices_used"] = sorted(devices)
    return report


# ---------- output ----------

COLUMNS = [
    ("file", "name"), ("variant", "variant"), ("cues", "cues"),
    ("over lines", "over_line_limit"), (f"over {MAX_CPS} cps", "over_cps"), ("over duration", "over_duration"),
    ("start offset mean ms", "start_offset_ms_mean"), ("start offset median ms", "start_offset_ms_median"),
    ("signed mean ms", "start_offset_ms_signed_mean"), ("matched / ref", "matched"),
    ("wall s", "wall_s"), ("RTF", "rtf"),
]
SHARES = {"over_line_limit", "over_cps", "over_duration"}


def _cell(row: dict, key: str) -> str:
    value = row.get(key)
    if value is None:
        return "-"
    if key in SHARES:
        return f"{value * 100:.1f}%"
    if key == "matched":
        return f"{value} / {row['reference_cues']}"
    return str(value)


def to_markdown(report: dict) -> str:
    lines = ["| " + " | ".join(title for title, _ in COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    for row in report["rows"]:
        lines.append("| " + " | ".join(_cell(row, key) for _, key in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Measure the app's subtitles.")
    parser.add_argument("mode", choices=["fast", "full", "fleurs"])
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="SRT files (fast), clips (full) or the data folder of eval/fleurs.py (fleurs)")
    parser.add_argument("--ref-dir", type=Path, help="folder of reference SRT files with the same names")
    parser.add_argument("--style", choices=sorted(LIMITS), default="default")
    parser.add_argument("--model", default="fast", help="full mode: fast, balanced, turbo or best")
    parser.add_argument("--language", default="auto", help="full mode: a language code, or auto")
    parser.add_argument("--languages", nargs="+", help="fleurs mode: these languages only")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto", help="fleurs mode: cpu forces the CPU")
    parser.add_argument("--srt-dir", type=Path, help="full mode: write the corrected cues of each clip here")
    parser.add_argument("--max-clips", type=int, help="fleurs mode: the first N clips of each language")
    parser.add_argument("--json", type=Path, help="write the report here")
    parser.add_argument("--md", type=Path, help="write the Markdown table here")
    args = parser.parse_args(argv)

    if args.mode == "fleurs":
        report = bench(args.inputs[0], model=args.model, languages=args.languages,
                       device=None if args.device == "auto" else args.device, max_clips=args.max_clips)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        from eval.report import fleurs_table
        sys.stdout.write(fleurs_table([report]))
        return 0
    if args.mode == "fast":
        report = fast(args.inputs, ref_dir=args.ref_dir, style=args.style)
    else:
        language = None if args.language == "auto" else args.language
        report = full(args.inputs, ref_dir=args.ref_dir, style=args.style, model=args.model, language=language,
                      srt_dir=args.srt_dir)

    table = to_markdown(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md:
        args.md.write_text(table, encoding="utf-8")
    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
