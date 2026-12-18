"""Run one model of the app over a test set and keep what it wrote, how long it took and how
much graphics memory it used. Runs in the app's own environment (faster-whisper, no torch).

    heavy -m 10G -- python -m eval.flemish.transcribe --manifest set.jsonl --model flemish \
        --models-dir DIR --out out.json

The manifest has one JSON object a line: {"id", "audio" (16 kHz mono wav), "text", ...}.
Every model gets the language given (nl by default), so all of them do the same task.
"""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from app.align import snap_to_speech
from app.engine import Engine
from app.subtitles import build_default_cues

from eval.metrics import measure


def gpu_used_mib():
    """Graphics memory in use on the first GPU, in MiB; None without nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:
        return None


class PeakMemory:
    """Polls the GPU's used memory in the background and keeps the highest value."""

    def __init__(self, every_s=0.1):
        self.peak, self._every, self._stop = None, every_s, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            used = gpu_used_mib()
            if used is not None:
                self.peak = used if self.peak is None else max(self.peak, used)
            self._stop.wait(self._every)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def word_checks(segments, duration):
    """Plain sanity checks on word times: each word ends after it starts, words follow each other,
    no word is longer than 3 s, none ends past the audio."""
    words = [w for s in segments for w in s["words"]]
    return {
        "words": len(words),
        "zero_or_negative": sum(1 for w in words if w["end"] <= w["start"]),
        "out_of_order": sum(1 for a, b in zip(words, words[1:]) if b["start"] < a["start"] - 1e-6),
        "longer_than_3s": sum(1 for w in words if w["end"] - w["start"] > 3.0),
        "past_the_end": sum(1 for w in words if w["end"] > duration + 0.05),
    }


def onset_shifts(before, after):
    """How far app/align.py moved each word start, in ms (0 for words it left alone)."""
    a = [w["start"] for s in before for w in s["words"]]
    b = [w["start"] for s in after for w in s["words"]]
    return [round((y - x) * 1000, 1) for x, y in zip(a, b)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--models-dir", type=Path)
    ap.add_argument("--language", default="nl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    items = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        items = items[:args.limit]
    engine = Engine(models_dir=args.models_dir) if args.models_dir else Engine()
    language = None if args.language == "auto" else args.language

    before_load = gpu_used_mib()
    clips = []
    with PeakMemory() as peak:
        t0 = time.perf_counter()
        warm = engine.transcribe(items[0]["audio"], model_choice=args.model, language=language, task="transcribe")
        load_s = time.perf_counter() - t0
        for item in items:
            t0 = time.perf_counter()
            result = engine.transcribe(item["audio"], model_choice=args.model, language=language,
                                       task="transcribe")
            wall = time.perf_counter() - t0
            aligned = snap_to_speech(result["segments"], Path(item["audio"]))
            clips.append({
                "id": item["id"], "reference": item["text"], "audio_s": result["duration"], "wall_s": wall,
                "hypothesis": "".join(s["text"] for s in result["segments"]).strip(),
                "language": result["language"], "segments": result["segments"],
                "rules": measure(build_default_cues(aligned)),
                "words": word_checks(result["segments"], result["duration"]),
                "onset_shift_ms": onset_shifts(result["segments"], aligned),
            })
            if len(clips) % 25 == 0:
                print(f"{len(clips)} of {len(items)} clips", flush=True)
    out = {
        "manifest": str(args.manifest), "model": args.model, "language": args.language,
        "device": warm["device"], "compute_type": warm["compute_type"], "first_run_s": round(load_s, 2),
        "gpu_used_before_mib": before_load, "gpu_peak_mib": peak.peak,
        "audio_s": round(sum(c["audio_s"] for c in clips), 2), "wall_s": round(sum(c["wall_s"] for c in clips), 2),
        "clips": clips,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.model}: {len(clips)} clips, audio {out['audio_s']} s, wall {out['wall_s']} s, "
          f"GPU {before_load} -> peak {peak.peak} MiB")


if __name__ == "__main__":
    main()
