"""Does decoding in batches (the app's GPU path) lose words that one window at a time keeps?

    python -m eval.batch_check DATA turbo > eval/results/batch-check.json

Runs the same clips both ways with the same model and options as app/engine.py and gives WER and
deleted words per clip. The clips are the ones where the turbo run lost openings."""
import json
import sys
from pathlib import Path

from eval import clips
from eval.metrics import rates, text_errors

CLIPS = [("en", "clip_02"), ("nl", "clip_04"), ("fr", "clip_00"), ("tr", "clip_05")]


def check(engine, data: Path, model: str = "turbo", device: str = "cuda", which=CLIPS) -> dict:
    out = {}
    loaded, _ = engine._load(model, device, None)
    for lang, name in which:
        lay = json.loads((Path(data) / "clips" / lang / "layout.json").read_text(encoding="utf-8"))[name]
        for u in lay:
            u["window"] = tuple(u["window"])
        wav = str(Path(data) / "clips" / lang / f"{name}.wav")
        options = dict(task="transcribe", language=lang, word_timestamps=True, vad_filter=True,
                       language_detection_segments=4)
        for mode in ("batched", "one window"):
            if mode == "batched":
                segments, _ = engine._batched(loaded).transcribe(wav, batch_size=8, without_timestamps=False,
                                                                 **options)
            else:
                segments, _ = loaded.transcribe(wav, **options)
            words = [{"text": w.word, "start": w.start, "end": w.end} for s in segments for w in (s.words or [])]
            texts, _ = clips.assign_words(words, lay)
            r = rates([text_errors(u["text"], t, lang) for u, t in zip(lay, texts)])
            out[f"{lang} {name} {mode}"] = {"words": r["words"], "wer": round(r["wer"], 4), "del": r["del"],
                                            "ins": r["ins"], "sub": r["sub"]}
    return out


if __name__ == "__main__":
    from app.engine import Engine
    e = Engine()
    device = e.device                     # also loads the CUDA libraries
    json.dump({"model": sys.argv[2], "device": device, "clips": check(e, Path(sys.argv[1]), sys.argv[2], device)},
              sys.stdout, indent=1)
    sys.stdout.write("\n")
