"""eval/run_eval.py fleurs mode: clips with known speech starts, through a stand-in engine."""
import json

import pytest

from eval import clips, run_eval
from tests.test_eval_clips import utterance


class StubEngine:
    """Answers each clip with words placed where the layout says, 120 ms early, and one invented
    word in the first gap."""

    def __init__(self, lay, texts):
        self.lay, self.texts, self.calls = lay, texts, []

    def transcribe(self, wav, model_choice, language=None, task="transcribe", **kwargs):
        self.calls.append((model_choice, language))
        segments = []
        if len(self.calls) > 1:              # the first call is the warm-up
            for u, text in zip(self.lay, self.texts):
                tokens = text.split()
                start = u["onset"] - 0.12
                step = (u["end"] - start) / len(tokens)
                words = [{"text": " " + t, "start": start + i * step, "end": start + (i + 1) * step,
                          "probability": 0.9} for i, t in enumerate(tokens)]
                segments.append({"text": " " + text, "start": start, "end": u["end"], "words": words})
            gap = (self.lay[0]["end"] + self.lay[1]["onset"]) / 2
            segments.insert(1, {"text": " Thanks", "start": gap - 0.1, "end": gap + 0.1,
                                "words": [{"text": " Thanks", "start": gap - 0.1, "end": gap + 0.1,
                                           "probability": 0.3}]})
        return {"segments": segments, "language": language, "duration": 9.0, "device": "cuda",
                "compute_type": "float16"}


@pytest.fixture
def data(tmp_path):
    utts = [utterance(0.5, 1.5, seed=1), utterance(0.3, 1.2, seed=2)]
    samples, offsets = clips.build_clip(utts, gaps=[3.0])
    out = tmp_path / "clips" / "en"
    out.mkdir(parents=True)
    clips.write_wav(out / "clip_00.wav", samples)
    lay = clips.layout(offsets, [clips.speech_bounds(u) for u in utts], len(samples) / clips.RATE)
    texts = ["Hello there, my friend.", "Goodbye now."]
    for u, t, k in zip(lay, texts, range(2)):
        u.update(id=str(k), file=f"{k}.wav", text=t)
    (out / "layout.json").write_text(json.dumps({"clip_00": lay}), encoding="utf-8")
    return tmp_path, lay, texts


def test_bench_measures_text_starts_lines_and_speed(data):
    root, lay, texts = data
    engine = StubEngine(lay, texts)
    report = run_eval.bench(root, model="turbo", languages=["en"], engine=engine, gpu_memory=False)

    assert engine.calls[0] == ("turbo", "en") and engine.calls[1] == ("turbo", "en")
    assert report["mode"] == "fleurs" and report["model"] == "turbo"
    en = report["languages"]["en"]
    assert en["utterances"] == 2
    # the invented word is the only error: 1 insertion over 6 reference words
    assert en["text"]["ins"] == 1 and en["text"]["sub"] == 0 and en["text"]["del"] == 0
    assert en["text"]["wer"] == pytest.approx(1 / 6, abs=1e-4)
    assert en["words_in_silence"] == ["Thanks"]
    # Whisper's starts are 120 ms early; the cue in the gap pairs with the second utterance
    raw = en["start_raw"]
    assert raw["n"] == 2 and raw["no_start"] == 0
    assert raw["early_share"] == 1.0
    assert en["start_aligned"]["n"] == 2
    assert en["lines"]["default"]["cues"] >= 3
    assert en["audio_s"] > 0 and en["rtf"] == pytest.approx(en["wall_s"] / en["audio_s"], abs=0.002)
    assert report["device"] == "cuda" and report["devices_used"] == ["cuda"]

    utt = report["utterances"]["en"][0]
    assert utt["id"] == "0" and utt["hyp"].startswith("Hello there, my friend.")
    assert utt["offset_raw_ms"] == pytest.approx(-120, abs=1)


def test_bench_aligned_starts_move_toward_the_speech(data):
    root, lay, texts = data
    report = run_eval.bench(root, model="fast", languages=["en"], engine=StubEngine(lay, texts),
                            gpu_memory=False)
    first = report["utterances"]["en"][0]
    assert first["offset_aligned_ms"] > first["offset_raw_ms"]


def test_bench_can_stop_after_some_clips(data):
    root, lay, texts = data
    report = run_eval.bench(root, model="fast", languages=["en"], engine=StubEngine(lay, texts),
                            gpu_memory=False, max_clips=0)
    assert report["languages"]["en"]["utterances"] == 0


def test_nvidia_smi_memory_parsing():
    assert run_eval.parse_smi_memory("1234\n") == 1234
    assert run_eval.parse_smi_memory("1234\n567\n") == 1234     # the first GPU
    assert run_eval.parse_smi_memory("") is None
    assert run_eval.parse_smi_memory("[N/A]") is None
