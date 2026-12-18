"""eval/batch_check.py with the fake model: both modes run with the app's options."""
import json

from app.engine import Engine
from eval import batch_check
from tests.fakes import FakeBatched, FakeWhisper


def test_batch_check_runs_both_modes(tmp_path):
    FakeWhisper.segments = [("Hello there.", 1.0, 2.0)]
    d = tmp_path / "clips" / "en"
    d.mkdir(parents=True)
    (d / "clip_00.wav").write_bytes(b"")
    lay = [{"onset": 1.0, "end": 2.0, "window": [0.0, 3.0], "text": "Hello there."}]
    (d / "layout.json").write_text(json.dumps({"clip_00": lay}), encoding="utf-8")
    engine = Engine(model_factory=FakeWhisper, detect_device=lambda: "cpu", models_dir=tmp_path / "m",
                    download=lambda size, on_progress: size, batched_factory=FakeBatched)
    out = batch_check.check(engine, tmp_path, "fast", "cpu", which=[("en", "clip_00")])
    assert out["en clip_00 batched"]["wer"] == 0.0 and out["en clip_00 one window"]["wer"] == 0.0
    assert [c.get("batched", False) for c in FakeWhisper.calls] == [True, False]
    assert all(c["word_timestamps"] and c["vad_filter"] for c in FakeWhisper.calls)
