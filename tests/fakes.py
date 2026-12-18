"""A stand-in for faster_whisper.WhisperModel, so tests need no model files."""
from types import SimpleNamespace


SURE = 0.95     # the probability of a word the fake model is sure of


def fake_segment(text, start, end, probabilities=None):
    """probabilities: word -> probability for the words the model is less sure of."""
    tokens = text.split()
    step = (end - start) / max(len(tokens), 1)
    words = [
        SimpleNamespace(word=" " + t, start=start + i * step, end=start + (i + 1) * step,
                        probability=(probabilities or {}).get(t, SURE))
        for i, t in enumerate(tokens)
    ]
    return SimpleNamespace(text=" " + text, start=start, end=end, words=words)


DEFAULT_SEGMENTS = [("Hello there.", 0.0, 1.0), ("This is a test.", 1.0, 2.0)]


class FakeWhisper:
    """Records how it was built and called. Class attributes steer its failures."""

    built = []            # (model_id, device, compute_type) of every construction attempt
    calls = []            # kwargs of every transcribe call
    fail_compute_types = set()   # constructing with one of these raises
    fail_on_device = set()       # transcribing on one of these raises while decoding
    segments = DEFAULT_SEGMENTS
    language = "en"
    probabilities = {}           # word -> probability; every other word gets SURE
    fail_message = "Could not load library cudnn_ops64_9.dll"
    fail_times = None            # how many runs fail on fail_on_device; None: every run

    @classmethod
    def reset(cls):
        cls.built, cls.calls = [], []
        cls.fail_compute_types, cls.fail_on_device = set(), set()
        cls.segments, cls.language = DEFAULT_SEGMENTS, "en"
        cls.probabilities = {}
        cls.fail_message, cls.fail_times = "Could not load library cudnn_ops64_9.dll", None

    def __init__(self, model_id, device="cpu", compute_type="default"):
        FakeWhisper.built.append((model_id, device, compute_type))
        if compute_type in FakeWhisper.fail_compute_types:
            raise ValueError(f"compute type {compute_type} is not supported")
        self.model_id, self.device = model_id, device

    def transcribe(self, path, **kwargs):
        FakeWhisper.calls.append({"model_id": self.model_id, "device": self.device, **kwargs})
        duration = max(end for _, _, end in FakeWhisper.segments)
        info = SimpleNamespace(
            language=kwargs.get("language") or FakeWhisper.language,
            language_probability=0.97,
            duration=duration,
        )

        fails = self.device in FakeWhisper.fail_on_device and FakeWhisper.fail_times != 0
        if fails and FakeWhisper.fail_times is not None:
            FakeWhisper.fail_times -= 1

        def generate():
            for text, start, end in FakeWhisper.segments:
                if fails:
                    raise RuntimeError(FakeWhisper.fail_message)
                yield fake_segment(text, start, end, FakeWhisper.probabilities)

        return generate(), info


class FakeBatched:
    """A stand-in for faster_whisper.BatchedInferencePipeline around a fake model."""

    def __init__(self, model):
        self.model = model

    def transcribe(self, path, batch_size=8, **kwargs):
        result = self.model.transcribe(path, **kwargs)
        FakeWhisper.calls[-1].update(batched=True, batch_size=batch_size)
        return result
