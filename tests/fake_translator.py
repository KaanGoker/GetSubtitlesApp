"""A stand-in for app.translation.Translator, so tests need no translation model."""
import threading

from app.translation import Cancelled, TranslationError


class FakeTranslator:
    """Writes "(tr) Hello there." for a sentence into Turkish. Class attributes steer it."""

    sources = ["de", "en", "fr", "nl", "tr"]
    targets = ["de", "en", "fr", "nl", "tr"]
    calls = []          # (texts, source, target) of every call
    gate = None         # a threading.Event the translation waits for
    fail = None         # a message: the translation fails with it

    @classmethod
    def reset(cls):
        cls.calls, cls.gate, cls.fail = [], None, None

    def languages(self):
        return {"sources": list(self.sources), "targets": list(self.targets)}

    def clear(self):
        pass

    def translate(self, texts, source, target, *, on_progress=None, on_download=None, should_cancel=None):
        FakeTranslator.calls.append((list(texts), source, target))
        if on_download:
            on_download(1.0)
        if FakeTranslator.gate is not None:
            while not FakeTranslator.gate.wait(0.02):
                if should_cancel and should_cancel():
                    raise Cancelled()
        if FakeTranslator.fail:
            raise TranslationError(FakeTranslator.fail)
        if on_progress:
            on_progress(1.0)
        return [f"({target}) {t}" for t in texts]
