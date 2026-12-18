"""The translation models: which ones a language pair needs, loading them once, and translating lists."""
import threading
from types import SimpleNamespace

import pytest

from app import translation
from app.subtitles import Cue
from app.translation import (FROM_ENGLISH, MODEL_FILES, SOURCES, TARGETS, TO_ENGLISH, Cancelled,
                             TranslationError, Translator, detokenize, route, translate_cues)

CORE = ("en", "nl", "fr", "de", "tr")


# ---------- which models ----------

@pytest.mark.parametrize("source", CORE)
@pytest.mark.parametrize("target", CORE)
def test_every_direction_between_the_five_main_languages_has_a_route(source, target):
    steps = route(source, target)
    if source == target:
        assert steps == []
    else:
        assert 1 <= len(steps) <= (1 if "en" in (source, target) else 2)


def test_two_other_languages_go_through_english():
    assert route("fr", "tr") == [(TO_ENGLISH["fr"], None), FROM_ENGLISH["tr"]]
    assert route("nl", "tr") == [("opus-mt-tc-big-gmw-gmw", ">>eng<<"), FROM_ENGLISH["tr"]]


def test_dutch_and_german_go_straight_to_each_other_with_one_model():
    assert route("nl", "de") == [("opus-mt-tc-big-gmw-gmw", ">>deu<<")]
    assert route("de", "en") == [("opus-mt-tc-big-gmw-gmw", ">>eng<<")]


def test_a_model_that_writes_several_languages_gets_the_language_token():
    assert route("en", "pt") == [("opus-mt-tc-big-en-pt", ">>por<<")]


def test_a_language_without_a_model_says_so():
    with pytest.raises(TranslationError):
        route("en", "xx")
    with pytest.raises(TranslationError):
        route("xx", "en")


def test_the_language_lists_hold_every_model_language_and_english():
    assert "en" in SOURCES and "en" in TARGETS
    assert set(TO_ENGLISH) <= set(SOURCES) and set(FROM_ENGLISH) <= set(TARGETS)
    assert len(TARGETS) >= 30


def test_languages_whose_only_model_gives_bad_text_are_not_offered():
    assert "ko" not in TARGETS and not {"oc", "fo"} & set(SOURCES)
    assert TO_ENGLISH["ko"] == "opus-mt-ko-en"      # the larger Korean model writes nothing usable


def test_every_model_name_is_a_helsinki_nlp_opus_mt_name():
    for name in translation.MODELS:
        assert name.startswith("opus-mt-")


def test_pieces_become_text_again():
    assert detokenize(["▁Merhaba", "▁dün", "ya", "."]) == "Merhaba dünya."
    assert detokenize([">>tur<<", "▁Hi", "</s>"]) == "Hi"


# ---------- the translator ----------

class FakeModel:
    def __init__(self, path):
        self.path = path
        self.batches = []

    def translate_batch(self, batch, **options):
        self.batches.append(batch)
        self.options = options
        name = self.path.rsplit("/", 1)[-1]
        return [SimpleNamespace(hypotheses=[["▁" + name] + [t for t in tokens if t != "</s>"]])
                for tokens in batch]


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(tokens=["▁" + w for w in text.split()])


def make(tmp_path, **kwargs):
    built, downloads = [], []

    def factory(path):
        model = FakeModel(path)
        built.append(model)
        return model

    def download(name, on_progress):
        downloads.append(name)
        on_progress(0.5)
        return f"/hub/{name}"

    kwargs.setdefault("download", download)
    t = Translator(models_dir=tmp_path / "translation", model_factory=factory,
                   tokenizer_factory=lambda path: FakeTokenizer(), **kwargs)
    return t, built, downloads


def test_each_step_runs_its_model_in_turn(tmp_path):
    t, built, _ = make(tmp_path)
    out = t.translate(["Bonjour"], "fr", "tr")
    assert out == [f"{FROM_ENGLISH['tr'][0]} {TO_ENGLISH['fr']} Bonjour"]
    assert [m.path.rsplit("/", 1)[-1] for m in built] == [TO_ENGLISH["fr"], FROM_ENGLISH["tr"][0]]


def test_the_language_token_and_the_end_mark_go_into_the_source(tmp_path):
    t, built, _ = make(tmp_path)
    t.translate(["Hi there"], "en", "pt")
    assert built[0].batches[0][0] == [">>por<<", "▁Hi", "▁there", "</s>"]


def test_the_model_may_not_write_unknown_pieces(tmp_path):
    t, built, _ = make(tmp_path)        # they are dropped from the text, and a word is lost
    t.translate(["Hi there"], "en", "ro")
    assert built[0].options["disable_unk"] is True


def test_a_model_is_loaded_once(tmp_path):
    t, built, downloads = make(tmp_path)
    t.translate(["a"], "en", "tr")
    t.translate(["b"], "en", "tr")
    assert len(built) == 1 and len(downloads) == 1
    t.clear()
    t.translate(["c"], "en", "tr")
    assert len(built) == 2


def test_a_model_in_the_models_folder_is_used_before_any_download(tmp_path):
    name = FROM_ENGLISH["tr"][0]
    folder = tmp_path / "translation" / name
    folder.mkdir(parents=True)
    for f in (*MODEL_FILES, "shared_vocabulary.json"):
        (folder / f).write_text("x")
    t, built, downloads = make(tmp_path)
    t.translate(["a"], "en", "tr")
    assert downloads == [] and built[0].path == str(folder)


def test_a_half_copied_model_folder_is_not_used(tmp_path):
    name = FROM_ENGLISH["tr"][0]
    folder = tmp_path / "translation" / name
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    t, _, downloads = make(tmp_path)
    t.translate(["a"], "en", "tr")
    assert downloads == [name]


def test_a_failed_download_says_an_internet_connection_is_needed(tmp_path):
    def offline(name, on_progress):
        raise OSError("no network")
    t, _, _ = make(tmp_path, download=offline)
    with pytest.raises(TranslationError, match="internet connection"):
        t.translate(["a"], "en", "tr")


def test_progress_runs_over_both_steps_to_the_end(tmp_path):
    t, _, _ = make(tmp_path)
    seen = []
    t.translate([f"s{i}" for i in range(40)], "fr", "tr", on_progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0)
    assert any(0.4 < p <= 0.5 for p in seen)


def test_download_progress_is_passed_on(tmp_path):
    t, _, _ = make(tmp_path)
    seen = []
    t.translate(["a"], "en", "tr", on_download=seen.append)
    assert seen == [0.5]


def test_a_translation_can_be_cancelled(tmp_path):
    t, _, _ = make(tmp_path)
    with pytest.raises(Cancelled):
        t.translate(["a"] * 40, "en", "tr", should_cancel=lambda: True)


def test_the_same_language_is_returned_as_it_is(tmp_path):
    t, built, _ = make(tmp_path)
    assert t.translate(["Hello"], "en", "en") == ["Hello"]
    assert built == []


def test_cues_are_translated_sentence_by_sentence(tmp_path):
    t, built, _ = make(tmp_path)
    words = [{"text": " Hello", "start": 0.0, "end": 0.5}, {"text": " there.", "start": 0.5, "end": 1.0},
             {"text": " Bye.", "start": 2.0, "end": 2.5}]
    cues = [Cue(0.0, 1.0, "Hello there.", words[:2]), Cue(2.0, 2.5, "Bye.", words[2:])]
    out = translate_cues(cues, "en", "tr", "default", t)
    assert built[0].batches[0] == [["▁Hello", "▁there.", "</s>"], ["▁Bye.", "</s>"]]
    assert [c.start for c in out] == [0.0, 2.0]
    assert out[0].text.endswith("Hello there.")


# ---------- the download ----------

def fake_hub(monkeypatch, root, files, on_disk=False):
    """snapshot_download that writes these files; returns the options of every call to the hub."""
    import huggingface_hub
    calls = []

    def snapshot_download(repo, local_files_only=False, **options):
        calls.append(options)
        if local_files_only and not on_disk:
            raise OSError("not on disk")
        for f in files:
            (root / "m").mkdir(parents=True, exist_ok=True)
            (root / "m" / f).write_text("x")
        return str(root)

    class Api:
        def model_info(self, repo, **options):
            calls.append(options)
            return SimpleNamespace(siblings=[])
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    return calls


WHOLE = ("model.bin", "config.json", "source.json", "shared_vocabulary.json")


def test_every_hub_call_names_the_pinned_revision(tmp_path, monkeypatch):
    calls = fake_hub(monkeypatch, tmp_path, WHOLE)
    assert translation._default_download("m", lambda f: None) == str(tmp_path / "m")
    assert len(calls) == 3 and all(c["revision"] == translation.TRANSLATION_REVISION for c in calls)
    assert len(translation.TRANSLATION_REVISION) == 40


def test_a_model_without_its_vocabulary_is_not_complete(tmp_path, monkeypatch):
    calls = fake_hub(monkeypatch, tmp_path, WHOLE[:3], on_disk=True)
    with pytest.raises(OSError, match="not complete"):
        translation._default_download("m", lambda f: None)
    assert len(calls) == 3              # what was on disk was not enough, so it was downloaded again


def test_a_source_and_a_target_vocabulary_are_both_needed(tmp_path):
    for f in (*MODEL_FILES, "source_vocabulary.json"):
        (tmp_path / f).write_text("x")
    assert not translation.model_complete(tmp_path)
    (tmp_path / "target_vocabulary.json").write_text("x")
    assert translation.model_complete(tmp_path)


def test_clear_does_not_wait_for_a_download(tmp_path):
    started, gate = threading.Event(), threading.Event()

    def slow(name, on_progress):
        started.set()
        gate.wait(10)
        return f"/hub/{name}"
    t, _, _ = make(tmp_path, download=slow)
    worker = threading.Thread(target=t.translate, args=(["a"], "en", "tr"))
    worker.start()
    assert started.wait(5)
    clear = threading.Thread(target=t.clear)
    clear.start()
    clear.join(timeout=2)
    hung = clear.is_alive()
    gate.set()
    worker.join()
    clear.join()
    assert not hung
