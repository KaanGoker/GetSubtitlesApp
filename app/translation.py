"""Translation of finished subtitles on this computer, with OPUS-MT models run by CTranslate2.

The models are the Helsinki-NLP OPUS-MT models (Apache-2.0 and CC-BY-4.0), converted to
CTranslate2 with int8 weights (tools/convert_translation_models.py). Each one is a folder named as
the model is named on Hugging Face, with model.bin, its vocabulary and source.json, the
SentencePiece model of its source language as a `tokenizers` file. A folder in the app's models
folder (models/translation/<name>) is used first; otherwise it is downloaded once from
TRANSLATION_REPO, where each model is a folder of its own.

Every language goes to and comes from English. Between two other languages the text goes through
English (Dutch to Turkish: Dutch to English, then English to Turkish), unless one model does the
pair directly.
"""
import re
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from app.retime import NO_SPACES, build_translated_cues, join_sentences
from app.subtitles import Cue

TRANSLATION_REPO = "KaanGoker/getsubtitles-translation"
TRANSLATION_REVISION = "e28749bb09ebaede74b42b89aa0a2ea2a00cb281"     # the commit the app was tested with
MODEL_FILES = ("model.bin", "config.json", "source.json")       # and a vocabulary, see model_complete

# The model that brings a language to English. Occitan and Faroese are left out:
# their models get simple sentences wrong.
TO_ENGLISH: Dict[str, str] = {
    "de": "opus-mt-tc-big-gmw-gmw", "nl": "opus-mt-tc-big-gmw-gmw",
    "fr": "opus-mt-tc-big-fr-en", "tr": "opus-mt-tc-big-tr-en",
    "es": "opus-mt-es-en", "it": "opus-mt-tc-big-it-en", "pt": "opus-mt-ROMANCE-en", "ro": "opus-mt-ROMANCE-en",
    "ca": "opus-mt-tc-big-cat_oci_spa-en",
    "ru": "opus-mt-tc-big-zle-en", "uk": "opus-mt-tc-big-zle-en", "be": "opus-mt-tc-big-zle-en",
    "pl": "opus-mt-tc-big-zlw-en", "cs": "opus-mt-tc-big-zlw-en", "sk": "opus-mt-tc-big-zlw-en",
    "da": "opus-mt-tc-big-gmq-en", "sv": "opus-mt-tc-big-gmq-en", "no": "opus-mt-tc-big-gmq-en",
    "nn": "opus-mt-tc-big-gmq-en", "is": "opus-mt-tc-big-gmq-en",
    "fi": "opus-mt-tc-big-fi-en", "hu": "opus-mt-tc-big-hu-en", "et": "opus-mt-tc-big-et-en",
    "lv": "opus-mt-tc-big-lv-en", "lt": "opus-mt-tc-big-lt-en", "el": "opus-mt-tc-big-el-en",
    "bg": "opus-mt-tc-big-bg-en", "hr": "opus-mt-tc-big-zls-en", "bs": "opus-mt-tc-big-zls-en",
    "sr": "opus-mt-tc-big-zls-en", "sl": "opus-mt-tc-big-zls-en", "mk": "opus-mt-tc-big-zls-en",
    "ar": "opus-mt-tc-big-ar-en", "he": "opus-mt-tc-big-he-en", "ko": "opus-mt-ko-en",
    "zh": "opus-mt-zh-en", "ja": "opus-mt-ja-en", "vi": "opus-mt-vi-en", "id": "opus-mt-id-en",
    "hi": "opus-mt-hi-en", "af": "opus-mt-af-en",
}

# The model that brings English to a language, and the token that picks the language when one
# model writes several (Marian reads it as the first word of the source). Korean is left out:
# the only model into Korean writes unrelated words.
FROM_ENGLISH: Dict[str, Tuple[str, Optional[str]]] = {
    "de": ("opus-mt-tc-big-gmw-gmw", ">>deu<<"), "nl": ("opus-mt-tc-big-gmw-gmw", ">>nld<<"),
    "fr": ("opus-mt-tc-big-en-fr", None), "tr": ("opus-mt-tc-big-en-tr", None),
    "es": ("opus-mt-tc-big-en-es", None), "it": ("opus-mt-tc-big-en-it", None),
    "pt": ("opus-mt-tc-big-en-pt", ">>por<<"), "ro": ("opus-mt-tc-big-en-ro", ">>ron<<"),
    "ca": ("opus-mt-tc-big-en-cat_oci_spa", ">>cat<<"),
    "ru": ("opus-mt-tc-big-en-zle", ">>rus<<"), "uk": ("opus-mt-tc-big-en-zle", ">>ukr<<"),
    "be": ("opus-mt-tc-big-en-zle", ">>bel<<"),
    "pl": ("opus-mt-en-zlw", ">>pol<<"),
    "cs": ("opus-mt-tc-big-en-ces_slk", ">>ces<<"), "sk": ("opus-mt-tc-big-en-ces_slk", ">>slk<<"),
    "da": ("opus-mt-tc-big-en-gmq", ">>dan<<"), "sv": ("opus-mt-tc-big-en-gmq", ">>swe<<"),
    "no": ("opus-mt-tc-big-en-gmq", ">>nob<<"), "nn": ("opus-mt-tc-big-en-gmq", ">>nno<<"),
    "is": ("opus-mt-tc-big-en-gmq", ">>isl<<"),
    "fi": ("opus-mt-tc-big-en-fi", None), "hu": ("opus-mt-tc-big-en-hu", None),
    "et": ("opus-mt-tc-big-en-et", ">>est<<"), "lv": ("opus-mt-tc-big-en-lv", ">>lav<<"),
    "lt": ("opus-mt-tc-big-en-lt", None), "el": ("opus-mt-tc-big-en-el", None),
    "bg": ("opus-mt-tc-big-en-bg", None),
    "hr": ("opus-mt-en-zls", ">>hrv<<"), "bs": ("opus-mt-en-zls", ">>bos_Latn<<"),
    "sr": ("opus-mt-en-zls", ">>srp_Cyrl<<"), "sl": ("opus-mt-en-zls", ">>slv<<"),
    "mk": ("opus-mt-en-zls", ">>mkd<<"),
    "ar": ("opus-mt-tc-big-en-ar", ">>ara<<"), "he": ("opus-mt-en-he", None),
    "zh": ("opus-mt-en-zh", ">>cmn_Hans<<"),
    "vi": ("opus-mt-en-vi", ">>vie<<"), "id": ("opus-mt-en-id", None), "hi": ("opus-mt-en-hi", None),
    "af": ("opus-mt-en-af", None),
}

# Pairs one model does without going through English: (source, target) -> (model, token).
# The West Germanic model writes English, German and Dutch from each other; it needs the token
# for English too, so its way to English is here and not in TO_ENGLISH alone.
GMW = "opus-mt-tc-big-gmw-gmw"
DIRECT: Dict[Tuple[str, str], Tuple[str, Optional[str]]] = {
    ("de", "en"): (GMW, ">>eng<<"), ("nl", "en"): (GMW, ">>eng<<"),
    ("de", "nl"): (GMW, ">>nld<<"), ("nl", "de"): (GMW, ">>deu<<"),
}

SOURCES = sorted({"en", *TO_ENGLISH})
TARGETS = sorted({"en", *FROM_ENGLISH})
MODELS = sorted({*TO_ENGLISH.values(), *(m for m, _ in FROM_ENGLISH.values()),
                 *(m for m, _ in DIRECT.values())})

BATCH = 16          # sentences translated at once
BEAM_SIZE = 4


class TranslationError(Exception):
    """A message that can be shown to the user as it is."""


class Cancelled(Exception):
    """The caller asked to stop this translation."""


def route(source: str, target: str) -> List[Tuple[str, Optional[str]]]:
    """The models from one language to another: [(model, token)], one or two steps."""
    if source == target:
        return []
    if (source, target) in DIRECT:
        return [DIRECT[(source, target)]]
    steps = []
    if source != "en":
        if source not in TO_ENGLISH:
            raise TranslationError("Translation from this language is not available.")
        steps.append(DIRECT.get((source, "en"), (TO_ENGLISH[source], None)))
    if target != "en":
        if target not in FROM_ENGLISH:
            raise TranslationError("Translation into this language is not available.")
        steps.append(FROM_ENGLISH[target])
    return steps


def model_complete(folder: Path) -> bool:
    """Every file CTranslate2 and the tokenizer need: MODEL_FILES, and one vocabulary for both
    languages or one for each."""
    def vocabulary(side: str) -> bool:
        return any(folder.glob(f"{side}_vocabulary.*"))
    return (all((folder / f).is_file() for f in MODEL_FILES)
            and (vocabulary("shared") or (vocabulary("source") and vocabulary("target"))))


def _watch_download(name: str, on_progress: Callable[[float], None], stop: threading.Event) -> None:
    """Report how much of the model is on disk while it downloads."""
    try:
        from huggingface_hub import HfApi, constants
        files = HfApi().model_info(TRANSLATION_REPO, revision=TRANSLATION_REVISION, files_metadata=True).siblings
        total = sum(f.size or 0 for f in files if f.rfilename.startswith(name + "/"))
        blobs = Path(constants.HF_HUB_CACHE) / f"models--{TRANSLATION_REPO.replace('/', '--')}" / "blobs"
    except Exception as e:
        print(f"[GETSUBTITLES] No download progress to show: {e!r}")
        return
    if not total:
        return

    def on_disk():
        return sum(f.stat().st_size for f in blobs.iterdir() if f.is_file()) if blobs.is_dir() else 0

    start = on_disk()
    while not stop.wait(0.5):
        try:
            have = on_disk() - start
        except OSError:
            have = 0
        on_progress(max(0.0, min(have / total, 0.99)))


def _default_download(name: str, on_progress: Callable[[float], None]) -> str:
    """The folder of a translation model, downloaded from the Hugging Face hub when it is not on disk yet."""
    from huggingface_hub import snapshot_download
    try:
        root = snapshot_download(TRANSLATION_REPO, revision=TRANSLATION_REVISION,
                                 allow_patterns=[f"{name}/*"], local_files_only=True)
        if model_complete(Path(root) / name):
            return str(Path(root) / name)
    except Exception:
        pass                        # not downloaded yet
    stop = threading.Event()
    watcher = threading.Thread(target=_watch_download, args=(name, on_progress, stop), daemon=True)
    watcher.start()
    try:
        root = snapshot_download(TRANSLATION_REPO, revision=TRANSLATION_REVISION, allow_patterns=[f"{name}/*"])
    finally:
        stop.set()
        watcher.join(timeout=2)
    if not model_complete(Path(root) / name):
        raise OSError(f"The download of {name} is not complete.")
    on_progress(1.0)
    return str(Path(root) / name)


def _default_factory(path: str):
    import ctranslate2
    return ctranslate2.Translator(path, device="cpu", compute_type="int8")


def _default_tokenizer(path: str):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(path) / "source.json"))


_LANGUAGE_TOKEN = re.compile(r">>\S+?<<")


def detokenize(tokens: List[str]) -> str:
    """SentencePiece pieces back to text: the piece mark is a space."""
    text = "".join(t for t in tokens if not _LANGUAGE_TOKEN.fullmatch(t) and t not in ("</s>", "<unk>", "<pad>"))
    return " ".join(text.replace("▁", " ").split())


class Translator:
    """Loads the models it needs, once, and translates lists of sentences.
    The models run on the processor: they are small, and the graphics card stays free for Whisper."""

    def __init__(self, models_dir: Optional[Path] = None,
                 download: Callable[[str, Callable[[float], None]], str] = _default_download,
                 model_factory: Callable = _default_factory,
                 tokenizer_factory: Callable = _default_tokenizer):
        self.models_dir = Path(models_dir) if models_dir else None
        self._download = download
        self._factory = model_factory
        self._tokenizer = tokenizer_factory
        self._cache: Dict[str, tuple] = {}
        self._lock = threading.Lock()           # the cache
        self._load_lock = threading.Lock()      # one load at a time; a download holds it for minutes

    def languages(self) -> dict:
        return {"sources": SOURCES, "targets": TARGETS}

    def supports(self, source: str, target: str) -> bool:
        try:
            route(source, target)
            return True
        except TranslationError:
            return False

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def _load(self, name: str, on_download: Callable[[float], None]):
        with self._load_lock:
            with self._lock:
                if name in self._cache:
                    return self._cache[name]
            local = self.models_dir / name if self.models_dir else None
            if local and model_complete(local):
                path = str(local)
            else:
                try:
                    path = self._download(name, on_download)
                except Exception as e:
                    raise TranslationError(f"The translation model could not be downloaded. The first "
                                           f"translation into a language needs an internet connection. ({e})")
            print(f"[GETSUBTITLES] Loading translation model '{path}'")
            loaded = (self._factory(path), self._tokenizer(path))
            with self._lock:
                self._cache[name] = loaded
            return loaded

    def translate(self, texts: List[str], source: str, target: str, *,
                  on_progress: Optional[Callable[[float], None]] = None,
                  on_download: Optional[Callable[[float], None]] = None,
                  should_cancel: Optional[Callable[[], bool]] = None) -> List[str]:
        steps = route(source, target)
        if not steps or not texts:
            return list(texts)
        for n, (name, token) in enumerate(steps):
            model, tokenizer = self._load(name, on_download or (lambda fraction: None))
            out = []
            for i in range(0, len(texts), BATCH):
                if should_cancel and should_cancel():
                    raise Cancelled()
                batch = [([token] if token else []) + tokenizer.encode(t, add_special_tokens=False).tokens + ["</s>"]
                         for t in texts[i:i + BATCH]]
                results = model.translate_batch(batch, beam_size=BEAM_SIZE, max_decoding_length=256,
                                                disable_unk=True)
                out += [detokenize(r.hypotheses[0]) for r in results]
                if on_progress:
                    on_progress((n + min(i + BATCH, len(texts)) / len(texts)) / len(steps))
            texts = out
        return texts


def translate_cues(cues: List[Cue], source: str, target: str, style: str, translator: Translator,
                   **callbacks) -> List[Cue]:
    """New cues in another language, on the time of the speech of the given cues."""
    sentences = join_sentences(cues)
    texts = translator.translate([s["text"] for s in sentences], source, target, **callbacks)
    return build_translated_cues(sentences, texts, style, no_spaces=target in NO_SPACES)
