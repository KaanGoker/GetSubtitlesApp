"""Make the translation models the app downloads: CTranslate2 int8 conversions of the Helsinki-NLP
OPUS-MT models in app/translation.py, one folder each, ready to upload as folders of TRANSLATION_REPO.

Needs its own environment (the app does not need these packages):
    python -m venv convert-env
    convert-env/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    convert-env/bin/pip install "transformers<5" ctranslate2==4.8.5 sentencepiece protobuf tokenizers
Run from the repository folder:
    convert-env/bin/python tools/convert_translation_models.py OUT_FOLDER [model ...]
Without model names it makes every model the app knows. A folder that is complete is kept.
Each folder gets model.bin, config.json, the vocabulary, source.json (the source SentencePiece model
as a `tokenizers` file, which the app reads), the two .spm files and a README with the license.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.translation import DIRECT, FROM_ENGLISH, MODEL_FILES, MODELS, TRANSLATION_REPO  # noqa: E402

README = """---
license: {license}
tags:
- translation
- ctranslate2
---
# {name} for CTranslate2

The Helsinki-NLP model [{name}](https://huggingface.co/Helsinki-NLP/{name}) (OPUS-MT, by the
Language Technology Research Group at the University of Helsinki), converted to CTranslate2 with
int8 weights for GetSubtitlesApp. License: {license}, as the original model.

Weights read from: {weights}. `source.json` is `source.spm` as a `tokenizers` file.
The translations are the original model's; only the number format changed.
"""


def tokens_needed(name):
    return sorted({token for model, token in [*FROM_ENGLISH.values(), *DIRECT.values()]
                   if model == name and token})


def _bot_revision(repo):
    """The oldest safetensors copy the Hugging Face conversion bot made of a model, or None."""
    from huggingface_hub import HfApi
    api = HfApi()
    prs = sorted((d for d in api.get_repo_discussions(repo)
                  if d.is_pull_request and d.author == "SFconvertbot"), key=lambda d: d.created_at)
    for d in prs:
        if "model.safetensors" in api.list_repo_files(repo, revision=f"refs/pr/{d.num}"):
            return f"refs/pr/{d.num}"
    return None


def _convert_weights(repo, tmp, out, name):
    """Convert, and say where the weights were read from. The oldest models keep their PyTorch
    weights in the pickle format from before PyTorch 1.6, which is never loaded here (a pickle can
    run code): then the safetensors copy the Hugging Face bot made of them."""
    import ctranslate2
    copy = ["source.spm", "target.spm"]
    try:
        ctranslate2.converters.TransformersConverter(repo, copy_files=copy).convert(str(tmp), quantization="int8")
        return "the main branch"
    except OSError as e:
        print(f"   main branch weights not loaded ({str(e)[:80]}...)", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    revision = _bot_revision(repo)
    if not revision:
        raise SystemExit(f"{name}: no weights in a safe format")
    from huggingface_hub import snapshot_download
    source = out / f"{name}.safetensors"       # without the pickle file, so only the safe weights load
    snapshot_download(repo, revision=revision, local_dir=source,
                      allow_patterns=["*.json", "*.spm", "model.safetensors"])
    ctranslate2.converters.TransformersConverter(str(source), copy_files=copy).convert(str(tmp), quantization="int8")
    shutil.rmtree(source, ignore_errors=True)
    return f"model.safetensors in {revision} (the Hugging Face safetensors bot)"


def convert(name: str, out: Path) -> None:
    from huggingface_hub import hf_hub_download
    from transformers.convert_slow_tokenizer import SpmConverter

    repo = f"Helsinki-NLP/{name}"
    folder = out / name
    weights_note = folder / "weights.txt"
    if not (folder / "model.bin").is_file():
        tmp = out / f"{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        weights = _convert_weights(repo, tmp, out, name)
        (tmp / "weights.txt").write_text(weights, encoding="utf-8")
        shutil.rmtree(folder, ignore_errors=True)
        tmp.rename(folder)

    if not (folder / "source.json").is_file():
        class Original:
            vocab_file = str(folder / "source.spm")
        SpmConverter(Original()).converted().save(str(folder / "source.json"))

    card = Path(hf_hub_download(repo, "README.md")).read_text(encoding="utf-8")
    license = next((line.split(":", 1)[1].strip() for line in card.splitlines() if line.startswith("license:")),
                   "see the original model")
    weights = weights_note.read_text(encoding="utf-8") if weights_note.is_file() else "the main branch"
    (folder / "README.md").write_text(README.format(name=name, license=license, weights=weights), encoding="utf-8")

    vocab = set()
    for f in folder.glob("*vocabulary*.json"):
        vocab |= set(json.loads(f.read_text(encoding="utf-8")))
    for token in tokens_needed(name):
        if token not in vocab:
            raise SystemExit(f"{name}: the language token {token} is not in the vocabulary")
    missing = [f for f in MODEL_FILES if not (folder / f).is_file()]
    if missing:
        raise SystemExit(f"{name}: missing {missing}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:] or MODELS
    unknown = [n for n in names if n not in MODELS and not n.startswith("opus-mt-")]
    if unknown:
        raise SystemExit(f"Not OPUS-MT models: {unknown}")
    failed = []
    for name in names:
        print(f"== {name}", flush=True)
        try:
            convert(name, out)
        except (Exception, SystemExit) as e:
            print(f"FAILED {name}: {e}", flush=True)
            failed.append(name)
    print(f"Done. Failed: {failed or 'none'}. Upload each folder as it is to the model repository {TRANSLATION_REPO}.")


if __name__ == "__main__":
    main()
