"""The FLEURS test data: a fixed, seeded sample of read sentences per language, and the clips built
from them.

FLEURS (google/fleurs on Hugging Face, CC-BY-4.0, ungated) has short read sentences in 102
languages with their transcriptions. The sample (eval/fleurs_sample.json) is committed: the
utterance ids, files and texts, and how they are cut into clips with which gaps. The audio is not:

    python -m eval.fleurs prepare --data DATA     # downloads about 1.8 GB, builds the clips

`sample` made the committed file and is only needed to draw a new sample.
"""
import argparse
import csv
import json
import random
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np

DATASET = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"   # the commit the sample was drawn from
LICENSE = "CC-BY-4.0"
LANGUAGES = {"en": "en_us", "nl": "nl_nl", "fr": "fr_fr", "de": "de_de", "tr": "tr_tr"}
SPLIT = "test"
SEED = 2026
PER_LANGUAGE = 60
PER_CLIP = 10
GAPS_S = (0.7, 1.0, 1.5, 2.0, 3.0, 5.0)   # silences between utterances, drawn per gap
NOISE_DB = -80.0                          # level of the noise in the lead, the gaps and the tail
SPEECH_DB = -23.0                         # every utterance's speech is brought to this RMS level
MANIFEST = Path(__file__).resolve().parent / "fleurs_sample.json"


def _url(path: str) -> str:
    return f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{path}"


def read_tsv(path: Path) -> List[dict]:
    """The rows of a FLEURS split file: sentence id, wav file name and the raw transcription."""
    with open(path, encoding="utf-8", newline="") as f:
        return [{"id": r[0], "file": r[1], "text": r[2]}
                for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 3]


def sample_rows(rows: List[dict], n: int, seed) -> List[dict]:
    """n rows with n different sentences (FLEURS has several readings of a sentence), seeded."""
    by_id: Dict[str, List[dict]] = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    rng = random.Random(seed)
    ids = rng.sample(sorted(by_id), min(n, len(by_id)))
    return [rng.choice(by_id[i]) for i in ids]


def plan_clips(picked: List[dict], per_clip: int = PER_CLIP, seed=SEED) -> List[dict]:
    """The sample cut into clips of per_clip utterances, with a seeded gap between each pair."""
    rng = random.Random(seed)
    out = []
    for k in range(0, len(picked), per_clip):
        files = [r["file"] for r in picked[k:k + per_clip]]
        out.append({"files": files, "gaps": [rng.choice(GAPS_S) for _ in files[1:]]})
    return out


def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.rename(dest)
    return dest


def sample(data: Path, n: int = PER_LANGUAGE, seed: int = SEED) -> dict:
    """Draw the sample from the test split files and write the manifest."""
    languages = {}
    for lang, config in LANGUAGES.items():
        tsv = _download(_url(f"data/{config}/{SPLIT}.tsv"), data / config / f"{SPLIT}.tsv")
        picked = sample_rows(read_tsv(tsv), n, seed=f"{seed}-{lang}")
        languages[lang] = {"config": config, "utterances": picked,
                           "clips": plan_clips(picked, PER_CLIP, seed=f"{seed}-{lang}-gaps")}
    manifest = {"dataset": DATASET, "revision": REVISION, "license": LICENSE, "split": SPLIT, "seed": seed,
                "per_clip": PER_CLIP, "gaps_s": list(GAPS_S), "noise_db": NOISE_DB, "speech_db": SPEECH_DB,
                "languages": languages}
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def prepare(data: Path, manifest: dict = None) -> Path:
    """Download the audio of the sampled utterances and build the clips with their layouts:
    data/clips/<lang>/clip_NN.wav and data/clips/<lang>/layout.json."""
    from eval import clips
    manifest = manifest or load_manifest()
    for lang, entry in manifest["languages"].items():
        config = entry["config"]
        audio_dir = data / config / "audio"
        wanted = {u["file"] for u in entry["utterances"]}
        if not all((audio_dir / f).exists() for f in wanted):
            tar = _download(_url(f"data/{config}/audio/{SPLIT}.tar.gz"), data / config / f"{SPLIT}.tar.gz")
            audio_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar) as t:
                for m in t:
                    name = Path(m.name).name
                    if m.isfile() and name in wanted:
                        (audio_dir / name).write_bytes(t.extractfile(m).read())
        texts = {u["file"]: u for u in entry["utterances"]}
        out_dir = data / "clips" / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        lay_all = {}
        for k, clip in enumerate(entry["clips"]):
            utts = [clips.read_audio(audio_dir / f) for f in clip["files"]]
            regions = [clips.vad_region(u) for u in utts]
            bounds = [clips.true_bounds(u, vad=lambda _, r=r: r) for u, r in zip(utts, regions)]
            leveled = [clips.level(u, b, target_db=manifest.get("speech_db", SPEECH_DB))
                       for u, b in zip(utts, bounds)]
            samples, offsets = clips.build_clip(leveled, clip["gaps"], noise_db=manifest["noise_db"],
                                                seed=k + 1000 * list(LANGUAGES).index(lang))
            name = f"clip_{k:02d}"
            clips.write_wav(out_dir / f"{name}.wav", samples)
            lay = clips.layout(offsets, bounds, len(samples) / clips.RATE)
            for u, f, x, y, r in zip(lay, clip["files"], utts, leveled, regions):
                u.update(id=texts[f]["id"], file=f, text=texts[f]["text"],
                         gain_db=round(float(20 * np.log10(np.abs(y).max() / max(np.abs(x).max(), 1e-12))), 1))
                # how sure the true start is: other thresholds, the energy rule alone, Silero alone
                vad = lambda _, r=r: r
                u["onset_check"] = {
                    "in_file": round(u["onset"] - u["offset"], 3),
                    "rise_10db": clips.true_bounds(x, vad=vad, rise_db=10.0)[0],
                    "rise_20db": clips.true_bounds(x, vad=vad, rise_db=20.0)[0],
                    "energy_only": clips.speech_bounds(x)[0],
                    "silero": None if r is None else round(r[0], 3),
                }
                rise = clips.onset_rise_db(x, u["onset"] - u["offset"])
                u["onset_rise_db"] = None if rise is None else round(rise, 1)
                u["onset_clear"] = rise is not None and rise >= clips.CLEAR_RISE_DB
            lay_all[name] = lay
        (out_dir / "layout.json").write_text(json.dumps(lay_all, indent=1, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
        print(f"{lang}: {len(entry['clips'])} clips in {out_dir}", file=sys.stderr)
    return data / "clips"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The FLEURS sample and clips of the eval.")
    parser.add_argument("step", choices=["sample", "prepare"])
    parser.add_argument("--data", type=Path, required=True, help="folder for the downloads and the clips")
    args = parser.parse_args(argv)
    if args.step == "sample":
        sample(args.data)
    else:
        prepare(args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
