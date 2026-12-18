"""Build the test sets as 16 kHz mono wav files plus one manifest (JSON lines) each.
Runs in a tools environment with pyarrow and soundfile.

    python eval/flemish/prepare.py --voxpopuli test.parquet --meps DIR --fleurs DIR --out DIR

VoxPopuli (CC0, European Parliament speeches, Dutch test split): its speaker_id is the
Parliament's own person id, so each speaker's country comes from the Parliament's open data
(data.europarl.europa.eu, MEPs of terms 7 to 9 by country). Belgian speakers in the Dutch split
are Flemish politicians; Philippe Lamberts (a French speaking Brussels MEP) is left out.
  voxpopuli-flemish: every utterance by a Belgian speaker.
  voxpopuli-netherlands: a fixed sample (seed 0) of the same size by speakers from the Netherlands,
  the same kind of speech from the other side of the border.
FLEURS nl_nl test (CC-BY-4.0): read Wikipedia sentences, Dutch with no stated region.
"""
import argparse
import csv
import io
import json
import random
import tarfile
from pathlib import Path

NOT_FLEMISH = {"96648"}     # Philippe Lamberts


def meps(folder: Path, country: str) -> dict:
    out = {}
    for path in sorted(folder.glob(f"meps_{country}_t*.json")):
        for m in json.loads(path.read_text())["data"]:
            out[m["identifier"]] = m["label"]
    return out


def write_wav(data: bytes, path: Path):
    import numpy as np
    import soundfile as sf
    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != 16000:
        raise ValueError(f"{path.name}: {rate} Hz, expected 16000")
    sf.write(path, np.clip(audio, -1, 1), 16000, subtype="PCM_16")
    return len(audio) / rate


def voxpopuli(parquet: Path, meps_dir: Path, out: Path):
    import pyarrow.parquet as pq
    be, nl = meps(meps_dir, "be"), meps(meps_dir, "nl")
    rows = pq.read_table(parquet).to_pylist()
    flemish = [r for r in rows if r["speaker_id"] in be and r["speaker_id"] not in NOT_FLEMISH]
    dutch = [r for r in rows if r["speaker_id"] in nl]
    dutch = sorted(random.Random(0).sample(dutch, min(len(flemish), len(dutch))), key=lambda r: r["audio_id"])
    for name, chosen, names in (("voxpopuli-flemish", flemish, be), ("voxpopuli-netherlands", dutch, nl)):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in chosen:
                wav = folder / (r["audio_id"].replace(":", "-") + ".wav")
                seconds = write_wav(r["audio"]["bytes"], wav)
                f.write(json.dumps({"id": r["audio_id"], "audio": str(wav), "text": r["raw_text"],
                                    "speaker": names[r["speaker_id"]], "speaker_id": r["speaker_id"],
                                    "gender": r["gender"], "seconds": round(seconds, 2)}, ensure_ascii=False) + "\n")
        print(name, len(chosen), "utterances,", len({r["speaker_id"] for r in chosen}), "speakers")


def fleurs(folder: Path, out: Path):
    target = out / "fleurs-nl"
    target.mkdir(parents=True, exist_ok=True)
    with open(folder / "test.tsv", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    by_file = {r[1]: r for r in rows}
    n = 0
    with tarfile.open(folder / "test.tar.gz") as tar, open(out / "fleurs-nl.jsonl", "w", encoding="utf-8") as f:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in by_file:
                continue
            wav = target / name
            seconds = write_wav(tar.extractfile(member).read(), wav)
            r = by_file[name]
            f.write(json.dumps({"id": name, "audio": str(wav), "text": r[2], "gender": r[-1],
                                "seconds": round(seconds, 2)}, ensure_ascii=False) + "\n")
            n += 1
    print("fleurs-nl", n, "utterances")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voxpopuli", type=Path)
    ap.add_argument("--meps", type=Path)
    ap.add_argument("--fleurs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.voxpopuli:
        voxpopuli(args.voxpopuli, args.meps, args.out)
    if args.fleurs:
        fleurs(args.fleurs, args.out)


if __name__ == "__main__":
    main()
