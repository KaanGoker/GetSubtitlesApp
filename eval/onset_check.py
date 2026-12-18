"""How sure the true speech starts are: python -m eval.onset_check DATA > eval/results/onset-check.json

Compares the start used (energy rule near Silero speech, rise 15 dB) with the same rule at 10 and
20 dB, with the energy rule alone, and with Silero VAD alone, per language, on the clear starts and
on all. Also how fast the readers speak, in characters per second."""
import json
import sys
from pathlib import Path

import numpy as np


def summary(diffs_s):
    x = np.array([d for d in diffs_s if d is not None], dtype=float) * 1000
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median_ms": round(float(np.median(x)), 1),
            "p90_abs_ms": round(float(np.percentile(np.abs(x), 90)), 1),
            "over_100ms": int((np.abs(x) > 100).sum())}


def check(data: Path) -> dict:
    out = {}
    for lay_path in sorted((Path(data) / "clips").glob("*/layout.json")):
        utts = [u for clip in json.loads(lay_path.read_text(encoding="utf-8")).values() for u in clip]
        clear = [u for u in utts if u["onset_clear"]]
        rate = np.array([len(" ".join(u["text"].split())) / (u["end"] - u["onset"]) for u in utts])
        row = {"utterances": len(utts), "clear": len(clear),
               # how fast the readers speak: characters of the reference over the speech time
               "speaking_rate_cps_median": round(float(np.median(rate)), 1),
               "speaking_rate_over_17_share": round(float((rate > 17).mean()), 4)}
        for key in ("rise_10db", "rise_20db", "energy_only", "silero"):
            row[key] = summary([None if u["onset_check"][key] is None else
                                u["onset_check"][key] - u["onset_check"]["in_file"] for u in clear])
        out[lay_path.parent.name] = row
    return out


if __name__ == "__main__":
    json.dump(check(Path(sys.argv[1])), sys.stdout, indent=1)
    sys.stdout.write("\n")
