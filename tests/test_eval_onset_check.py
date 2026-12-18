"""eval/onset_check.py: agreement of the true starts with other rules."""
import json

from eval.onset_check import check


def test_check_compares_clear_starts_only(tmp_path):
    def utt(clear, silero):
        return {"onset_clear": clear, "text": "a" * 20, "onset": 1.0, "end": 2.0, "onset_check": {"in_file": 1.0, "rise_10db": 0.99, "rise_20db": 1.0,
                                                      "energy_only": 0.2, "silero": silero}}
    d = tmp_path / "clips" / "en"
    d.mkdir(parents=True)
    (d / "layout.json").write_text(json.dumps({"clip_00": [utt(True, 1.02), utt(True, 1.3), utt(False, 5.0)]}))
    en = check(tmp_path)["en"]
    assert (en["utterances"], en["clear"]) == (3, 2)
    assert en["silero"]["n"] == 2 and en["silero"]["over_100ms"] == 1
    assert en["rise_10db"]["median_ms"] == -10.0
    assert en["energy_only"]["median_ms"] == -800.0
    assert en["speaking_rate_cps_median"] == 20.0 and en["speaking_rate_over_17_share"] == 1.0
