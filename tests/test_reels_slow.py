"""Reels captions from a real (tiny) Whisper model on CPU. Run with: pytest -m slow"""
import pytest

from tests.test_end_to_end import assert_valid_srt, client, plain, speech, transcribe  # noqa: F401  (fixtures)

pytestmark = pytest.mark.slow


def test_real_speech_becomes_short_reels_captions_with_their_words(client, speech):
    info, srt = transcribe(client, speech, style="reels")
    assert_valid_srt(srt)
    assert "ask not what your country can do for you" in plain(srt)
    cues = client.get(f"/jobs/{info['job_id']}/cues").json()
    assert len(cues) >= 8
    assert all(len(c["text"]) <= 16 and 1 <= len(c["text"].split()) <= 3 for c in cues)
    assert all(c["words"] for c in cues)
    ass = client.get(f"/jobs/{info['job_id']}/subtitles", params={"format": "ass"}).text
    assert ass.count("Dialogue:") > len(cues) and "{\\1c&H0AD6FF&}" in ass
