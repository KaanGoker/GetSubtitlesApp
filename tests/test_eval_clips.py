"""eval/clips.py: true speech starts, test clips joined from utterances, and pairing cues with them."""
import wave

import numpy as np
import pytest

from app.subtitles import Cue
from eval import clips

RATE = 16000


def utterance(onset_s, speech_s, tail_s=0.3, noise_db=-70.0, speech_db=-20.0, seed=0):
    """Quiet noise, then a 'speech' burst (a tone) from onset_s for speech_s seconds."""
    rng = np.random.default_rng(seed)
    n = int((onset_s + speech_s + tail_s) * RATE)
    x = rng.normal(0, 10 ** (noise_db / 20), n)
    a, b = int(onset_s * RATE), int((onset_s + speech_s) * RATE)
    t = np.arange(b - a) / RATE
    x[a:b] += 10 ** (speech_db / 20) * np.sqrt(2) * np.sin(2 * np.pi * 220 * t)
    return x.astype(np.float32)


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


# ---------- true speech start and end ----------

def test_speech_bounds_find_a_clean_onset_within_one_frame():
    onset, end = clips.speech_bounds(utterance(0.734, 1.5))
    assert onset == pytest.approx(0.734, abs=0.011)
    assert end == pytest.approx(0.734 + 1.5, abs=0.011)


def test_speech_bounds_ignore_a_short_click():
    x = utterance(1.0, 1.0)
    x[int(0.4 * RATE):int(0.42 * RATE)] = 0.3       # 20 ms click, shorter than the hold time
    onset, _ = clips.speech_bounds(x)
    assert onset == pytest.approx(1.0, abs=0.011)


def test_speech_bounds_on_digital_silence_before_speech():
    x = utterance(0.5, 1.0)
    x[:int(0.3 * RATE)] = 0.0
    onset, _ = clips.speech_bounds(x)
    assert onset == pytest.approx(0.5, abs=0.011)


def test_a_lower_threshold_never_finds_a_later_onset():
    x = utterance(0.6, 1.0, noise_db=-50.0, speech_db=-25.0)
    low, _ = clips.speech_bounds(x, rise_db=10.0)
    high, _ = clips.speech_bounds(x, rise_db=20.0)
    assert low <= high


def test_speech_bounds_on_a_quiet_noisy_recording():
    # 14 dB between the noise and the speech: the threshold stops halfway between them
    onset, end = clips.speech_bounds(utterance(0.8, 1.0, noise_db=-60.0, speech_db=-46.0), rise_db=20.0)
    assert onset == pytest.approx(0.8, abs=0.011)
    assert end == pytest.approx(1.8, abs=0.011)


def test_speech_bounds_only_look_where_they_are_told():
    # a loud 300 ms knock at the start of the recording, then silence, then speech at 1.2 s
    x = utterance(1.2, 1.0)
    x[:int(0.3 * RATE)] += 0.3
    assert clips.speech_bounds(x)[0] == pytest.approx(0.0, abs=0.011)
    onset, end = clips.speech_bounds(x, search=(0.9, 2.5))
    assert onset == pytest.approx(1.2, abs=0.011)
    assert end == pytest.approx(2.2, abs=0.011)


def test_true_bounds_search_near_what_the_voice_detector_found():
    x = utterance(1.2, 1.0)
    x[:int(0.3 * RATE)] += 0.3
    onset, _ = clips.true_bounds(x, vad=lambda samples: (1.35, 2.1))
    assert onset == pytest.approx(1.2, abs=0.011)
    # no voice found: the energy rule alone
    assert clips.true_bounds(x, vad=lambda samples: None)[0] == pytest.approx(0.0, abs=0.011)


def test_onset_rise_tells_a_clear_start_from_a_start_inside_noise():
    clear = utterance(0.8, 1.0, noise_db=-70.0, speech_db=-20.0)
    assert clips.onset_rise_db(clear, 0.8) > 40
    # a steady sound from 0.3 s: 0.4 s sits inside it, with no rise
    hum = utterance(0.3, 1.5, noise_db=-70.0, speech_db=-40.0)
    assert clips.onset_rise_db(hum, 0.4) < clips.CLEAR_RISE_DB
    assert clips.onset_rise_db(clear, 0.0) is None


def test_speech_bounds_without_speech_is_none():
    assert clips.speech_bounds(np.zeros(RATE, dtype=np.float32)) is None


# ---------- one speech level ----------

def test_level_brings_the_speech_to_one_level():
    x = utterance(0.5, 1.0, speech_db=-55.0)
    y = clips.level(x, (0.5, 1.5), target_db=-23.0)
    assert rms_db(y[int(0.5 * RATE):int(1.5 * RATE)]) == pytest.approx(-23.0, abs=0.1)
    assert clips.speech_bounds(y)[0] == pytest.approx(clips.speech_bounds(x)[0])   # same start


def test_level_keeps_the_peaks_below_full_scale():
    x = utterance(0.5, 1.0, speech_db=-30.0)
    x[int(0.7 * RATE)] = 0.5                     # one loud sample
    y = clips.level(x, (0.5, 1.5), target_db=-23.0, peak_db=-1.0)
    assert np.abs(y).max() == pytest.approx(10 ** (-1 / 20), rel=1e-3)


# ---------- building a clip ----------

def test_build_clip_places_utterances_after_known_gaps():
    a, b = utterance(0.5, 1.0, seed=1), utterance(0.2, 0.8, seed=2)
    samples, offsets = clips.build_clip([a, b], gaps=[2.0], lead_s=1.0, tail_s=0.5, seed=3)
    assert offsets == [pytest.approx(1.0), pytest.approx(1.0 + len(a) / RATE + 2.0)]
    assert len(samples) == int(round((1.0 + len(a) / RATE + 2.0 + len(b) / RATE + 0.5) * RATE))
    # the utterances are copied as they are
    i = int(round(offsets[1] * RATE))
    assert np.array_equal(samples[i:i + len(b)], b)


def test_build_clip_fills_gaps_with_quiet_seeded_noise():
    a = utterance(0.5, 1.0)
    s1, _ = clips.build_clip([a, a], gaps=[1.0], noise_db=-80.0, seed=7)
    s2, _ = clips.build_clip([a, a], gaps=[1.0], noise_db=-80.0, seed=7)
    assert np.array_equal(s1, s2)
    assert rms_db(s1[:int(0.9 * RATE)]) == pytest.approx(-80.0, abs=1.0)


def test_build_clip_needs_one_gap_between_each_pair():
    with pytest.raises(ValueError):
        clips.build_clip([utterance(0.5, 1.0)] * 3, gaps=[1.0])


def test_write_wav_is_16_bit_mono(tmp_path):
    path = clips.write_wav(tmp_path / "c.wav", np.array([0.0, 0.5, -0.5, 1.5], dtype=np.float32))
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, RATE, 4)
        data = np.frombuffer(w.readframes(4), "<i2")
    assert list(data) == [0, 16384, -16384, 32767]      # clipped, not wrapped


# ---------- layout: where each utterance's speech sits in the clip ----------

def test_layout_windows_split_gaps_in_the_middle():
    lay = clips.layout(offsets=[1.0, 5.0], bounds=[(0.5, 2.0), (0.2, 1.0)], clip_s=7.0)
    assert lay[0]["onset"] == 1.5 and lay[0]["end"] == 3.0
    assert lay[1]["onset"] == 5.2 and lay[1]["end"] == 6.0
    assert lay[0]["window"] == (0.0, pytest.approx(4.1))
    assert lay[1]["window"] == (pytest.approx(4.1), 7.0)


# ---------- pairing cues with true starts ----------

LAYOUT = clips.layout(offsets=[1.0, 5.0], bounds=[(0.5, 2.0), (0.2, 1.0)], clip_s=7.0)   # onsets 1.5, 5.2


def test_pair_starts_takes_the_first_cue_in_each_window():
    cues = [Cue(1.4, 2.0, "a"), Cue(2.0, 3.0, "b"), Cue(5.3, 6.0, "c")]
    assert clips.pair_starts(cues, LAYOUT) == [pytest.approx(-0.1), pytest.approx(0.1)]


def test_pair_starts_without_a_cue_start_in_the_window_is_none():
    # one cue runs over the gap: the second utterance has no start of its own
    cues = [Cue(1.5, 6.0, "a b")]
    assert clips.pair_starts(cues, LAYOUT) == [pytest.approx(0.0), None]


def test_pair_starts_counts_a_cue_in_the_silence_as_early():
    cues = [Cue(1.5, 3.0, "a"), Cue(4.3, 4.6, "invented"), Cue(5.2, 6.0, "c")]
    assert clips.pair_starts(cues, LAYOUT) == [pytest.approx(0.0), pytest.approx(-0.9)]


# ---------- words per utterance ----------

def test_assign_words_by_midpoint_and_find_words_in_silence():
    words = [{"text": " Hello", "start": 1.5, "end": 1.9}, {"text": " there.", "start": 2.0, "end": 2.9},
             {"text": " Thanks", "start": 3.8, "end": 4.0},          # in the gap
             {"text": " Bye.", "start": 5.2, "end": 5.8}]
    texts, silence = clips.assign_words(words, LAYOUT)
    assert texts == ["Hello there. Thanks", "Bye."]
    assert [w["text"] for w in silence] == [" Thanks"]


def test_a_word_just_past_the_speech_end_is_not_silence():
    words = [{"text": " end", "start": 2.9, "end": 3.1}]
    _, silence = clips.assign_words(words, LAYOUT)
    assert silence == []
