"""Long test clips made of short read utterances, with the true start of each utterance's speech.

A clip is: quiet noise (lead), utterance 1, a gap of known length, utterance 2, ... quiet noise (tail).
Each utterance gets one gain (level), so all speak at one level as in one video; its samples are not
changed otherwise. Only the lead, the gaps and the tail are new (seeded Gaussian noise at noise_db
dBFS). So the true speech start of an utterance in the clip is its place in the clip plus its own
speech start, measured on the clean utterance.

speech_bounds is an energy threshold, on purpose a different rule from app/align.py:
10 ms frames, level in dB; threshold = max(floor + rise_db, peak - below_peak_db), but at most halfway
between floor and peak (for quiet, noisy recordings); floor is the 10th and peak the 99th percentile
of the frame levels (frames of exact zeros left out). The speech starts at the first frame that stays
above the threshold for hold_s and ends after the last such frame. true_bounds looks for that only
near the speech Silero VAD finds, because some recordings start with a loud knock or click.
"""
import subprocess
import wave
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

RATE = 16000
FRAME_S = 0.01
RISE_DB = 15.0
BELOW_PEAK_DB = 30.0
HOLD_S = 0.05
MIN_RANGE_DB = 6.0        # less than this between floor and peak: no speech to find
DIGITAL_SILENCE_DB = -150.0
VAD_MARGIN_S = 0.3
CLEAR_RISE_DB = 10.0
SILENCE_MARGIN_S = 0.2    # a word this close to an utterance's speech is not "in the silence"


def read_audio(path: Path, rate: int = RATE) -> np.ndarray:
    """Any audio file as mono float32 samples at rate, through ffmpeg."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "1",
                          "-ar", str(rate), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def write_wav(path: Path, samples: np.ndarray, rate: int = RATE) -> Path:
    """16-bit mono wav; samples beyond full scale are clipped."""
    data = np.clip(np.round(np.asarray(samples, dtype=np.float64) * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
    return Path(path)


# ---------- true speech start and end ----------

def frame_db(samples: np.ndarray, rate: int = RATE, frame_s: float = FRAME_S) -> np.ndarray:
    frame = int(round(rate * frame_s))
    n = len(samples) // frame
    blocks = np.asarray(samples[:n * frame], dtype=np.float64).reshape(n, frame)
    return 20 * np.log10(np.sqrt((blocks ** 2).mean(axis=1)) + 1e-10)


def speech_bounds(samples: np.ndarray, rate: int = RATE, rise_db: float = RISE_DB,
                  below_peak_db: float = BELOW_PEAK_DB, hold_s: float = HOLD_S,
                  frame_s: float = FRAME_S, search: Optional[Tuple[float, float]] = None
                  ) -> Optional[Tuple[float, float]]:
    """(start, end) of the speech in seconds; None when no frame run passes the threshold.
    search: (from, to) in seconds; only runs that start and end inside it count."""
    db = frame_db(samples, rate, frame_s)
    hold = max(1, int(round(hold_s / frame_s)))
    sound = db[db > DIGITAL_SILENCE_DB]          # exact zeros say nothing about the noise floor
    if len(sound) < hold:
        return None
    floor, peak = np.percentile(sound, 10), np.percentile(sound, 99)
    if peak - floor < MIN_RANGE_DB:
        return None
    level = min(max(floor + rise_db, peak - below_peak_db), (floor + peak) / 2)
    above = db >= level
    runs = np.convolve(above.astype(int), np.ones(hold, dtype=int), mode="valid") == hold   # frames i..i+hold-1
    hits = np.flatnonzero(runs)
    if search is not None:
        lo, hi = search[0] / frame_s, search[1] / frame_s
        hits = hits[(hits >= lo - 1e-6) & (hits + hold <= hi + 1e-6)]
    if not len(hits):
        return None
    return float(hits[0] * frame_s), float((hits[-1] + hold) * frame_s)


def vad_region(samples: np.ndarray, rate: int = RATE) -> Optional[Tuple[float, float]]:
    """First start and last end of speech by Silero VAD (shipped with faster-whisper), no padding."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    stamps = get_speech_timestamps(samples, VadOptions(speech_pad_ms=0, min_speech_duration_ms=100),
                                   sampling_rate=rate)
    return (stamps[0]["start"] / rate, stamps[-1]["end"] / rate) if stamps else None


def true_bounds(samples: np.ndarray, rate: int = RATE, vad=vad_region, **kwargs):
    """speech_bounds, searched only from VAD_MARGIN_S before the first speech the voice detector finds
    to VAD_MARGIN_S after the last, so a knock or a click away from the speech is not taken for it."""
    region = vad(samples)
    if region is not None:
        found = speech_bounds(samples, rate, search=(max(0.0, region[0] - VAD_MARGIN_S),
                                                     region[1] + VAD_MARGIN_S), **kwargs)
        if found is not None:
            return found
    return speech_bounds(samples, rate, **kwargs)


def onset_rise_db(samples: np.ndarray, onset: float, span_s: float = 0.1, rate: int = RATE,
                  frame_s: float = FRAME_S) -> Optional[float]:
    """Median frame level in the span_s after the onset minus the median in the span_s before it.
    A start is clear when the level rises at least CLEAR_RISE_DB there; a start that sits inside a
    steady noise or a breath is not. None when there is not a full span before the onset."""
    db = frame_db(samples, rate, frame_s)
    i, k = int(round(onset / frame_s)), int(round(span_s / frame_s))
    if i - k < 0 or i + k > len(db):
        return None
    return float(np.median(db[i:i + k]) - np.median(db[i - k:i]))


# ---------- one speech level ----------

def level(samples: np.ndarray, bounds: Tuple[float, float], target_db: float = -23.0, peak_db: float = -1.0,
          rate: int = RATE) -> np.ndarray:
    """The utterance with one gain: its speech (between bounds) at target_db RMS, unless that would
    push a sample above peak_db; then as loud as the peak allows. FLEURS recordings differ by up to
    40 dB, while the sound of one video stays at about one level."""
    x = np.asarray(samples, dtype=np.float64)
    speech = x[int(bounds[0] * rate):int(bounds[1] * rate)]
    rms = np.sqrt(np.mean(speech ** 2)) if len(speech) else 0.0
    if rms <= 0:
        return np.asarray(samples, dtype=np.float32)
    gain = min(10 ** (target_db / 20) / rms, 10 ** (peak_db / 20) / max(np.abs(x).max(), 1e-12))
    return (x * gain).astype(np.float32)


# ---------- building a clip ----------

def build_clip(utterances: Sequence[np.ndarray], gaps: Sequence[float], lead_s: float = 1.0,
               tail_s: float = 1.0, noise_db: float = -80.0, seed: int = 0,
               rate: int = RATE) -> Tuple[np.ndarray, List[float]]:
    """The clip samples and the start of each utterance in it, in seconds."""
    if len(gaps) != len(utterances) - 1:
        raise ValueError("one gap is needed between each pair of utterances")
    rng = np.random.default_rng(seed)
    noise = lambda seconds: rng.normal(0, 10 ** (noise_db / 20), int(round(seconds * rate))).astype(np.float32)
    parts, offsets = [noise(lead_s)], []
    at = len(parts[0])
    for k, utt in enumerate(utterances):
        offsets.append(at / rate)
        parts.append(np.asarray(utt, dtype=np.float32))
        at += len(utt)
        silence = noise(gaps[k] if k < len(gaps) else tail_s)
        parts.append(silence)
        at += len(silence)
    return np.concatenate(parts), offsets


def layout(offsets: Sequence[float], bounds: Sequence[Tuple[float, float]], clip_s: float) -> List[dict]:
    """Where each utterance's speech sits in the clip. The window of an utterance runs from the middle
    of the gap before it to the middle of the gap after it; cues and words are given to the window
    they start or sit in."""
    out = [{"offset": round(o, 4), "onset": round(o + b[0], 4), "end": round(o + b[1], 4)}
           for o, b in zip(offsets, bounds)]
    for k, u in enumerate(out):
        w0 = 0.0 if k == 0 else (out[k - 1]["end"] + u["onset"]) / 2
        w1 = clip_s if k == len(out) - 1 else (u["end"] + out[k + 1]["onset"]) / 2
        u["window"] = (w0, w1)
    return out


# ---------- pairing the app's output with the layout ----------

def pair_starts(cues, lay: Sequence[dict]) -> List[Optional[float]]:
    """For each utterance: the start of the first cue that starts in its window, minus the true speech
    start, in seconds. None when no cue starts in the window (a cue ran over the gap, or the
    utterance was dropped)."""
    out = []
    for u in lay:
        w0, w1 = u["window"]
        starts = [c.start for c in cues if w0 <= c.start < w1]
        out.append(min(starts) - u["onset"] if starts else None)
    return out


def assign_words(words: Sequence[dict], lay: Sequence[dict], margin: float = SILENCE_MARGIN_S):
    """The text of each utterance, made of the words whose middle is in its window, and the words
    whose middle lies in silence: more than margin before an utterance's speech or after its end."""
    texts = [[] for _ in lay]
    silence = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        for k, u in enumerate(lay):
            w0, w1 = u["window"]
            if w0 <= mid < w1 or (k == len(lay) - 1 and mid >= w1):
                texts[k].append(w["text"])
                if mid < u["onset"] - margin or mid > u["end"] + margin:
                    silence.append(w)
                break
    return ["".join(t).strip() for t in texts], silence
