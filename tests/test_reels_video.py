"""Reels captions burned into the picture: the spoken word is yellow, the others white."""
import subprocess

import pytest

from app.subtitles import Cue
from app.video import prepare_burn
from tests.conftest import FFMPEG, _ffmpeg
from tests.fakes import FakeWhisper
from tests.helpers import run_job
from tests.test_video import fetch, make


@pytest.fixture(scope="session")
def dark(tmp_path_factory):
    """2 s of a dark grey tall picture and a tone, so the caption colours stand out."""
    if not FFMPEG:
        pytest.skip("ffmpeg is not installed")
    d = tmp_path_factory.mktemp("dark")
    tall = d / "tall dark.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=0x202020:size=360x640:rate=25:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(tall))
    return tall


def frame_rgb(path, at, width, height):
    raw = subprocess.run([FFMPEG, "-v", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, check=True).stdout
    assert len(raw) == width * height * 3
    return [[raw[(y * width + x) * 3:(y * width + x) * 3 + 3] for x in range(width)] for y in range(height)]


def is_yellow(p):
    return p[0] > 200 and p[1] > 160 and p[2] < 90


def is_white(p):
    return min(p) > 200


def count(rows, test, x0, x1):
    return sum(1 for row in rows for p in row[x0:x1] if test(p))


def test_the_burned_frame_has_the_spoken_word_in_yellow(client, dark, tmp_path):
    FakeWhisper.segments = [("HHHH HHHH", 0.0, 2.0)]        # the first word 0 to 1 s, the second 1 to 2 s
    job_id, _ = run_job(client, dark, style="reels")
    assert make(client, job_id, "burn")["status"] == "done"
    _, out = fetch(client, job_id, "burn", tmp_path)

    for at, lit, unlit in ((0.5, (0, 180), (180, 360)), (1.5, (180, 360), (0, 180))):
        picture = frame_rgb(out, at, 360, 640)
        rows = [r for r in picture if any(is_yellow(p) or is_white(p) for p in r)]
        assert rows, f"no caption at {at} s"
        top = picture.index(rows[0])
        assert 0.45 * 640 < top < 0.7 * 640                 # the lower middle, above the app buttons
        assert count(rows, is_yellow, *lit) > 100, at          # the spoken word
        assert count(rows, is_yellow, *unlit) == 0, at
        assert count(rows, is_white, *unlit) > 100, at          # the word around it


def test_the_bold_font_is_the_one_libass_picks_for_reels(dark, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    args = prepare_burn(work, [Cue(0, 2, "Günaydın İstanbul")], "reels", (360, 640))
    assert [p.name for p in (work / "fonts").iterdir()] == ["InstrumentSans-Bold.ttf"]
    result = subprocess.run([FFMPEG, "-hide_banner", "-v", "verbose", "-i", str(dark), "-frames:v", "1",
                             *args, "-f", "null", "-"], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    log = result.stderr.decode("utf-8", "replace")
    assert result.returncode == 0, log[-2000:]
    assert "-> InstrumentSans-Bold" in log
    assert "Glyph 0x" not in log                     # libass found every letter in the font
