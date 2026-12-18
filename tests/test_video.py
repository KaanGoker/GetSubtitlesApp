"""Videos made from a finished job: a copy with a subtitle track, and the subtitles burned into the picture."""
import io
import json
import subprocess
import sys
import time
import zipfile

import pytest

from app.subtitles import Cue
from app.video import Videos, language_code, parse_video, prepare_burn
from tests.conftest import FFMPEG, _ffmpeg
from tests.helpers import run_job, upload

FFPROBE = FFMPEG and FFMPEG[:-len("ffmpeg")] + "ffprobe"


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    """Small generated videos: 2 s of test picture and a tone."""
    if not FFMPEG:
        pytest.skip("ffmpeg is not installed")
    d = tmp_path_factory.mktemp("clips")
    picture = ["-f", "lavfi", "-i", "testsrc=size=320x180:rate=25:duration=2",
               "-f", "lavfi", "-i", "sine=frequency=440:duration=2"]
    wide = d / "my clip.mp4"
    _ffmpeg(*picture, "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(wide))
    tall = d / "tall.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=180x320:rate=25:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(tall))
    turned = d / "phone.mp4"      # stored wide, shown upright, as phones record
    _ffmpeg("-display_rotation", "90", "-i", str(wide), "-c", "copy", str(turned))
    webm = d / "web clip.webm"
    _ffmpeg(*picture, "-c:v", "libvpx", "-deadline", "realtime", "-c:a", "libopus", "-shortest", str(webm))
    mov_pcm = d / "camera.mov"
    _ffmpeg(*picture, "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "pcm_s16le", "-shortest", str(mov_pcm))
    prores = d / "edit.mov"      # ProRes does not go into mp4
    _ffmpeg(*picture, "-c:v", "prores_ks", "-profile:v", "0", "-c:a", "aac", "-shortest", str(prores))
    song = d / "song.m4a"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "aac", str(song))
    return {"wide": wide, "tall": tall, "webm": webm, "mov_pcm": mov_pcm, "prores": prores, "turned": turned, "song": song}


def streams(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-of", "json", str(path)],
                         stdout=subprocess.PIPE, check=True).stdout
    return json.loads(out)["streams"]


def decodes(path):
    result = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "null", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return result.returncode == 0 and not result.stderr.strip()


def wait_render(client, job_id, kind, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = client.get(f"/jobs/{job_id}/videos/{kind}").json()
        if info["status"] in ("done", "error", "cancelled"):
            return info
        time.sleep(0.05)
    raise AssertionError(f"render did not finish: {info}")


def make(client, job_id, kind):
    started = client.post(f"/jobs/{job_id}/videos/{kind}")
    assert started.status_code == 200, started.text
    return wait_render(client, job_id, kind)


def fetch(client, job_id, kind, tmp_path):
    response = client.get(f"/jobs/{job_id}/videos/{kind}/file")
    assert response.status_code == 200, response.text
    out = tmp_path / ("out-" + kind)
    out.write_bytes(response.content)
    return response, out


# ---------- reading the video stream ----------

INFO = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x.mp4':
  Duration: 00:00:02.00, start: 0.000000, bitrate: 100 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], 25 fps
      Metadata:
        handler_name    : VideoHandler
      Side data:
        displaymatrix: rotation of -90.00 degrees
  Stream #0:1[0x2](eng): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, mono, fltp, 69 kb/s (default)
  Stream #0:2[0x3](eng): Subtitle: mov_text (tx3g / 0x67337874), 0 kb/s
"""

COVER = """Input #0, mp3, from 'song.mp3':
  Duration: 00:03:00.00, start: 0.000000, bitrate: 128 kb/s
  Stream #0:0: Audio: mp3 (mp3float), 44100 Hz, stereo, fltp, 128 kb/s
  Stream #0:1: Video: mjpeg (Baseline), yuvj420p(pc, bt470bg/unknown/unknown), 600x600 [SAR 1:1 DAR 1:1], 90k tbr (attached pic)
"""


def test_the_video_stream_is_read_with_its_shown_size():
    info = parse_video(INFO)
    assert info["index"] == 0 and info["codec"] == "h264"
    assert (info["width"], info["height"]) == (1080, 1920)      # a phone video turned on its side
    assert info["subtitle_streams"] == 1
    assert info["mp4"] is True
    assert info["duration"] == 2.0


def test_cover_art_is_not_a_video():
    assert parse_video(COVER) is None


@pytest.mark.parametrize("code,task,expected", [
    ("en", "transcribe", "eng"), ("tr", "transcribe", "tur"), ("de", "transcribe", "deu"),
    ("jw", "transcribe", "jav"), ("haw", "transcribe", "haw"), ("ja", "translate", "eng"),
    (None, "transcribe", "und"), ("xx", "transcribe", "und"),
])
def test_language_tags_are_three_letter_codes(code, task, expected):
    assert language_code(code, task) == expected


# ---------- through the API ----------

def test_a_job_says_whether_its_file_has_a_picture(client, clips, media):
    _, info = run_job(client, clips["wide"])
    assert info["has_video"] is True
    _, info = run_job(client, clips["song"])
    assert info["has_video"] is False
    _, info = run_job(client, media["one"])
    assert info["has_video"] is False


def test_ass_download_is_sized_to_the_video(client, clips):
    job_id, _ = run_job(client, clips["wide"])
    response = client.get(f"/jobs/{job_id}/subtitles", params={"format": "ass"})
    assert response.status_code == 200
    assert "PlayResX: 320\n" in response.text and "PlayResY: 180\n" in response.text
    assert "Dialogue: 0,0:00:00.00," in response.text
    assert "my%20clip.ass" in response.headers["content-disposition"]


def test_ass_download_of_audio_follows_the_style(client, media):
    job_id, _ = run_job(client, media["one"], style="vertical")
    text = client.get(f"/jobs/{job_id}/subtitles", params={"format": "ass"}).text
    assert "PlayResX: 1080\n" in text and "PlayResY: 1920\n" in text


def test_zip_can_hold_ass_files(client, clips):
    job_id, _ = run_job(client, clips["wide"])
    response = client.get("/zip", params={"jobs": job_id, "format": "ass"})
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        assert z.namelist() == ["my clip.ass"]
        assert "[V4+ Styles]" in z.read("my clip.ass").decode()


def test_mp4_gets_a_mov_text_track_without_reencoding(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["wide"])
    info = make(client, job_id, "track")
    assert info["status"] == "done" and info["progress"] == 1.0
    response, out = fetch(client, job_id, "track", tmp_path)
    assert "my%20clip.subtitled.mp4" in response.headers["content-disposition"]
    assert response.headers["content-type"] == "video/mp4"
    kinds = {s["codec_type"]: s for s in streams(out)}
    assert kinds["subtitle"]["codec_name"] == "mov_text"
    assert kinds["subtitle"]["tags"]["language"] == "eng"
    assert kinds["video"]["codec_name"] == "h264" and kinds["audio"]["codec_name"] == "aac"
    original = {s["codec_type"]: s for s in streams(clips["wide"])}
    assert kinds["video"]["nb_frames"] == original["video"]["nb_frames"]


def test_other_containers_get_an_mkv_with_srt(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["webm"], language="tr")
    make(client, job_id, "track")
    response, out = fetch(client, job_id, "track", tmp_path)
    assert "web%20clip.subtitled.mkv" in response.headers["content-disposition"]
    sub = [s for s in streams(out) if s["codec_type"] == "subtitle"][0]
    assert sub["codec_name"] == "subrip" and sub["tags"]["language"] == "tur"
    assert {s["codec_name"] for s in streams(out) if s["codec_type"] != "subtitle"} == {"vp8", "opus"}


def test_a_mov_that_mp4_cannot_hold_stays_a_mov(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["prores"])
    info = make(client, job_id, "track")
    assert info["status"] == "done", info
    response, out = fetch(client, job_id, "track", tmp_path)
    assert "edit.subtitled.mov" in response.headers["content-disposition"]
    assert response.headers["content-type"] == "video/quicktime"
    assert {s["codec_name"] for s in streams(out)} == {"prores", "aac", "mov_text"}


def test_the_video_has_the_edited_subtitles(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["wide"])
    client.put(f"/jobs/{job_id}/cues", json=[{"start": 0.2, "end": 1.2, "text": "Edited line"}])
    make(client, job_id, "track")
    _, out = fetch(client, job_id, "track", tmp_path)
    srt = subprocess.run([FFMPEG, "-v", "error", "-i", str(out), "-map", "0:s:0", "-f", "srt", "-"],
                         stdout=subprocess.PIPE, check=True).stdout.decode()
    assert "Edited line" in srt


def test_burned_in_video_decodes_and_keeps_the_audio(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["wide"])
    info = make(client, job_id, "burn")
    assert info["status"] == "done", info
    response, out = fetch(client, job_id, "burn", tmp_path)
    assert "my%20clip.burned.mp4" in response.headers["content-disposition"]
    kinds = {s["codec_type"]: s for s in streams(out)}
    assert kinds["video"]["codec_name"] == "h264"
    assert (kinds["video"]["width"], kinds["video"]["height"]) == (320, 180)
    assert kinds["audio"]["codec_name"] == "aac"
    assert "subtitle" not in kinds
    assert decodes(out)


def test_burn_in_changes_the_picture_where_the_subtitles_are(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "burn")
    _, out = fetch(client, job_id, "burn", tmp_path)

    def frame(path):
        return subprocess.run([FFMPEG, "-v", "error", "-ss", "0.5", "-i", str(path), "-frames:v", "1",
                               "-vf", "crop=iw:ih/4:0:ih*3/4,scale=32:8", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                              stdout=subprocess.PIPE, check=True).stdout
    before, after = frame(clips["wide"]), frame(out)
    assert sum(abs(a - b) for a, b in zip(before, after)) / len(before) > 8


@pytest.mark.parametrize("name,size", [("tall", (180, 320)), ("turned", (180, 320))])
def test_vertical_and_turned_videos_are_burned_upright(client, clips, tmp_path, name, size):
    job_id, _ = run_job(client, clips[name], style="vertical")
    assert f"PlayResX: {size[0]}\nPlayResY: {size[1]}" in client.get(
        f"/jobs/{job_id}/subtitles", params={"format": "ass"}).text
    assert make(client, job_id, "burn")["status"] == "done"
    _, out = fetch(client, job_id, "burn", tmp_path)
    video = [s for s in streams(out) if s["codec_type"] == "video"][0]
    assert (video["width"], video["height"]) == size
    assert decodes(out)


def test_audio_that_mp4_cannot_hold_is_made_aac_when_burning(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["mov_pcm"])
    assert make(client, job_id, "burn")["status"] == "done"
    _, out = fetch(client, job_id, "burn", tmp_path)
    assert {s["codec_name"] for s in streams(out)} == {"h264", "aac"}


def test_audio_only_jobs_make_no_video(client, media):
    job_id, _ = run_job(client, media["one"])
    for kind in ("track", "burn"):
        response = client.post(f"/jobs/{job_id}/videos/{kind}")
        assert response.status_code == 400
        assert "no picture" in response.json()["error"]


def test_nothing_to_download_before_a_render(client, clips):
    job_id, _ = run_job(client, clips["wide"])
    assert client.get(f"/jobs/{job_id}/videos/burn").json()["status"] == "none"
    assert client.get(f"/jobs/{job_id}/videos/burn/file").status_code == 404


def test_unknown_kind_or_job(client, clips):
    job_id, _ = run_job(client, clips["wide"])
    assert client.post(f"/jobs/{job_id}/videos/gif").status_code == 422
    assert client.post("/jobs/nope/videos/track").status_code == 404


def test_the_demo_soft_muxes_but_does_not_burn(make_client, clips):
    client = make_client(demo=True)
    job_id, _ = run_job(client, clips["wide"])
    assert make(client, job_id, "track")["status"] == "done"
    response = client.post(f"/jobs/{job_id}/videos/burn")
    assert response.status_code == 403
    assert "desktop app" in response.json()["error"]


def test_the_demo_keeps_no_video_and_no_job_between_runs(make_client, clips, tmp_path):
    client = make_client(demo=True)
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "track")
    assert list((tmp_path / "data").glob(f"{job_id}-*")) and not list((tmp_path / "data").glob("*.json"))
    again = make_client(demo=True)
    assert list((tmp_path / "data").iterdir()) == []
    assert again.get(f"/jobs/{job_id}").status_code == 404


def test_with_a_token_making_a_video_needs_it(make_client, clips):
    client = make_client(token="secret")
    client.headers["X-Token"] = "secret"
    job_id, _ = run_job(client, clips["wide"])
    del client.headers["X-Token"]
    assert client.post(f"/jobs/{job_id}/videos/track").status_code == 403
    assert client.delete(f"/jobs/{job_id}/videos/burn").status_code == 403


def test_videos_are_deleted_with_their_job(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "track")
    made = list((tmp_path / "data").glob(f"{job_id}-*"))
    assert made and any(p.rglob("*.mp4") for p in made)
    client.delete(f"/jobs/{job_id}")
    assert not list((tmp_path / "data").glob(f"{job_id}-*"))


def test_idle_videos_are_cleaned_up_with_the_rest(make_client, clips, tmp_path):
    now = [1000.0]
    client = make_client(clock=lambda: now[0], keep_seconds=60, cleanup_every_seconds=3600)
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "track")
    assert list((tmp_path / "data").glob(f"{job_id}-*"))
    now[0] += 120
    upload(client, clips["song"])                          # an upload runs the idle cleanup
    assert not list((tmp_path / "data").glob(f"{job_id}-*"))


def test_a_video_goes_with_its_file_copy_while_the_subtitles_stay(make_client, clips, tmp_path):
    now = [1000.0]
    client = make_client(clock=lambda: now[0], keep_seconds=60, keep_jobs_seconds=600,
                         cleanup_every_seconds=3600)
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "track")
    now[0] += 120
    upload(client, clips["song"])                          # an upload runs the idle cleanup
    assert not list((tmp_path / "data").glob(f"{job_id}-*"))
    assert client.get(f"/jobs/{job_id}/videos/track").json()["status"] == "none"
    response = client.post(f"/jobs/{job_id}/videos/track")
    assert response.status_code == 409 and "no longer kept" in response.json()["error"]
    assert client.get(f"/jobs/{job_id}/cues").status_code == 200


def test_a_reopened_job_still_makes_videos_after_a_restart(make_client, clips, tmp_path):
    client = make_client()
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "track")
    again = make_client()
    assert again.get(f"/jobs/{job_id}").json()["has_video"] is True
    assert "PlayResX: 320" in again.get(f"/jobs/{job_id}/subtitles", params={"format": "ass"}).text
    assert make(again, job_id, "track")["status"] == "done"


def test_videos_left_by_an_earlier_run_are_removed_at_start(make_client, clips, tmp_path):
    client = make_client()
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "track")
    assert list((tmp_path / "data").glob(f"{job_id}-track-*"))
    (tmp_path / "data" / "notes").mkdir()                    # a folder the app did not make stays
    make_client()
    assert not list((tmp_path / "data").glob(f"{job_id}-*"))
    assert (tmp_path / "data" / "notes").is_dir()


def test_storage_counts_the_videos_with_the_file_copies(make_client, clips, tmp_path):
    client = make_client(token="secret", storage_dir=tmp_path / "GetSubtitles", models_cache=tmp_path / "hf")
    client.headers["X-Token"] = "secret"
    job_id, _ = run_job(client, clips["wide"])
    make(client, job_id, "track")
    made = sum(f.stat().st_size for d in (tmp_path / "data").glob(f"{job_id}-*") for f in d.rglob("*") if f.is_file())
    work = client.get("/storage").json()["work"]
    assert made > 0 and work["source_bytes"] == clips["wide"].stat().st_size + made


# ---------- the render itself, with a stand-in ffmpeg ----------

FAKE = """import sys, time
args = sys.argv[1:]
if "-progress" in args:
    for us in (500000, 1000000):
        print("out_time_us=%d" % us); print("progress=continue"); sys.stdout.flush()
        time.sleep(0.05)
mode = open(sys.argv[0] + ".mode").read()
if mode == "fail":
    sys.stderr.write("Stream mapping: ...\\nError initializing filter 'subtitles' with args 'subs.ass'\\n")
    sys.exit(1)
if mode == "hang":
    time.sleep(30)
if mode == "huge":
    size = int(args[args.index("-fs") + 1])
    with open(args[-1], "wb") as f:
        f.truncate(size)
else:
    open(args[-1], "wb").write(b"video")
print("progress=end")
"""


@pytest.fixture
def fake_ffmpeg(tmp_path):
    script = tmp_path / "fake-ffmpeg"
    script.write_text(f"#!{sys.executable}\n" + FAKE)
    script.chmod(0o755)

    def _set(mode):
        (tmp_path / "fake-ffmpeg.mode").write_text(mode)
        return str(script)
    return _set


def render(videos, kind="burn", job_id="job1", **kwargs):
    info = {"index": 0, "codec": "h264", "width": 320, "height": 180, "subtitle_streams": 0,
            "mp4": True, "duration": 2.0}
    options = dict(source=__file__, cues=[Cue(0, 1, "Hi")], style="default", language="eng",
                   filename="clip.mp4", info=info, audio_codecs=["aac"])
    options.update(kwargs)
    return videos.start(job_id, kind, **options)


def wait(r, statuses=("done", "error", "cancelled"), timeout=10):
    deadline = time.time() + timeout
    while r.status not in statuses:
        assert time.time() < deadline, r.status
        time.sleep(0.02)
    return r


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ffmpeg is a script")
def test_progress_follows_ffmpeg_against_the_duration(tmp_path, fake_ffmpeg):
    path = fake_ffmpeg("ok")
    videos = Videos(tmp_path / "data", ffmpeg=lambda: path)
    r = render(videos)
    seen = set()
    while r.status not in ("done", "error"):
        seen.add(round(r.progress, 2))
        time.sleep(0.01)
    assert r.status == "done" and r.progress == 1.0
    assert seen & {0.25, 0.5}


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ffmpeg is a script")
def test_ffmpeg_failure_gives_its_last_line(tmp_path, fake_ffmpeg):
    path = fake_ffmpeg("fail")
    r = wait(render(Videos(tmp_path / "data", ffmpeg=lambda: path)))
    assert r.status == "error"
    assert "Error initializing filter 'subtitles'" in r.error
    assert r.error.startswith("The video could not be made")


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ffmpeg is a script")
def test_a_running_burn_can_be_cancelled_and_leaves_nothing(tmp_path, fake_ffmpeg):
    path = fake_ffmpeg("hang")
    videos = Videos(tmp_path / "data", ffmpeg=lambda: path)
    r = render(videos)
    wait(r, ("running",))
    time.sleep(0.2)
    started = time.time()
    videos.cancel("job1", "burn")
    wait(r)
    assert r.status == "cancelled" and time.time() - started < 5
    deadline = time.time() + 5
    while list((tmp_path / "data").glob("job1-*")) and time.time() < deadline:
        time.sleep(0.02)
    assert not list((tmp_path / "data").glob("job1-*"))


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ffmpeg is a script")
def test_one_burn_at_a_time_the_next_waits(tmp_path, fake_ffmpeg):
    path = fake_ffmpeg("hang")
    videos = Videos(tmp_path / "data", ffmpeg=lambda: path)
    first = render(videos)
    wait(first, ("running",))
    second = render(videos, job_id="job2")
    time.sleep(0.3)
    assert second.status == "queued"
    videos.cancel("job1", "burn")
    wait(second, ("running",))
    videos.forget("job2")
    wait(second)
    assert second.status == "cancelled"


def test_the_bundled_font_is_the_one_libass_picks(clips, tmp_path):
    """Run the real filter with -v verbose and read which font it chose."""
    work = tmp_path / "work"
    work.mkdir()
    args = prepare_burn(work, [Cue(0, 2, "Font check")], "default", (320, 180))
    result = subprocess.run([FFMPEG, "-hide_banner", "-v", "verbose", "-i", str(clips["wide"]), "-frames:v", "1",
                             *args, "-f", "null", "-"], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    log = result.stderr.decode("utf-8", "replace")
    assert result.returncode == 0, log[-2000:]
    assert "fontselect: (Instrument Sans" in log and "-> InstrumentSans-SemiBold" in log


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ffmpeg is a script")
def test_a_track_video_that_grows_far_past_its_source_is_stopped(tmp_path, fake_ffmpeg):
    path = fake_ffmpeg("huge")      # a crafted .mov can name the same data many times
    r = wait(render(Videos(tmp_path / "data", ffmpeg=lambda: path), kind="track"))
    assert r.status == "error" and "much larger than the file" in r.error
    assert not list((tmp_path / "data").glob("job1-*"))


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ffmpeg is a script")
def test_the_demo_makes_one_track_video_at_a_time(tmp_path, fake_ffmpeg):
    path = fake_ffmpeg("hang")
    videos = Videos(tmp_path / "data", ffmpeg=lambda: path, allow_burn=False)
    wait(render(videos, kind="track"), ("running",))
    second = render(videos, kind="track", job_id="job2")
    time.sleep(0.3)
    assert second.status == "queued"
    videos.forget("job1")
    wait(second, ("running",))
    videos.forget("job2")
    assert wait(second).status == "cancelled"


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ffmpeg is a script")
def test_closing_stops_every_running_ffmpeg(tmp_path, fake_ffmpeg):
    path = fake_ffmpeg("hang")
    videos = Videos(tmp_path / "data", ffmpeg=lambda: path)
    r = render(videos, kind="track")
    deadline = time.time() + 5
    while r.process is None:
        assert time.time() < deadline
        time.sleep(0.02)
    assert videos.active() == 1
    videos.close()
    assert r.process.poll() is not None
    wait(r)
    assert videos.active() == 0


def test_empty_subtitles_are_left_out_of_the_video(client, clips, tmp_path):
    from tests.test_api_translate import translate
    job_id, _ = run_job(client, clips["wide"])
    translate(client, job_id, "tr")
    assert client.put(f"/jobs/{job_id}/cues", json=[]).status_code == 200
    assert make(client, job_id, "track")["status"] == "done"
    _, out = fetch(client, job_id, "track", tmp_path)
    assert [s["tags"]["language"] for s in streams(out) if s["codec_type"] == "subtitle"] == ["tur"]
    r = client.post(f"/jobs/{job_id}/videos/burn")         # the original is shown, and it is empty
    assert r.status_code == 400 and "no subtitles" in r.json()["error"]
    client.delete(f"/jobs/{job_id}/translations/tr")
    r = client.post(f"/jobs/{job_id}/videos/track")
    assert r.status_code == 400 and "no subtitles" in r.json()["error"]


@pytest.mark.parametrize("name", ["wide", "prores", "webm"])       # an mp4, a mov and an mkv come out
def test_the_size_limit_is_noticed_with_the_real_ffmpeg(client, clips, monkeypatch, name):
    monkeypatch.setattr("app.video.track_limit", lambda source: 20_000)
    job_id, _ = run_job(client, clips[name])
    info = make(client, job_id, "track")
    assert info["status"] == "error" and "much larger than the file" in info["error"]
