"""Start a built app and run one real job with the Fast model: a video, Reels captions, a Turkish
translation, a video with a subtitle track and one with burned-in captions. Then close it.
Used by the release workflow on Windows, Linux and macOS (needs the imageio-ffmpeg package).

    python tools/smoke_app.py dist/GetSubtitles
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SAMPLE_URL = "https://github.com/SYSTRAN/faster-whisper/raw/master/tests/data/jfk.flac"
PORTS = [8000, 8001, 8002, 8010, 8501]


def get(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def find_app():
    for _ in range(240):
        for port in PORTS:
            try:
                health = json.loads(get(f"http://127.0.0.1:{port}/health"))
                if health.get("app") == "getsubtitles":
                    return f"http://127.0.0.1:{port}", health
            except OSError:
                pass
        time.sleep(0.5)
    sys.exit("The app did not start.")


def make_video(sample, path):
    """The sample speech over a test picture, so the app has a video to put subtitles on."""
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=size=640x360:rate=15", "-i", str(sample), "-shortest", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)


def render(base, auth, job_id, kind, query=""):
    get(f"{base}/jobs/{job_id}/videos/{kind}{query}", b"", auth, method="POST")
    deadline = time.time() + 600
    while time.time() < deadline:
        state = json.loads(get(f"{base}/jobs/{job_id}/videos/{kind}"))
        if state["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(1)
    print("video", kind, state["status"], state.get("error"), state.get("filename"))
    if state["status"] != "done":
        sys.exit(f"The {kind} video was not made.")
    data = get(f"{base}/jobs/{job_id}/videos/{kind}/file")
    if len(data) < 10_000:
        sys.exit(f"The {kind} video is too small: {len(data)} bytes.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")        # Turkish letters on the Windows console
    binary = Path(sys.argv[1]).resolve()
    sample = Path("jfk.flac")
    if not sample.exists():
        urllib.request.urlretrieve(SAMPLE_URL, sample)
    video = Path("smoke.mp4")
    make_video(sample, video)
    env = dict(os.environ, GETSUBTITLES_NO_BROWSER="1")
    proc = subprocess.Popen([str(binary)], env=env)
    base, health = find_app()
    print("health", health)
    token = re.search(r'gs-token" content="([^"]+)', get(base + "/").decode()).group(1)
    try:
        auth = {"X-Token": token}
        upload = json.loads(get(f"{base}/uploads?filename=smoke.mp4", video.read_bytes(),
                                dict(auth, **{"Content-Type": "application/octet-stream"})))
        print("upload", upload)
        body = json.dumps({"upload_id": upload["upload_id"], "language": "auto", "task": "transcribe",
                           "model_choice": "fast", "style": "reels", "translate_to": ["tr"]}).encode()
        job = json.loads(get(f"{base}/jobs", body, dict(auth, **{"Content-Type": "application/json"})))
        deadline = time.time() + 1200
        while time.time() < deadline:
            state = json.loads(get(f"{base}/jobs/{job['job_id']}"))
            if state["status"] == "error" or (state["status"] == "done" and all(
                    t["status"] in ("done", "error") for t in state["translations"])):
                break
            time.sleep(2)
        print("job", state["status"], state.get("error"), state.get("device"), state.get("elapsed_sec"),
              state.get("translations"))
        srt = get(f"{base}/jobs/{job['job_id']}/subtitles?format=srt").decode()
        turkish = get(f"{base}/jobs/{job['job_id']}/subtitles?format=srt&lang=tr").decode()
        print(srt)
        print(turkish)
        if state["status"] != "done" or "country" not in srt.lower():
            sys.exit("The job did not give the expected subtitles.")
        if "ülke" not in turkish.lower():
            sys.exit("The Turkish translation is missing or wrong.")
        render(base, auth, job["job_id"], "track")
        render(base, auth, job["job_id"], "burn", "?lang=tr")
    finally:
        try:
            get(f"{base}/shutdown", b"", {"X-Token": token}, method="POST")
        except OSError:
            pass
    proc.wait(timeout=60)
    print("closed with", proc.returncode)


if __name__ == "__main__":
    main()
