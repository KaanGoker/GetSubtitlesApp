"""Videos made from a finished job, in the app's data folder:
    track: a copy of the upload with the subtitles as a track to switch on, no re-encoding;
    burn:  the subtitles drawn into the picture with libass, re-encoded as H.264.
Each runs ffmpeg in the background in its own folder, so the filter only sees short relative names
(a Windows drive colon in a filter argument would need escaping)."""
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import quote
from uuid import uuid4

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse, JSONResponse

from app.ass import font_file, to_ass
from app.audio import SAFE_INPUT, ffmpeg_path, input_formats, parse_duration
from app.subtitles import Cue, to_srt

Kind = Literal["track", "burn"]
# Audio that an .mp4 holds as it is with any ffmpeg the app may meet; other audio becomes AAC when burning.
MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}
# A copy with subtitles is about as large as its source. A crafted file can name the same data many
# times, so a small upload would fill the disk: the copy stops here.
TRACK_MAX_GROWTH = 2
TRACK_MAX_EXTRA_BYTES = 50 * 1024 * 1024
BURN_X264 = ["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p"]
MEDIA_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska"}

# Whisper's language codes as ISO 639-2 (what .mp4 and .mkv tracks carry).
ISO639_2 = {
    "af": "afr", "am": "amh", "ar": "ara", "as": "asm", "az": "aze", "ba": "bak", "be": "bel", "bg": "bul",
    "bn": "ben", "bo": "bod", "br": "bre", "bs": "bos", "ca": "cat", "cs": "ces", "cy": "cym", "da": "dan",
    "de": "deu", "el": "ell", "en": "eng", "es": "spa", "et": "est", "eu": "eus", "fa": "fas", "fi": "fin",
    "fo": "fao", "fr": "fra", "gl": "glg", "gu": "guj", "ha": "hau", "haw": "haw", "he": "heb", "hi": "hin",
    "hr": "hrv", "ht": "hat", "hu": "hun", "hy": "hye", "id": "ind", "is": "isl", "it": "ita", "ja": "jpn",
    "jw": "jav", "ka": "kat", "kk": "kaz", "km": "khm", "kn": "kan", "ko": "kor", "la": "lat", "lb": "ltz",
    "ln": "lin", "lo": "lao", "lt": "lit", "lv": "lav", "mg": "mlg", "mi": "mri", "mk": "mkd", "ml": "mal",
    "mn": "mon", "mr": "mar", "ms": "msa", "mt": "mlt", "my": "mya", "ne": "nep", "nl": "nld", "nn": "nno",
    "no": "nor", "oc": "oci", "pa": "pan", "pl": "pol", "ps": "pus", "pt": "por", "ro": "ron", "ru": "rus",
    "sa": "san", "sd": "snd", "si": "sin", "sk": "slk", "sl": "slv", "sn": "sna", "so": "som", "sq": "sqi",
    "sr": "srp", "su": "sun", "sv": "swe", "sw": "swa", "ta": "tam", "te": "tel", "tg": "tgk", "th": "tha",
    "tk": "tuk", "tl": "tgl", "tr": "tur", "tt": "tat", "uk": "ukr", "ur": "urd", "uz": "uzb", "vi": "vie",
    "yi": "yid", "yo": "yor", "zh": "zho", "yue": "yue",
}


class VideoError(Exception):
    """A message that can be shown to the user as it is."""


def language_code(language: Optional[str], task: str = "transcribe") -> str:
    """The language of the subtitles as a track tag: English when translated, und when unknown."""
    if task == "translate":
        return "eng"
    return ISO639_2.get(language or "", "und")


# ---------- reading the file ----------

_STREAM = re.compile(r"^\s*Stream #0:(\d+)(?:\[[^\]]*\])?(?:\([^)]*\))?: (\w+): (\w+)(.*)$")
_SIZE = re.compile(r"[ ,](\d{2,5})x(\d{2,5})(?=[ ,]|$)")
_ROTATION = re.compile(r"rotation of (-?\d+(?:\.\d+)?) degrees")


def parse_video(ffmpeg_info: str) -> Optional[dict]:
    """The first real video stream in the text `ffmpeg -i file` prints (cover art does not count),
    with the size it is shown at, or None."""
    video, subtitles, in_video = None, 0, False
    for line in ffmpeg_info.splitlines():
        m = _STREAM.match(line)
        if m:
            index, kind, codec, rest = m.groups()
            in_video = False
            if kind == "Subtitle":
                subtitles += 1
            elif kind == "Video" and video is None and "(attached pic)" not in rest:
                size = _SIZE.search(rest)
                if size:
                    video = {"index": int(index), "codec": codec,
                             "width": int(size.group(1)), "height": int(size.group(2))}
                    in_video = True
        elif in_video:
            r = _ROTATION.search(line)
            if r and round(abs(float(r.group(1)))) % 180 == 90:
                video["width"], video["height"] = video["height"], video["width"]
    if video is None:
        return None
    formats = input_formats(ffmpeg_info)
    video.update(subtitle_streams=subtitles, mp4="mov" in formats or "mp4" in formats,
                 duration=parse_duration(ffmpeg_info))
    return video


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW


def probe_video(src: Path, ffmpeg: Callable[[], str] = ffmpeg_path) -> Optional[dict]:
    try:
        result = subprocess.run([ffmpeg(), "-hide_banner", "-nostdin", *SAFE_INPUT, "-i", str(src)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_no_window())
    except OSError:
        return None
    return parse_video(result.stderr.decode("utf-8", errors="replace"))


# ---------- ffmpeg arguments ----------

def prepare_burn(folder: Path, cues: List[Cue], style: str, size: Tuple[int, int]) -> List[str]:
    """Write the .ass and the font into the folder; the filter arguments, relative to the folder."""
    (folder / "subs.ass").write_text(to_ass(cues, style, size), encoding="utf-8")
    (folder / "fonts").mkdir(exist_ok=True)
    font = font_file(style)
    shutil.copy2(font, folder / "fonts" / font.name)
    chain = "subtitles=subs.ass:fontsdir=fonts"
    if size[0] % 2 or size[1] % 2:      # H.264 in 4:2:0 needs an even width and height
        chain += ",pad=ceil(iw/2)*2:ceil(ih/2)*2"
    return ["-vf", chain]


def _subs_name(n: int) -> str:
    return "subs.srt" if n == 0 else f"subs.{n}.srt"


def _track_args(source: Path, info: dict, language, ext: str) -> List[str]:
    """language: the tag of the subtitles, or a list of tags, one track each (subs.srt, subs.1.srt, ...)."""
    languages = [language] if isinstance(language, str) else list(language)
    k = info["subtitle_streams"]           # the new tracks come after the ones the file has
    codec = "srt" if ext == "mkv" else "mov_text"
    inputs, maps, tags = [], [], []
    for n, lang in enumerate(languages):
        inputs += ["-i", _subs_name(n)]
        maps += ["-map", f"{n + 1}:0"]
        tags += [f"-c:s:{k + n}", codec, f"-metadata:s:s:{k + n}", f"language={lang}"]
    default = ["-disposition:s:0", "default"] if k == 0 else []
    return [*SAFE_INPUT, "-i", str(source), *inputs,
            "-map", "0:v", "-map", "0:a?", "-map", "0:s?", *maps,
            "-c", "copy", *tags, *default, f"video.{ext}"]


def track_limit(source: Path) -> int:
    return TRACK_MAX_GROWTH * source.stat().st_size + TRACK_MAX_EXTRA_BYTES


def _burn_args(source: Path, info: dict, filters: List[str], audio_codecs: List[str]) -> List[str]:
    audio = ["-c:a", "copy"] if set(audio_codecs) <= MP4_AUDIO else ["-c:a", "aac", "-b:a", "192k"]
    return [*SAFE_INPUT, "-i", str(source), "-map", f"0:{info['index']}", "-map", "0:a?",
            *filters, *BURN_X264, *audio, "-movflags", "+faststart", "video.mp4"]


# ---------- background renders ----------

class Render:
    def __init__(self, job_id: str, kind: str, folder: Path, filename: str):
        self.job_id = job_id
        self.kind = kind
        self.folder = folder
        self.filename = filename        # the upload's name
        self.tag = ""                   # the language of burned-in subtitles in another language
        self.status = "queued"          # queued, running, done, error, cancelled
        self.progress = 0.0
        self.error: Optional[str] = None
        self.path: Optional[Path] = None
        self.cancelled = False
        self.process: Optional[subprocess.Popen] = None

    @property
    def download_name(self) -> Optional[str]:
        if not self.path:
            return None
        middle = "subtitled" if self.kind == "track" else "burned" + (f".{self.tag}" if self.tag else "")
        return f"{Path(self.filename).stem}.{middle}{self.path.suffix}"

    def as_dict(self) -> dict:
        return {"kind": self.kind, "status": self.status, "progress": round(self.progress, 4),
                "error": self.error, "filename": self.download_name if self.status == "done" else None}


class Cancelled(Exception):
    pass


class TooLarge(VideoError):
    """The output reached its size limit; another container would not help."""


class Videos:
    """allow_burn: the public demo shares one processor, so it only makes the cheap track copy,
    one at a time."""

    def __init__(self, data_dir: Path, ffmpeg: Callable[[], str] = ffmpeg_path, allow_burn: bool = True):
        self.data_dir = Path(data_dir)
        self.ffmpeg = ffmpeg
        self.allow_burn = allow_burn
        self.renders: Dict[Tuple[str, str], Render] = {}
        self.lock = threading.Lock()
        self.burn_slot = threading.Lock()       # one burn at a time: it takes every core
        self.track_slot = threading.BoundedSemaphore(1 if not allow_burn else 64)

    def get(self, job_id: str, kind: str) -> Optional[Render]:
        return self.renders.get((job_id, kind))

    def start(self, job_id: str, kind: str, *, source, cues: List[Cue], style: str, language: str,
              filename: str, info: dict, audio_codecs: List[str], extra=(), tag: str = "") -> Render:
        """Start a render; one already there for the same job and kind is replaced.
        extra: more subtitle tracks for the track video, [(cues, language tag)].
        tag: the language of burned-in subtitles in another language, for the file name."""
        r = Render(job_id, kind, self.data_dir / f"{job_id}-{kind}-{uuid4().hex[:8]}", filename)
        r.tag = tag
        with self.lock:
            old = self.renders.get((job_id, kind))
            self.renders[(job_id, kind)] = r
            if old:
                self._drop(old)
        threading.Thread(target=self._run, daemon=True, name=f"getsubtitles-{kind}",
                         args=(r, Path(source), list(cues), style, language, info, audio_codecs, list(extra))).start()
        return r

    def cancel(self, job_id: str, kind: str) -> None:
        with self.lock:
            r = self.renders.get((job_id, kind))
            if r and r.status in ("queued", "running"):
                self._drop(r)

    def active(self) -> int:
        """How many videos are being made or wait for their turn."""
        return sum(r.status in ("queued", "running") for r in list(self.renders.values()))

    def close(self) -> None:
        """Stop every render, so no ffmpeg outlives the app."""
        with self.lock:
            renders = list(self.renders.values())
            for r in renders:
                if r.status in ("queued", "running"):
                    self._drop(r)
        for r in renders:
            if r.process:
                try:
                    r.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass

    def forget(self, job_id: str) -> None:
        """Stop and delete every video of a job."""
        with self.lock:
            for key in [k for k in self.renders if k[0] == job_id]:
                self._drop(self.renders.pop(key))

    def _drop(self, r: Render) -> None:
        """Called with the lock held. A running render cleans up after itself when it stops."""
        r.cancelled = True
        if r.process and r.process.poll() is None:
            r.process.kill()
        if r.status in ("done", "error", "cancelled"):
            shutil.rmtree(r.folder, ignore_errors=True)

    def _run(self, r: Render, source: Path, cues: List[Cue], style: str, language: str,
             info: dict, audio_codecs: List[str], extra=()) -> None:
        try:
            r.folder.mkdir(parents=True, exist_ok=True)
            slot = self.track_slot if r.kind == "track" else self.burn_slot
            while not slot.acquire(timeout=0.1):
                if r.cancelled:
                    raise Cancelled()
            try:
                if r.cancelled:
                    raise Cancelled()
                r.status = "running"
                if r.kind == "track":
                    self._make_track(r, source, [(cues, language), *extra], info)
                else:
                    filters = prepare_burn(r.folder, cues, style, (info["width"], info["height"]))
                    self._ffmpeg(r, _burn_args(source, info, filters, audio_codecs), info)
            finally:
                slot.release()
        except Cancelled:
            pass
        except VideoError as e:
            r.error = str(e)
        except Exception as e:
            r.error = f"The video could not be made: {e}"
        with self.lock:
            if r.cancelled:
                r.status = "cancelled"
                shutil.rmtree(r.folder, ignore_errors=True)
            elif r.error:
                r.status = "error"
                shutil.rmtree(r.folder, ignore_errors=True)
            else:
                r.progress = 1.0
                r.status = "done"

    def _make_track(self, r: Render, source: Path, tracks, info: dict) -> None:
        for n, (track_cues, _) in enumerate(tracks):
            (r.folder / _subs_name(n)).write_text(to_srt(track_cues), encoding="utf-8")
        languages = [lang for _, lang in tracks]
        limit = track_limit(source)
        # mp4 cannot hold every codec a .mov can (ProRes, for one): then .mov, then .mkv, which holds all
        containers = ["mp4", "mov", "mkv"] if info["mp4"] else ["mkv"]
        for ext in containers:
            try:
                r.progress = 0.0
                *args, out = _track_args(source, info, languages, ext)
                self._ffmpeg(r, [*args, "-fs", str(limit), out], info)
                if r.path.stat().st_size >= limit:      # ffmpeg stops there without an error
                    raise TooLarge("The video was stopped: it became much larger than the file you added. "
                                   "The file may be damaged.")
                return
            except TooLarge:
                raise
            except VideoError:
                if ext == containers[-1]:
                    raise

    def _ffmpeg(self, r: Render, args: List[str], info: dict) -> None:
        """Run ffmpeg in the render's folder, following its progress; the output is the last argument."""
        out = r.folder / args[-1]
        out.unlink(missing_ok=True)
        duration = info.get("duration") or 0
        with (r.folder / "ffmpeg.log").open("wb") as log:
            try:
                p = subprocess.Popen([self.ffmpeg(), "-hide_banner", "-nostdin", "-y", "-progress", "pipe:1",
                                      "-nostats", *args], cwd=r.folder, stdout=subprocess.PIPE, stderr=log,
                                     **_no_window())
            except OSError:
                raise VideoError("ffmpeg was not found. Install ffmpeg or put it in the bin folder.")
            with self.lock:
                r.process = p
                if r.cancelled:
                    p.kill()
            for raw in p.stdout:
                key, _, value = raw.decode("ascii", errors="replace").strip().partition("=")
                if key == "out_time_us" and value.isdigit() and duration:
                    r.progress = min(int(value) / 1e6 / duration, 0.999)
            p.wait()
        if r.cancelled:
            raise Cancelled()
        if p.returncode != 0 or not out.is_file():
            lines = (r.folder / "ffmpeg.log").read_text("utf-8", errors="replace").strip().splitlines()
            raise VideoError(f"The video could not be made: {lines[-1] if lines else 'ffmpeg stopped.'}")
        r.path = out


# ---------- the routes ----------

def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def video_routes(videos: Videos, finished_job: Callable, need_token: Callable,
                 tracks: Optional[Callable] = None) -> APIRouter:
    """finished_job(job_id) gives a job whose subtitles are done, or raises a 404 or 409.
    tracks(job, lang) gives the subtitles of a job as [(cues, language tag)]: the language asked
    for first (lang "" is the original), then the others; without it only the original is used."""
    router = APIRouter()

    @router.post("/jobs/{job_id}/videos/{kind}", dependencies=[Depends(need_token)])
    def start_video(job_id: str, kind: Kind, lang: str = ""):
        job = finished_job(job_id)
        info = job.upload.video
        if not info:
            return _error(400, "This file has no picture, so there is no video to make.")
        if not Path(job.upload.path).is_file():
            return _error(409, "The copy of this file is no longer kept. Add the file again to make a video.")
        if kind == "burn" and not videos.allow_burn:
            return _error(403, "Burned-in subtitles are made in the desktop app. "
                               "The demo makes the video with a subtitle track.")
        subtitles = (tracks(job, lang) if tracks else
                     [(job.cues, language_code((job.result or {}).get("language"), job.request.task))])
        if kind == "track":         # ffmpeg refuses a subtitle file with nothing in it
            subtitles = [t for t in subtitles if to_srt(t[0])]
        if not subtitles or not to_srt(subtitles[0][0]):
            return _error(400, "There are no subtitles to put in the video.")
        (cues, language), *others = subtitles
        r = videos.start(job_id, kind, source=job.upload.path, cues=cues, style=job.request.style,
                         language=language, filename=job.upload.filename, info=info,
                         audio_codecs=[t["codec"] for t in job.upload.audio_tracks],
                         extra=others if kind == "track" else (), tag=lang if kind == "burn" else "")
        return r.as_dict()

    @router.get("/jobs/{job_id}/videos/{kind}")
    def video_state(job_id: str, kind: Kind):
        finished_job(job_id)
        r = videos.get(job_id, kind)
        return r.as_dict() if r else {"kind": kind, "status": "none", "progress": 0.0, "error": None,
                                      "filename": None}

    @router.delete("/jobs/{job_id}/videos/{kind}", dependencies=[Depends(need_token)])
    def cancel_video(job_id: str, kind: Kind):
        finished_job(job_id)
        videos.cancel(job_id, kind)
        return {"cancelled": True}

    @router.get("/jobs/{job_id}/videos/{kind}/file")
    def video_file(job_id: str, kind: Kind):
        finished_job(job_id)
        r = videos.get(job_id, kind)
        if not r or r.status != "done" or not r.path or not r.path.is_file():
            return _error(404, "This video is not made yet.")
        name = r.download_name
        return FileResponse(r.path, media_type=MEDIA_TYPES.get(r.path.suffix, "application/octet-stream"),
                            headers={"Content-Disposition":
                                     f"attachment; filename=\"video{r.path.suffix}\"; filename*=UTF-8''{quote(name)}"})

    return router
