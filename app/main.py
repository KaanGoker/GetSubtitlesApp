"""The app: serves the page, takes uploads, runs jobs one at a time, serves and edits the subtitles."""
import asyncio
import io
import mimetypes
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable, Dict, List, Literal, Optional
from urllib.parse import quote, urlsplit
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

from app.align import snap_to_speech
from app.gpu import DOWNLOAD_BYTES as GPU_DOWNLOAD_BYTES
from app.ass import to_ass
from app.audio import AudioError, extract_wav, probe
from app.engine import MODEL_SIZES, Cancelled, Engine, gpu_count
from app.store import KEEP_SOURCE_DAYS, KEEP_SUBTITLE_DAYS, Store
from app.visits import Visits
from app.reels import build_reels_cues
from app.subtitles import (MAX_CUE_CHARS, MAX_CUE_WORDS, MAX_WORD_CHARS, Cue, build_default_cues,
                           build_vertical_cues, to_srt, to_txt, to_vtt, within_limits)
from app.translation import Cancelled as TranslationCancelled, TranslationError, Translator, translate_cues
from app.video import Videos, language_code, probe_video, video_routes

STATIC_DIR = Path(__file__).resolve().parent / "static"
WRITERS = {"srt": to_srt, "vtt": to_vtt, "txt": to_txt}
ACTIVE = ("queued", "preparing", "loading_model", "downloading_model", "transcribing")
TRANSLATING = ("queued", "downloading_model", "translating")
MAX_TRANSLATIONS = 10       # target languages of one file at once
DEMO_MAX_AUDIO_MINUTES = 30     # one visitor cannot hold the shared queue for hours
DEMO_MAX_WAITING_JOBS = 10
# Whisper reads the names and terms as part of its prompt, which it shares with the text before;
# a short list keeps room for that text and for the words it writes.
HOTWORDS_MAX_CHARS = 200
# A request is read whole into memory, so each kind has a limit; uploads are streamed to disk and have their own.
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_CUES_BODY_BYTES = 64 * 1024 * 1024          # the subtitles of one file with their words
DEMO_MAX_CUES_BODY_BYTES = 8 * 1024 * 1024
MAX_CUES = 20_000           # in one saved list, unless the app itself made more from a very long file
DAY_S = 86400
ID = re.compile(r"^[0-9a-f]{32}$")
Format = Literal["srt", "vtt", "txt", "ass"]


class JobRequest(BaseModel):
    upload_id: str
    language: str = Field("auto", pattern=r"^(auto|[a-z]{2,3})$")
    task: Literal["transcribe", "translate"] = "transcribe"
    model_choice: Literal["fast", "balanced", "best", "turbo"] = "fast"
    style: Literal["default", "vertical", "reels"] = "default"
    audio_track: int = Field(0, ge=0)
    hotwords: str = Field("", max_length=HOTWORDS_MAX_CHARS)   # names and terms, e.g. "Kaan Goker, Leuven"
    # languages to translate the subtitles into once they are made
    translate_to: List[Annotated[str, Field(pattern=r"^[a-z]{2,3}$")]] = Field(default_factory=list,
                                                                             max_length=MAX_TRANSLATIONS)

    @field_validator("hotwords", mode="before")
    @classmethod
    def plain_names_and_terms(cls, value):
        """One line of text: any run of spaces or line breaks becomes one space, other control
        characters are refused."""
        if not isinstance(value, str):
            raise ValueError("names and terms must be text")
        value = " ".join(value.split())
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError("names and terms cannot hold control characters")
        return value


class TranslateIn(BaseModel):
    languages: List[Annotated[str, Field(pattern=r"^[a-z]{2,3}$")]] = Field(min_length=1, max_length=MAX_TRANSLATIONS)


class WordIn(BaseModel):
    text: str = Field(max_length=MAX_WORD_CHARS)
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    probability: float = Field(ge=0, le=1)


class CueIn(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)
    text: str = Field(max_length=MAX_CUE_CHARS)
    words: List[WordIn] = Field(default_factory=list, max_length=MAX_CUE_WORDS)   # the editor marks unsure ones

    @model_validator(mode="after")
    def ends_after_it_starts(self):
        if self.end <= self.start:
            raise ValueError("a cue must end after it starts")
        return self

    def cue(self) -> Cue:
        return Cue(self.start, self.end, self.text, [w.model_dump() for w in self.words])


class CuesPart(BaseModel):
    """New cues between the first `at` and the last `tail` cues, which stay as they are."""
    at: int = Field(ge=0)
    tail: int = Field(ge=0)
    cues: List[CueIn]


class Upload:
    def __init__(self, upload_id: str, filename: str, path: Path, audio_tracks: List[dict]):
        self.upload_id = upload_id
        self.filename = filename
        self.path = path
        self.audio_tracks = audio_tracks
        self.video: Optional[dict] = None     # the picture, when the file has one (app/video.py)
        self.used_at = time.time()


class Translation:
    """The subtitles of a job in one more language, made from the job's subtitles as they are."""

    def __init__(self, language: str):
        self.language = language
        self.status = "queued"          # queued, downloading_model, translating, done, error, interrupted
        self.progress = 0.0
        self.download_progress: Optional[float] = None
        self.error: Optional[str] = None
        self.original_cues: List[Cue] = []
        self.cues: List[Cue] = []
        self.edited = False
        self.cancelled = False

    def as_dict(self) -> dict:
        return {"language": self.language, "status": self.status, "progress": round(self.progress, 4),
                "download_progress": self.download_progress, "error": self.error, "edited": self.edited}


class Job:
    def __init__(self, job_id: str, upload: Upload, request: JobRequest):
        self.job_id = job_id
        self.upload = upload
        self.request = request
        self.status = "queued"
        self.progress = 0.0
        self.download_progress: Optional[float] = None
        self.error: Optional[str] = None
        self.result: Optional[dict] = None
        self.original_cues: List[Cue] = []
        self.cues: List[Cue] = []
        self.edited = False
        self.cancelled = False
        self.created_at = time.time()
        self.used_at = self.created_at
        self.transcribing_since: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.translations: Dict[str, Translation] = {}      # language -> its subtitles, in the order asked

    @property
    def source_language(self) -> Optional[str]:
        """The language the subtitles are in."""
        if self.request.task == "translate":
            return "en"
        return (self.result or {}).get("language")


class NoCacheStatic(StaticFiles):
    """The page's files change with every release; the browser must ask each time."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _clock(seconds: float) -> str:
    total = int(round(seconds))
    hours, minutes, secs = total // 3600, total % 3600 // 60, total % 60
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _subtitles_of(job: "Job", lang: str = ""):
    """The original subtitles of a job (lang ""), or one of its finished translations."""
    if not lang:
        return job
    tr = job.translations.get(lang)
    if tr is None:
        raise HTTPException(404, "This file has no translation into that language.")
    if tr.status != "done":
        raise HTTPException(409, "The translation is not ready yet.")
    return tr


def _write(job: "Job", format: str, lang: str = "") -> str:
    cues = _subtitles_of(job, lang).cues
    if format == "ass":
        video = job.upload.video
        return to_ass(cues, job.request.style, (video["width"], video["height"]) if video else None)
    return WRITERS[format](cues)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _words_out(words: List[dict]) -> List[dict]:
    """The words of a cue as the editor gets them."""
    return [{"text": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3),
             "probability": round(w.get("probability", 1.0), 3)} for w in words]


def _open_folder(path: Path) -> None:
    """Show a folder in the file manager of this computer."""
    import subprocess
    import sys
    if os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def models_on_disk(cache: Path) -> List[dict]:
    """The Whisper models in a Hugging Face cache folder, with their size on disk."""
    by_size = {size: choice for choice, size in MODEL_SIZES.items()}
    found = []
    for choice in MODEL_SIZES:
        for repo in sorted(cache.glob("models--*--faster-whisper-*")):
            if by_size.get(repo.name.split("--faster-whisper-", 1)[1]) != choice:
                continue
            if not any(repo.glob("snapshots/*/model.bin")):
                continue            # still downloading, or the download stopped half way
            # The files of the newest snapshot, through their links: the blobs may live elsewhere.
            snapshot = max((s for s in repo.glob("snapshots/*") if (s / "model.bin").exists()),
                           key=lambda s: s.stat().st_mtime)
            size = sum(f.stat().st_size for f in snapshot.iterdir() if f.is_file())
            found.append({"model": choice, "size_bytes": size})
    return found


def models_in_folder(folder: Path) -> List[dict]:
    """The Whisper models in a plain folder (one subfolder per model, as the app reads them first)."""
    found = []
    for choice, size in MODEL_SIZES.items():
        model = Path(folder) / size
        if not (model / "model.bin").is_file():
            continue
        found.append({"model": choice,
                      "size_bytes": sum(f.stat().st_size for f in model.rglob("*") if f.is_file())})
    return found


def _record(job: Job) -> dict:
    """What a job keeps on disk: the request, the uploaded file, the result and the edits.
    A cue is [start, end, text, words]; records from before words were kept have no words."""
    up = job.upload
    return {
        "job_id": job.job_id, "request": job.request.model_dump(),
        "upload": {"upload_id": up.upload_id, "filename": up.filename, "audio_tracks": up.audio_tracks,
                   "video": up.video, "used_at": up.used_at},
        "status": job.status, "error": job.error, "result": job.result,
        "original_cues": [[c.start, c.end, c.text, _words_out(c.words)] for c in job.original_cues],
        "cues": [[c.start, c.end, c.text, _words_out(c.words)] for c in job.cues],
        "edited": job.edited, "created_at": job.created_at, "finished_at": job.finished_at,
        "used_at": job.used_at,
        "translations": [{"language": t.language, "status": t.status, "error": t.error, "edited": t.edited,
                          "original_cues": [[c.start, c.end, c.text] for c in t.original_cues],
                          "cues": [[c.start, c.end, c.text] for c in t.cues]}
                         for t in list(job.translations.values())],
    }


def _kept_cues(items: list) -> List[Cue]:
    """Cues as _record wrote them, with or without their words. A word that cannot be read is left
    out and what is over the limits is cut: the subtitles matter more."""
    cues = []
    for start, end, text, *rest in items:
        words = []
        for w in rest[0] if rest else []:
            try:
                words.append(WordIn(**dict(w, text=str(w["text"])[:MAX_WORD_CHARS])).model_dump())
            except (KeyError, TypeError, ValueError):
                pass
        cues.append(Cue(float(start), float(end), str(text), words))
    return within_limits(cues)


def _unlink(path: Path) -> bool:
    """Remove a file. False when another program holds it: worth a line in the log, not an error."""
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError as e:
        print(f"[GETSUBTITLES] Could not remove {path.name}: {e!r}")
        return False


def _exit_process() -> None:
    def _exit():
        time.sleep(0.1)
        os._exit(0)
    threading.Thread(target=_exit, daemon=True).start()


def create_app(engine: Optional[Engine] = None,
               data_dir: Optional[Path] = None,
               demo: Optional[bool] = None,
               token: Optional[str] = None,
               max_upload_bytes: Optional[int] = None,
               keep_seconds: Optional[float] = None,
               keep_jobs_seconds: Optional[float] = None,
               max_audio_seconds: Optional[float] = None,
               max_waiting_jobs: Optional[int] = None,
               cleanup_every_seconds: Optional[float] = None,
               clock: Callable[[], float] = time.time,
               allowed_hosts: Optional[List[str]] = None,
               presence_ping_seconds: float = 10.0,
               exit_fn: Callable[[], None] = _exit_process,
               storage_dir: Optional[Path] = None,
               models_cache: Optional[Path] = None,
               open_folder: Callable[[Path], None] = _open_folder,
               gpu_install: Optional[Callable] = None,
               gpu_present: Callable[[], bool] = lambda: gpu_count() > 0,
               translator: Optional[Translator] = None) -> FastAPI:
    """
    demo: the public Space. Only the Fast model, smaller uploads, no shared cleanup.
    token: the desktop app. Every request that changes something must carry it, so another
           website open in the same browser cannot drive the app. It also enables /shutdown.
    max_audio_seconds: the longest file the app takes; the demo takes 30 minutes, the app any length.
    max_waiting_jobs: how many jobs may wait or run at once; the demo turns new ones away beyond it.
    keep_seconds: how long uploaded files stay after they were last used, so a file can be
                  run again with other settings, played while editing, or resumed.
    keep_jobs_seconds: how long finished jobs (subtitles and edits) stay after they were last used.
                  The app keeps them on disk in data_dir, so they come back after a restart and a
                  job that was running is offered to resume. The demo keeps nothing: one hour in
                  memory, and its folder is emptied at every start.
    data_dir: the uploaded files, the kept jobs and the videos. The desktop launcher passes its work
              folder (storage_dir/work; from source on Linux and macOS, the per-user app folder).
    clock: the time used to decide what is idle.
    allowed_hosts: the addresses the app answers to. The desktop app answers only to itself;
                   Docker reads GETSUBTITLES_ALLOWED_HOSTS (comma separated) and answers only to
                   127.0.0.1 and localhost when it is not set; "*" answers to any address, the
                   default of the public demo.
    storage_dir: the desktop app's own folder (models, log). The page shows it and can open it.
    models_cache: the Hugging Face cache the models download to; the hub cache by default.
    translator: translates finished subtitles into other languages; by default with the models in
                the app's models folder (models/translation) or downloaded once. Not in the demo.
    gpu_install: downloads the CUDA libraries into a folder, gpu_install(folder, on_progress).
                 The packaged app (Windows, Linux) offers it on the page when it has an NVIDIA GPU but no libraries.
    """
    if demo is None:
        demo = os.environ.get("GETSUBTITLES_DEMO", "") == "1"
    if token is None:
        token = os.environ.get("GETSUBTITLES_TOKEN") or None
    if max_upload_bytes is None:
        max_upload_bytes = (500 if demo else 8192) * 1024 * 1024
    if keep_seconds is None:
        keep_seconds = 3600 if demo else KEEP_SOURCE_DAYS * DAY_S
    if keep_jobs_seconds is None:
        keep_jobs_seconds = keep_seconds if demo else KEEP_SUBTITLE_DAYS * DAY_S
    if max_audio_seconds is None and demo:
        max_audio_seconds = DEMO_MAX_AUDIO_MINUTES * 60
    if max_waiting_jobs is None and demo:
        max_waiting_jobs = DEMO_MAX_WAITING_JOBS
    if cleanup_every_seconds is None:
        cleanup_every_seconds = min(300.0, max(keep_seconds / 4, 1.0))
    engine = engine or Engine()
    translator = translator or Translator(models_dir=engine.models_dir / "translation")
    # The demo's shared processor runs every visitor's transcription; a translation would hold it for
    # minutes per language and download a model per language, so translation is in the desktop app.
    can_translate = not demo
    allowed_models = ["fast"] if demo else list(MODEL_SIZES)

    if data_dir is None:
        data_dir = (Path(storage_dir) / "work" if storage_dir and not demo
                    else Path(tempfile.gettempdir()) / "getsubtitles-data")
    data_dir = Path(data_dir)
    store = None if demo else Store(data_dir)
    if store is None:
        shutil.rmtree(data_dir, ignore_errors=True)  # the demo keeps nothing from an earlier run
    data_dir.mkdir(parents=True, exist_ok=True)

    uploads: Dict[str, Upload] = {}
    jobs: Dict[str, Job] = {}
    lock = threading.Lock()
    pending: "queue.Queue[Job]" = queue.Queue()
    videos = Videos(data_dir, allow_burn=not demo)      # burning in takes every core: not on the shared demo

    # ---------- kept jobs ----------

    def keep(job: Job, edit: bool = False) -> None:
        """Write the job to disk, unless it was removed meanwhile. When that fails the work goes on
        from memory; only for an edit is it an error, so the page does not say it is saved."""
        if store is None:
            return
        try:
            with lock:
                if jobs.get(job.job_id) is job:
                    store.save(_record(job))
        except OSError as e:
            print(f"[GETSUBTITLES] A job could not be written to disk: {e!r}")
            if edit:
                raise HTTPException(500, "The edit could not be written to disk. Is the disk full?")

    def restore(record: dict) -> None:
        """Bring back a kept job. One that was running or waiting when the app closed is interrupted."""
        up = record["upload"]
        if not (ID.match(record["job_id"]) and ID.match(up["upload_id"])):
            raise ValueError("not a job of this app")
        upload = uploads.get(up["upload_id"])
        if upload is None:
            upload = Upload(up["upload_id"], up["filename"], data_dir / f"{up['upload_id']}.src", up["audio_tracks"])
            upload.used_at = up["used_at"]
            upload.video = up.get("video") if isinstance(up.get("video"), dict) else None
            if upload.path.is_file():
                uploads[upload.upload_id] = upload
        upload.used_at = max(upload.used_at, up["used_at"])
        job = Job(record["job_id"], upload, JobRequest(**record["request"]))
        job.status = "interrupted" if record["status"] in ACTIVE else record["status"]
        job.error, job.result, job.edited = record["error"], record["result"], record["edited"]
        job.original_cues = _kept_cues(record["original_cues"])
        job.cues = _kept_cues(record["cues"])
        job.created_at, job.finished_at, job.used_at = record["created_at"], record["finished_at"], record["used_at"]
        for item in record.get("translations", []):
            tr = Translation(item["language"])
            tr.status = "interrupted" if item["status"] in TRANSLATING else item["status"]
            tr.error, tr.edited = item["error"], item["edited"]
            tr.original_cues = _kept_cues(item["original_cues"])
            tr.cues = _kept_cues(item["cues"])
            if tr.status == "done":
                tr.progress = 1.0
            job.translations[tr.language] = tr
        if job.status == "done":
            job.progress = 1.0
        jobs[job.job_id] = job

    if store is not None:
        for record in store.load():
            try:
                restore(record)
            except (KeyError, TypeError, ValueError) as e:
                print(f"[GETSUBTITLES] A kept job could not be read and is skipped: {e!r}")
        store.sweep(uploads)

    # ---------- worker: one job at a time ----------

    def run(job: Job) -> None:
        if job.cancelled:
            return
        wav = data_dir / f"{job.job_id}.wav"
        try:
            job.status = "preparing"
            # The length check at upload reads what the file header says; this caps the real audio.
            extract_wav(job.upload.path, wav, track=job.request.audio_track, max_seconds=max_audio_seconds)

            def on_status(status: str) -> None:
                job.status = status
                if status == "transcribing":
                    job.transcribing_since = time.time()

            def on_progress(value: float) -> None:
                job.progress = min(value, 0.999)

            def on_download(value: float) -> None:
                job.status = "downloading_model"
                job.download_progress = round(value, 3)

            req = job.request
            result = engine.transcribe(
                wav,
                model_choice=req.model_choice,
                language=None if req.language == "auto" else req.language,
                task=req.task,
                on_progress=on_progress,
                on_status=on_status,
                should_cancel=lambda: job.cancelled,
                on_download=on_download,
                hotwords=req.hotwords or None,
            )
            segments = snap_to_speech(result.pop("segments"), wav)
            words = [w for s in segments for w in s["words"]]
            if req.style == "vertical" and words:
                cues = build_vertical_cues(words)
            elif req.style == "reels" and words:
                cues = build_reels_cues(words)
            else:
                cues = build_default_cues(segments)
            job.original_cues = within_limits(cues)
            job.cues = list(job.original_cues)
            job.result = result
            job.progress = 1.0
            job.status = "done"
            if req.translate_to:
                ask_translations(job, req.translate_to)
        except Cancelled:
            pass
        except Exception as e:
            job.error = str(e) or e.__class__.__name__
            job.status = "error"
        finally:
            job.finished_at = time.time()
            job.used_at = job.upload.used_at = clock()
            _unlink(wav)
            keep(job)

    def worker() -> None:
        while True:
            job = pending.get()
            try:
                run(job)
            except Exception as e:      # one bad job must not stop the queue
                print(f"[GETSUBTITLES] A job stopped: {e!r}")
                if job.status in ACTIVE:
                    job.error, job.status = str(e) or e.__class__.__name__, "error"

    threading.Thread(target=worker, daemon=True, name="getsubtitles-worker").start()

    # ---------- translations: their own worker, so a translation never waits for a transcription ----------

    translations_pending: "queue.Queue" = queue.Queue()

    def ask_translations(job: Job, languages: List[str]) -> List[Translation]:
        """Queue a translation of the job's subtitles into each language; one already running stays."""
        asked = []
        for lang in dict.fromkeys(languages):
            old = job.translations.get(lang)
            if old and old.status in TRANSLATING:
                continue
            if old:
                old.cancelled = True
            tr = Translation(lang)
            if lang == job.source_language:
                tr.status, tr.error = "error", "The subtitles are already in this language."
            job.translations[lang] = tr
            asked.append(tr)
            if tr.status == "queued":
                translations_pending.put((job, tr))
        return asked

    def run_translation(job: Job, tr: Translation) -> None:
        if tr.cancelled or job.cancelled:
            return

        def on_download(value: float) -> None:
            tr.status = "downloading_model"
            tr.download_progress = round(value, 3)

        def on_progress(value: float) -> None:
            tr.status = "translating"
            tr.progress = min(value, 0.999)

        try:
            tr.status = "translating"
            cues = translate_cues(job.cues, job.source_language, tr.language, job.request.style, translator,
                                  on_progress=on_progress, on_download=on_download,
                                  should_cancel=lambda: tr.cancelled or job.cancelled)
            tr.original_cues = within_limits(cues)
            tr.cues = list(tr.original_cues)
            tr.progress, tr.status = 1.0, "done"
        except TranslationCancelled:
            return
        except TranslationError as e:
            tr.error, tr.status = str(e), "error"
        except Exception as e:
            print(f"[GETSUBTITLES] Translation failed: {e!r}")
            tr.error, tr.status = f"The translation failed: {e}", "error"
        if job.translations.get(tr.language) is tr:
            keep(job)

    def translation_worker() -> None:
        while True:
            job, tr = translations_pending.get()
            try:
                run_translation(job, tr)
            except Exception as e:      # one bad translation must not stop the next
                print(f"[GETSUBTITLES] A translation stopped: {e!r}")
                if tr.status in TRANSLATING:
                    tr.error, tr.status = f"The translation failed: {e}", "error"

    threading.Thread(target=translation_worker, daemon=True, name="getsubtitles-translator").start()

    def active_jobs() -> List[Job]:
        return [j for j in list(jobs.values()) if j.status in ACTIVE]

    def running_work() -> int:
        """Everything the desktop app must stay open for: transcriptions, translations and videos."""
        translating = sum(t.status in TRANSLATING for j in list(jobs.values()) for t in list(j.translations.values()))
        return len(active_jobs()) + translating + videos.active()

    def drop_job(job: Job) -> None:
        """Forget a job and stop what still runs for it. Called with the lock held; when the record
        cannot be deleted (OSError) the job stays."""
        if store is not None:
            store.delete(job.job_id)
        jobs.pop(job.job_id, None)
        job.cancelled = True            # also ends its translations
        videos.forget(job.job_id)

    def remove_idle(source_age: float, job_age: float) -> None:
        """Drop uploads and finished jobs not used for the given time, unless a running job needs them.
        A video made from a file is a copy of it, so it goes with the file, not with the subtitles."""
        now = clock()
        with lock:
            in_use = {j.upload.upload_id for j in active_jobs()}
            for job in list(jobs.values()):
                if job.status not in ACTIVE and now - job.used_at >= job_age:
                    try:
                        drop_job(job)
                    except OSError as e:
                        print(f"[GETSUBTITLES] Could not remove a kept job: {e!r}")
            for upload_id, up in list(uploads.items()):
                if upload_id not in in_use and now - up.used_at >= source_age:
                    if not _unlink(up.path):
                        continue            # in use: the next cleanup tries again
                    del uploads[upload_id]
                    for job in list(jobs.values()):
                        if job.upload is up:
                            videos.forget(job.job_id)

    def janitor() -> None:
        while True:
            time.sleep(cleanup_every_seconds)
            try:
                remove_idle(keep_seconds, keep_jobs_seconds)
            except Exception as e:
                print(f"[GETSUBTITLES] The cleanup stopped: {e!r}")

    threading.Thread(target=janitor, daemon=True, name="getsubtitles-janitor").start()

    def find_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "unknown job")
        job.used_at = job.upload.used_at = clock()
        return job

    def finished_job(job_id: str) -> Job:
        job = find_job(job_id)
        if job.status != "done":
            raise HTTPException(409, "The subtitles are not ready yet.")
        return job

    def need_token(x_token: str = Header("")) -> None:
        if token and x_token != token:
            raise HTTPException(403, "wrong token")

    # ---------- the page ----------

    def close() -> None:
        videos.close()
        if store is None:       # the demo keeps nothing; the app keeps its work for the next start
            shutil.rmtree(data_dir, ignore_errors=True)
        exit_fn()

    # The demo counts page loads per day in a private dataset; the desktop app never counts.
    visits = Visits.from_env("getsubtitlesapp") if demo else Visits("getsubtitlesapp")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        visits.start()
        yield
        await asyncio.to_thread(visits.close)

    app = FastAPI(title="GetSubtitles", lifespan=lifespan)
    app.state.visits = visits
    if allowed_hosts is None:
        if token:   # the desktop app: a page on another domain name that points at 127.0.0.1 is refused
            allowed_hosts = ["127.0.0.1", "localhost"]
        else:
            allowed_hosts = [h.strip() for h in os.environ.get("GETSUBTITLES_ALLOWED_HOSTS", "").split(",")
                             if h.strip()] or (["*"] if demo else ["127.0.0.1", "localhost"])
    if allowed_hosts != ["*"]:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    @app.middleware("http")
    async def same_site_only(request: Request, call_next):
        """A page on another site may not change anything here, with or without a token."""
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            cross = request.headers.get("sec-fetch-site") == "cross-site"
            if origin and (origin == "null" or urlsplit(origin).netloc != request.headers.get("host")):
                cross = True
            if cross:
                return _error(403, "Requests from other websites are not allowed.")
            path = request.url.path
            if path != "/uploads":          # an upload is streamed to disk and counts its own bytes
                cues = path.startswith("/jobs/") and path.endswith("/cues")
                limit = MAX_BODY_BYTES if not cues else DEMO_MAX_CUES_BODY_BYTES if demo else MAX_CUES_BODY_BYTES
                length = request.headers.get("content-length", "")
                size = int(length) if length.isdigit() else 0
                if not size and "transfer-encoding" in request.headers:     # no length given: count it
                    chunks = []
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > limit:
                            break
                        chunks.append(chunk)
                    request._body = b"".join(chunks)        # handed on, as request.body() does
                if size > limit:
                    return _error(413, "This request is too large.")
        return await call_next(request)
    app.state.open_tabs = 0
    app.state.active_jobs = running_work      # for the desktop launcher
    app.state.close = close

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return _error(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        """What is wrong, without the value sent: NaN cannot be written as JSON, and it may be large."""
        detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/", response_class=HTMLResponse)
    def page(request: Request):
        visits.count(request.method, request.headers)
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("{{token}}", token or ""), headers={"Cache-Control": "no-store"})

    app.mount("/static", NoCacheStatic(directory=STATIC_DIR), name="static")

    @app.get("/health")
    def health():
        return {
            "app": "getsubtitles",
            "status": "ok",
            "demo": demo,
            "models": allowed_models,
            "device": engine.device,
            "max_upload_mb": max_upload_bytes // (1024 * 1024),
            "max_audio_minutes": round(max_audio_seconds / 60) if max_audio_seconds else None,
            "translation": {"available": can_translate, **translator.languages()},
            "active_jobs": len(active_jobs()),
            "open_tabs": app.state.open_tabs,
        }

    if storage_dir and not demo:
        storage_dir = Path(storage_dir)

        @app.get("/storage")
        def storage():
            cache = models_cache
            if cache is None:
                from huggingface_hub import constants
                cache = constants.HF_HUB_CACHE
            beside = engine.models_dir
            work = {"path": str(data_dir), "jobs": len(jobs), **store.size(),
                    "keep_source_days": round(keep_seconds / DAY_S, 2),
                    "keep_subtitle_days": round(keep_jobs_seconds / DAY_S, 2)}
            return {"path": str(storage_dir), "models": models_on_disk(Path(cache)),
                    "beside_app": {"path": str(beside), "models": models_in_folder(beside)}, "work": work}

        @app.post("/storage/open", dependencies=[Depends(need_token)])
        def storage_open(folder: str = "storage"):
            if folder == "beside_app":
                open_folder(engine.models_dir)
                return {"ok": True}
            storage_dir.mkdir(parents=True, exist_ok=True)
            open_folder(storage_dir)
            return {"ok": True}

        if gpu_install is not None:
            gpu = {"running": False, "progress": 0.0, "error": None}

            @app.get("/gpu")
            def gpu_state():
                ready = engine.device == "cuda"
                return {"present": ready or gpu_present(), "ready": ready, "running": gpu["running"],
                        "installed": (storage_dir / "cuda").is_dir(),
                        "progress": round(gpu["progress"], 3), "error": gpu["error"],
                        "download_bytes": GPU_DOWNLOAD_BYTES}

            @app.post("/gpu/install", dependencies=[Depends(need_token)])
            def gpu_start():
                with lock:
                    if gpu["running"]:
                        raise HTTPException(409, "GPU support is already downloading.")
                    gpu.update(running=True, progress=0.0, error=None)

                def run():
                    try:
                        gpu_install(storage_dir / "cuda", lambda f: gpu.update(progress=f))
                    except Exception as e:
                        print(f"[GETSUBTITLES] GPU support did not install: {e!r}")
                        gpu["error"] = f"GPU support could not be downloaded. ({e})"
                    finally:
                        gpu["running"] = False
                threading.Thread(target=run, daemon=True).start()
                return {"ok": True}

    @app.get("/presence")
    async def presence():
        """The page keeps this stream open. The number of open streams is the number of open tabs."""
        async def stream():
            app.state.open_tabs += 1
            try:
                while True:
                    yield ": here\n\n"
                    await asyncio.sleep(presence_ping_seconds)
            finally:
                app.state.open_tabs -= 1
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # ---------- uploads ----------

    @app.post("/uploads", dependencies=[Depends(need_token)])
    async def create_upload(request: Request, filename: str = Query("file")):
        """The request body is the file itself, streamed to disk."""
        remove_idle(keep_seconds, keep_jobs_seconds)
        upload_id = uuid4().hex
        path = data_dir / f"{upload_id}.src"
        size = 0
        try:
            with path.open("wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > max_upload_bytes:
                        break
                    f.write(chunk)
        except ClientDisconnect:        # the tab was closed or the upload was removed halfway
            path.unlink(missing_ok=True)
            return _error(400, "The upload was interrupted.")
        if size > max_upload_bytes:
            path.unlink(missing_ok=True)
            return _error(413, f"The file is larger than {max_upload_bytes // (1024 * 1024)} MB.")
        try:
            tracks, seconds = await run_in_threadpool(probe, path)
            video = await run_in_threadpool(probe_video, path)
        except AudioError as e:
            path.unlink(missing_ok=True)
            return _error(400, str(e))
        if not tracks:
            path.unlink(missing_ok=True)
            return _error(400, "This file has no audio track.")
        if max_audio_seconds and seconds and seconds > max_audio_seconds:
            path.unlink(missing_ok=True)
            return _error(413, f"This file is {_clock(seconds)} long. The demo takes up to "
                               f"{round(max_audio_seconds / 60)} minutes of audio; the desktop app "
                               f"has no length limit.")
        name = Path(filename.replace("\\", "/")).name or "file"
        with lock:
            uploads[upload_id] = Upload(upload_id, name, path, tracks)
            uploads[upload_id].video = video
            uploads[upload_id].used_at = clock()
        return {"upload_id": upload_id, "filename": name, "audio_tracks": tracks}

    @app.get("/uploads/{upload_id}")
    def get_upload(upload_id: str):
        upload = uploads.get(upload_id)
        if not upload:
            return _error(404, "This upload is no longer on the server.")
        return {"upload_id": upload_id, "filename": upload.filename, "audio_tracks": upload.audio_tracks}

    @app.get("/uploads/{upload_id}/media")
    def get_media(upload_id: str):
        """The uploaded file itself, so the page can play it next to the subtitles."""
        upload = uploads.get(upload_id)
        if not upload:
            return _error(404, "This upload is no longer on the server.")
        upload.used_at = clock()
        # The type comes from the name the visitor chose, so only audio and video types are kept:
        # a file named page.html must never run as a page on this address.
        media_type = mimetypes.guess_type(upload.filename)[0] or ""
        if not media_type.startswith(("audio/", "video/")):
            media_type = "application/octet-stream"
        return FileResponse(upload.path, media_type=media_type, headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox; default-src 'none'",
        })

    # ---------- jobs ----------

    @app.post("/jobs", dependencies=[Depends(need_token)])
    def create_job(req: JobRequest):
        upload = uploads.get(req.upload_id)
        if not upload:
            return _error(404, "This upload is no longer on the server. Add the file again.")
        if req.model_choice not in allowed_models:
            return _error(403, "This model is not available in the demo.")
        if req.audio_track >= len(upload.audio_tracks):
            return _error(400, "The file has no audio track with that number.")
        if req.translate_to and not can_translate:
            return _error(403, "Translation is in the free desktop app, not in the demo.")
        unknown = [lang for lang in req.translate_to if lang not in translator.languages()["targets"]]
        if unknown:
            return _error(400, f"Translation into {', '.join(unknown)} is not available.")
        upload.used_at = clock()
        job = Job(uuid4().hex, upload, req)
        job.used_at = clock()
        with lock:
            if max_waiting_jobs and len(active_jobs()) >= max_waiting_jobs:
                return _error(503, "The demo is busy right now. Try again in a few minutes, "
                                   "or use the desktop app.")
            jobs[job.job_id] = job
        keep(job)
        pending.put(job)
        return {"job_id": job.job_id}

    if store is not None:       # the demo never lists one visitor's files to another
        @app.get("/jobs")
        def list_jobs():
            """Every kept job, newest first, so earlier work can be opened again."""
            return [describe(j) for j in sorted(list(jobs.values()), key=lambda j: j.created_at, reverse=True)]

        @app.post("/jobs/resume", dependencies=[Depends(need_token)])
        def resume_jobs():
            """Run again, in their first order, the jobs that were running or waiting when the app closed."""
            resumed, missing = [], []
            with lock:
                for job in sorted((j for j in list(jobs.values()) if j.status == "interrupted"),
                                  key=lambda j: j.created_at):
                    if job.upload.upload_id not in uploads:
                        missing.append(job.job_id)
                        continue
                    job.status, job.progress, job.error, job.finished_at = "queued", 0.0, None, None
                    job.created_at = time.time() + len(resumed) * 1e-6     # keeps the order in line
                    job.used_at = job.upload.used_at = clock()
                    resumed.append(job)
            for job in resumed:
                keep(job)
                pending.put(job)
            return {"resumed": [j.job_id for j in resumed], "missing": missing}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return describe(find_job(job_id))

    def describe(job: Job) -> dict:
        eta = None
        if job.status == "transcribing" and job.progress > 0.01 and job.transcribing_since:
            elapsed = time.time() - job.transcribing_since
            eta = round(elapsed * (1.0 - job.progress) / job.progress, 1)
        position = None
        if job.status == "queued":
            position = sum(1 for j in active_jobs() if j.created_at < job.created_at)
        result = job.result or {}
        kept = job.upload.upload_id in uploads
        try:
            size = job.upload.path.stat().st_size if kept else None
        except OSError:
            size = None
        return {
            "job_id": job.job_id,
            "upload_id": job.upload.upload_id,
            "status": job.status,
            "progress": round(job.progress, 4),
            "download_progress": job.download_progress,
            "eta_sec": eta,
            "queue_position": position,
            "filename": job.upload.filename,
            "style": job.request.style,
            "task": job.request.task,
            "language": result.get("language"),
            "language_auto": job.request.language == "auto",
            "language_probability": result.get("language_probability"),
            "duration_sec": result.get("duration"),
            "model_choice": result.get("model_choice") or job.request.model_choice,
            "device": result.get("device"),
            "elapsed_sec": round((job.finished_at or time.time()) - job.created_at, 1),
            "edited": job.edited,
            "has_video": job.upload.video is not None,
            "error": job.error,
            "created_at": job.created_at,
            "source_kept": kept,
            "size_bytes": size,
            "audio_tracks": job.upload.audio_tracks,
            "audio_track": job.request.audio_track,
            "source_language": job.source_language,
            "translations": [t.as_dict() for t in list(job.translations.values())],
        }

    @app.delete("/jobs/{job_id}", dependencies=[Depends(need_token)])
    def delete_job(job_id: str):
        """Remove a job. One that is waiting never runs; one that is running stops at its next segment."""
        job = find_job(job_id)
        try:
            with lock:
                drop_job(job)
        except OSError:
            return _error(500, "This file is in use by another program. Try again in a moment.")
        return {"removed": True}

    @app.get("/jobs/{job_id}/subtitles")
    def get_subtitles(job_id: str, format: Format = "srt", lang: str = ""):
        job = finished_job(job_id)
        name = f"{Path(job.upload.filename).stem}{'.' + lang if lang else ''}.{format}"
        return PlainTextResponse(
            _write(job, format, lang),
            headers={"Content-Disposition":
                     f"attachment; filename=\"subtitles.{format}\"; filename*=UTF-8''{quote(name)}"},
        )

    @app.get("/jobs/{job_id}/cues")
    def get_cues(job_id: str, lang: str = ""):
        job = finished_job(job_id)
        subs = _subtitles_of(job, lang)
        keep(job)               # opening counts as a use: the kept job stays its full time
        return [{"start": c.start, "end": c.end, "text": c.text, "words": _words_out(c.words)}
                for c in subs.cues]

    def check_count(subs, count: int) -> None:
        if count > max(MAX_CUES, 2 * len(subs.original_cues)):
            raise HTTPException(413, f"These are more than {MAX_CUES:,} lines, too many for one file.")

    @app.put("/jobs/{job_id}/cues", dependencies=[Depends(need_token)])
    def put_cues(job_id: str, cues: List[CueIn], lang: str = ""):
        job = finished_job(job_id)
        subs = _subtitles_of(job, lang)
        check_count(subs, len(cues))
        subs.cues = sorted((c.cue() for c in cues), key=lambda c: c.start)
        subs.edited = True
        keep(job, edit=True)
        return {"saved": len(subs.cues)}

    @app.patch("/jobs/{job_id}/cues", dependencies=[Depends(need_token)])
    def patch_cues(job_id: str, part: CuesPart, lang: str = ""):
        """Save only the cues that changed: a closing page may send no more than 64 KB."""
        job = finished_job(job_id)
        subs = _subtitles_of(job, lang)
        with lock:
            now = sorted(subs.cues, key=lambda c: c.start)
            if part.at + part.tail > len(now):
                return _error(409, "The subtitles changed meanwhile.")
            check_count(subs, part.at + len(part.cues) + part.tail)
            subs.cues = sorted([*now[:part.at], *(c.cue() for c in part.cues), *now[len(now) - part.tail:]],
                               key=lambda c: c.start)
            subs.edited = True
        keep(job, edit=True)
        return {"saved": len(subs.cues)}

    @app.delete("/jobs/{job_id}/cues", dependencies=[Depends(need_token)])
    def reset_cues(job_id: str, lang: str = ""):
        """Undo every edit."""
        job = finished_job(job_id)
        subs = _subtitles_of(job, lang)
        subs.cues = list(subs.original_cues)
        subs.edited = False
        keep(job, edit=True)
        return {"saved": len(subs.cues)}

    @app.post("/jobs/{job_id}/translations", dependencies=[Depends(need_token)])
    def create_translations(job_id: str, body: TranslateIn):
        """Translate the subtitles, as they are now, into more languages."""
        job = finished_job(job_id)
        if not can_translate:
            return _error(403, "Translation is in the free desktop app, not in the demo.")
        source = job.source_language
        if not source or source not in translator.languages()["sources"]:
            return _error(400, "Translation from this language is not available yet.")
        unknown = [lang for lang in body.languages if lang not in translator.languages()["targets"]]
        if unknown:
            return _error(400, f"Translation into {', '.join(unknown)} is not available.")
        ask_translations(job, body.languages)
        keep(job)
        return {"translations": [t.as_dict() for t in list(job.translations.values())]}

    @app.delete("/jobs/{job_id}/translations/{lang}", dependencies=[Depends(need_token)])
    def delete_translation(job_id: str, lang: str):
        job = find_job(job_id)
        tr = job.translations.pop(lang, None)
        if tr is None:
            return _error(404, "This file has no translation into that language.")
        tr.cancelled = True
        keep(job)
        return {"removed": True}

    @app.get("/zip")
    def get_zip(jobs: str = Query(""), format: Format = "srt"):
        """The subtitles of several jobs in one zip, each named after its file."""
        chosen = [finished_job(job_id) for job_id in dict.fromkeys(jobs.split(",")) if job_id]
        if not chosen:
            return _error(404, "no jobs")
        buffer = io.BytesIO()
        taken = {}
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for job in chosen:
                stem = Path(job.upload.filename).stem
                taken[stem] = taken.get(stem, 0) + 1
                suffix = f" ({taken[stem]})" if taken[stem] > 1 else ""
                z.writestr(f"{stem}{suffix}.{format}", _write(job, format))
                for tr in list(job.translations.values()):
                    if tr.status == "done":
                        z.writestr(f"{stem}{suffix}.{tr.language}.{format}", _write(job, format, tr.language))
        return Response(buffer.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="subtitles.zip"'})

    def subtitle_tracks(job: Job, lang: str):
        """The subtitles a video carries: the language asked for first, then the original and every
        finished translation, each with its language tag."""
        first = _subtitles_of(job, lang)
        tracks = [(job.cues, language_code(job.source_language))]
        tracks += [(t.cues, language_code(t.language)) for t in list(job.translations.values()) if t.status == "done"]
        chosen = tracks[0] if not lang else (first.cues, language_code(lang))
        return [chosen] + [t for t in tracks if t[0] is not chosen[0]]

    app.include_router(video_routes(videos, finished_job, need_token, subtitle_tracks))

    # ---------- housekeeping ----------

    @app.post("/cleanup", dependencies=[Depends(need_token)])
    def cleanup():
        """Delete uploaded files and finished jobs, also the kept ones, and free the loaded models."""
        if demo:
            return _error(403, "Not available in the demo.")
        remove_idle(0, 0)
        engine.clear()
        translator.clear()
        return {"cleared": True}

    if token:
        @app.post("/shutdown", dependencies=[Depends(need_token)])
        def shutdown():
            close()
            return {"ok": True}

    return app
