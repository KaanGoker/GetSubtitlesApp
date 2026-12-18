"""Jobs kept on disk, so nothing is lost when the tab or the app closes.

One small JSON file per job, next to the uploaded files: data_dir/<job id>.json.
Each one is written whole to a new file and then swapped in, so a crash leaves the old
version or the new one, never half of it.
"""
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Iterable, List
from uuid import uuid4

KEEP_SOURCE_DAYS = 3       # the copies of the uploaded files: large, and the user has the originals
KEEP_SUBTITLE_DAYS = 90    # the subtitles and their edits: small, and the hours of work are in them
# A video made from a job, one folder each: <job id>-<kind>-<8 hex> (app/video.py). The list of
# videos lives in memory, so a folder left by an earlier run belongs to no one.
RENDER_FOLDER = re.compile(r"^[0-9a-f]{32}-(track|burn)-[0-9a-f]{8}$")


LOCKED_TRIES = 5            # on Windows a virus scan or a backup can hold a file for a moment
LOCKED_WAIT_S = 0.05


def _when_free(action) -> None:
    """Run a file action, a few times when another program holds the file."""
    for attempt in range(LOCKED_TRIES):
        try:
            return action()
        except PermissionError:
            if attempt + 1 == LOCKED_TRIES:
                raise
            time.sleep(LOCKED_WAIT_S)


class Store:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._lock = threading.Lock()

    def _path(self, job_id: str) -> Path:
        return self.folder / f"{job_id}.json"

    def save(self, record: dict) -> None:
        job_id = record["job_id"]
        tmp = self.folder / f"{job_id}.{uuid4().hex}.tmp"
        with self._lock:
            try:
                with tmp.open("w", encoding="utf-8") as f:
                    json.dump(record, f)
                    f.flush()
                    os.fsync(f.fileno())
                _when_free(lambda: os.replace(tmp, self._path(job_id)))
            except BaseException:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass                    # the sweep at the next start removes it
                raise

    def delete(self, job_id: str) -> None:
        with self._lock:
            _when_free(lambda: self._path(job_id).unlink(missing_ok=True))

    def load(self) -> List[dict]:
        """Every record that can be read; one that cannot is left alone."""
        records = []
        for path in sorted(self.folder.glob("*.json")):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                print(f"[GETSUBTITLES] Could not read {path.name}; it is skipped.")
        return records

    def sweep(self, keep_uploads: Iterable[str]) -> None:
        """Remove what an earlier run left behind: half written records, audio being read,
        uploaded files no kept job needs, and videos. A file in use stays until the next start."""
        keep = set(keep_uploads)
        for path in self.folder.iterdir():
            if RENDER_FOLDER.match(path.name) and path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            elif path.suffix in (".tmp", ".wav") or (path.suffix == ".src" and path.stem not in keep):
                try:
                    path.unlink(missing_ok=True)
                except OSError as e:
                    print(f"[GETSUBTITLES] Could not remove {path.name}: {e!r}")

    def size(self) -> dict:
        """Bytes on disk: the file copies (the uploaded files and the videos made from them) and the subtitles."""
        sizes = {"source_bytes": 0, "subtitle_bytes": 0}
        for path in self.folder.iterdir():
            key = {".src": "source_bytes", ".json": "subtitle_bytes"}.get(path.suffix)
            files = [path] if key else []
            if not key and RENDER_FOLDER.match(path.name):
                key, files = "source_bytes", path.rglob("*")
            try:
                for f in files:
                    if f.is_file():
                        sizes[key] += f.stat().st_size
            except OSError:
                pass                        # removed in between
        return sizes
