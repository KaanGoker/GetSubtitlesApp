"""The app keeps working when something goes wrong: a locked file, a full disk, odd model output, huge requests."""
import json
import os
import sys
import threading
import time
import zipfile
from io import BytesIO

import pytest

import app.main as main
import app.store as store_module
from app.main import Job, JobRequest, Translation, Upload, _record
from app.store import Store
from app.subtitles import Cue
from tests.fake_translator import FakeTranslator
from tests.fakes import FakeWhisper
from tests.helpers import run_job, start, upload, wait_done
from tests.test_api_translate import translate, wait_translation
from tests.test_keep import desktop, wait_until
from tests.test_video import clips, wait_render  # noqa: F401  (fixture: small generated videos)


def locked(*args, **kwargs):
    raise PermissionError("the file is used by another program")


# ---------- the workers go on after an error ----------

def test_a_save_that_fails_does_not_stop_the_queue(make_app, media, tmp_path, monkeypatch):
    client = desktop(make_app, tmp_path)
    first, second = (upload(client, media["one"]).json()["upload_id"] for _ in range(2))
    save = Store.save
    monkeypatch.setattr(Store, "save", locked)
    a = start(client, first)
    assert a.status_code == 200                                      # it runs, though its record is not on disk
    assert wait_done(client, a.json()["job_id"])["status"] == "done"
    monkeypatch.setattr(Store, "save", save)
    b = start(client, second).json()["job_id"]
    assert wait_done(client, b)["status"] == "done"


def test_a_locked_wav_does_not_stop_the_queue(make_app, media, tmp_path, monkeypatch):
    client = desktop(make_app, tmp_path)
    unlink = main.Path.unlink
    monkeypatch.setattr(main.Path, "unlink",
                        lambda self, **kw: locked() if self.suffix == ".wav" else unlink(self, **kw))
    for _ in range(2):
        _, info = run_job(client, media["one"])
        assert info["status"] == "done"


def test_a_translation_that_cannot_be_saved_does_not_stop_the_next(make_app, media, tmp_path, monkeypatch):
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    save = Store.save
    FakeTranslator.gate = threading.Event()
    client.post(f"/jobs/{job_id}/translations", json={"languages": ["tr"]})
    monkeypatch.setattr(Store, "save", locked)
    FakeTranslator.gate.set()
    assert wait_translation(client, job_id, "tr")["status"] == "done"
    time.sleep(0.1)
    monkeypatch.setattr(Store, "save", save)
    assert translate(client, job_id, "nl")[0]["status"] == "done"


def test_the_cleanup_goes_on_after_a_locked_file(make_client, media, tmp_path, monkeypatch):
    now = [1000.0]
    client = make_client(keep_seconds=60, keep_jobs_seconds=60, cleanup_every_seconds=0.02, clock=lambda: now[0])
    run_job(client, media["one"])
    unlink = main.Path.unlink
    with monkeypatch.context() as m:
        m.setattr(main.Path, "unlink", lambda self, **kw: locked() if self.suffix == ".src" else unlink(self, **kw))
        now[0] += 61
        time.sleep(0.2)
        assert list((tmp_path / "data").glob("*.src"))
        assert upload(client, media["one"]).status_code == 200      # adding a file cleans up first
    wait_until(lambda: len(list((tmp_path / "data").glob("*.src"))) == 1, "the cleanup stopped")


def test_an_edit_that_cannot_be_written_says_so(make_app, media, tmp_path, monkeypatch):
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    monkeypatch.setattr(Store, "save", locked)
    r = client.put(f"/jobs/{job_id}/cues", json=[{"start": 0, "end": 1, "text": "Hi."}])
    assert r.status_code == 500 and "could not be written to disk" in r.json()["error"]


# ---------- the store on Windows: a file another program holds for a moment ----------

def test_a_save_tries_again_when_the_record_is_locked_for_a_moment(tmp_path, monkeypatch):
    replace, tries = os.replace, []

    def busy(a, b):
        tries.append(a)
        if len(tries) < 3:
            locked()
        replace(a, b)
    monkeypatch.setattr(store_module.os, "replace", busy)
    Store(tmp_path).save({"job_id": "a"})
    assert len(tries) == 3 and Store(tmp_path).load() == [{"job_id": "a"}]


def test_a_save_that_keeps_failing_leaves_no_half_file(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module.os, "replace", locked)
    with pytest.raises(PermissionError):
        Store(tmp_path).save({"job_id": "a"})
    assert list(tmp_path.iterdir()) == []


def test_the_startup_sweep_goes_on_past_a_locked_file(tmp_path, monkeypatch):
    for name in ("a.wav", "b.tmp", "c.src"):
        (tmp_path / name).write_bytes(b"x")
    unlink = store_module.Path.unlink
    monkeypatch.setattr(store_module.Path, "unlink",
                        lambda self, **kw: locked() if self.name == "b.tmp" else unlink(self, **kw))
    Store(tmp_path).sweep([])
    assert [p.name for p in tmp_path.iterdir()] == ["b.tmp"]


# ---------- what the model writes on noise ----------

def test_odd_model_output_can_be_saved_and_read_after_a_restart(make_app, media, tmp_path):
    FakeWhisper.segments = [("a" * 700, 0.0, 1.0), ("Zero length.", 1.0, 1.0), ("Fine here.", 1.0, 2.0)]
    client = desktop(make_app, tmp_path)
    job_id, info = run_job(client, media["one"])
    assert info["status"] == "done"
    cues = client.get(f"/jobs/{job_id}/cues").json()
    assert all(len(c["text"]) <= 500 and c["end"] > c["start"] for c in cues)
    assert all(len(w["text"]) <= 200 for c in cues for w in c["words"])
    assert client.put(f"/jobs/{job_id}/cues", json=cues).status_code == 200
    assert desktop(make_app, tmp_path).get(f"/jobs/{job_id}/cues").json() == cues


def test_a_record_over_the_limits_still_opens_and_can_be_saved(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    path = tmp_path / "data" / f"{job_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["cues"][0][2] = "b" * 900
    record["cues"][0][3][0]["text"] = "c" * 300
    record["cues"].append([float("nan"), 3.0, "No time.", []])
    path.write_text(json.dumps(record), encoding="utf-8")
    again = desktop(make_app, tmp_path)
    cues = again.get(f"/jobs/{job_id}/cues").json()
    assert [len(c["text"]) for c in cues] == [500, len("This is a test.")]
    assert again.put(f"/jobs/{job_id}/cues", json=cues).status_code == 200


# ---------- limits on what is sent ----------

@pytest.mark.parametrize("cue", [
    '{"start": NaN, "end": 1, "text": "x"}', '{"start": 0, "end": NaN, "text": "x"}',
    '{"start": 0, "end": Infinity, "text": "x"}', '{"start": 0, "end": 1e999, "text": "x"}',
    '{"start": 0, "end": 1, "text": "x", "words": [{"text": "x", "start": NaN, "end": 1, "probability": 1}]}',
    '{"start": 0, "end": 1, "text": "x", "words": [{"text": "x", "start": 0, "end": Infinity, "probability": 1}]}',
])
def test_times_that_are_no_numbers_are_refused(client, media, cue):
    job_id, _ = run_job(client, media["one"])
    r = client.put(f"/jobs/{job_id}/cues", content=f"[{cue}]", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert len(client.get(f"/jobs/{job_id}/cues").json()) == 2


def test_a_list_of_too_many_cues_is_refused(client, media):
    job_id, _ = run_job(client, media["one"])
    cues = [{"start": i, "end": i + 1, "text": "x"} for i in range(main.MAX_CUES + 1)]
    r = client.put(f"/jobs/{job_id}/cues", json=cues)
    assert r.status_code == 413 and "20,000" in r.json()["error"]
    assert client.put(f"/jobs/{job_id}/cues", json=cues[:-1]).status_code == 200
    extra = {"at": main.MAX_CUES, "tail": 0, "cues": cues[-1:]}
    assert client.patch(f"/jobs/{job_id}/cues", json=extra).status_code == 413


def test_a_file_with_more_cues_than_the_limit_can_still_be_saved(client, media, monkeypatch):
    monkeypatch.setattr(main, "MAX_CUES", 1)        # a very long recording: its own subtitles must stay editable
    job_id, _ = run_job(client, media["one"])
    assert client.put(f"/jobs/{job_id}/cues", json=client.get(f"/jobs/{job_id}/cues").json()).status_code == 200


def test_a_large_request_that_is_not_an_upload_is_refused(client, media):
    job_id, _ = run_job(client, media["one"])
    big = b'{"upload_id": "' + b"x" * (main.MAX_BODY_BYTES + 1) + b'"}'
    assert client.post("/jobs", content=big).status_code == 413
    assert client.post("/jobs", content=iter([big[:1000], big[1000:]])).status_code == 413     # no length given
    monster = b" " * (main.MAX_BODY_BYTES + 1) + json.dumps([{"start": 0, "end": 1, "text": "Hi."}]).encode()
    r = client.put(f"/jobs/{job_id}/cues", content=monster, headers={"Content-Type": "application/json"})
    assert r.status_code == 200                                     # the subtitles of a long file are large
    assert client.post("/uploads", content=b"x" * (main.MAX_BODY_BYTES + 1)).status_code == 400      # not media


def test_a_request_without_a_length_still_arrives_whole(client, media):
    upload_id = upload(client, media["one"]).json()["upload_id"]
    body = json.dumps({"upload_id": upload_id}).encode()
    r = client.post("/jobs", content=iter([body[:5], body[5:]]), headers={"Content-Type": "application/json"})
    assert r.status_code == 200


def test_the_zip_holds_a_job_once_however_often_it_is_named(client, media):
    job_id, _ = run_job(client, media["one"])
    data = client.get("/zip", params={"jobs": ",".join([job_id] * 50)}).content
    assert zipfile.ZipFile(BytesIO(data)).namelist() == ["one track.srt"]


# ---------- one edit sent on its own ----------

def test_a_small_part_of_the_cues_can_be_replaced(client, media):
    job_id, _ = run_job(client, media["one"])
    before = client.get(f"/jobs/{job_id}/cues").json()
    new = [{"start": 1.0, "end": 1.5, "text": "Two", "words": []}, {"start": 1.5, "end": 2.0, "text": "lines.", "words": []}]
    r = client.patch(f"/jobs/{job_id}/cues", json={"at": 1, "tail": 0, "cues": new})
    assert r.status_code == 200 and r.json() == {"saved": 3}
    assert client.get(f"/jobs/{job_id}/cues").json() == [before[0], *new]
    assert client.get(f"/jobs/{job_id}").json()["edited"] is True
    again = client.patch(f"/jobs/{job_id}/cues", json={"at": 1, "tail": 0, "cues": new})    # twice does no harm
    assert again.json() == {"saved": 3}


def test_a_part_that_does_not_fit_the_cues_is_refused(client, media):
    job_id, _ = run_job(client, media["one"])
    assert client.patch(f"/jobs/{job_id}/cues", json={"at": 2, "tail": 1, "cues": []}).status_code == 409
    assert len(client.get(f"/jobs/{job_id}/cues").json()) == 2


def test_a_part_of_a_translation_can_be_replaced(client, media):
    job_id, _ = run_job(client, media["one"])
    translate(client, job_id, "tr")
    part = {"at": 0, "tail": 1, "cues": [{"start": 0, "end": 1, "text": "Merhaba."}]}
    assert client.patch(f"/jobs/{job_id}/cues", params={"lang": "tr"}, json=part).status_code == 200
    assert client.get(f"/jobs/{job_id}/cues", params={"lang": "tr"}).json()[0]["text"] == "Merhaba."
    assert client.get(f"/jobs/{job_id}").json()["edited"] is False


# ---------- translations change while others read them ----------

def test_a_record_is_written_while_translations_come_and_go():
    job = Job("a", Upload("b", "x.wav", main.Path("x"), []), JobRequest(upload_id="b"))
    for i in range(50):
        job.translations[f"l{i}"] = Translation(f"l{i}")
        job.translations[f"l{i}"].cues = [Cue(0, 1, "x")] * 20
    stop, errors = threading.Event(), []

    def change():
        while not stop.is_set():
            job.translations["new"] = Translation("new")
            time.sleep(0)
            job.translations.pop("new")
            time.sleep(0)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    thread = threading.Thread(target=change)
    thread.start()
    try:
        for _ in range(200):
            _record(job)
    except RuntimeError as e:
        errors.append(e)
    finally:
        stop.set()
        thread.join()
        sys.setswitchinterval(interval)
    assert errors == []


# ---------- deleting work and closing ----------

def test_deleting_the_work_stops_its_running_translation(client, media):
    job_id, _ = run_job(client, media["one"])
    FakeTranslator.gate = threading.Event()         # never opened: only a cancel ends this translation
    client.post(f"/jobs/{job_id}/translations", json={"languages": ["tr"]})
    wait_until(lambda: FakeTranslator.calls, "the translation did not start")
    assert client.app.state.active_jobs() == 1
    assert client.post("/cleanup").status_code == 200
    wait_until(lambda: client.app.state.active_jobs() == 0, "the translation still runs")
    other, _ = run_job(client, media["one"])
    client.post(f"/jobs/{other}/translations", json={"languages": ["nl"]})
    wait_until(lambda: len(FakeTranslator.calls) == 2, "the translator still holds the deleted job")


def test_free_memory_does_not_wait_for_a_model_download(make_client, media):
    gate, started = threading.Event(), threading.Event()

    def download(size, on_progress):
        started.set()
        gate.wait(timeout=10)
        return size
    client = make_client(download=download)
    upload_id = upload(client, media["one"]).json()["upload_id"]
    job_id = start(client, upload_id).json()["job_id"]
    assert started.wait(5)
    done = []
    thread = threading.Thread(target=lambda: done.append(client.post("/cleanup").status_code))
    thread.start()
    thread.join(timeout=3)
    hung = thread.is_alive()
    gate.set()
    thread.join()
    assert not hung and done == [200]
    assert wait_done(client, job_id)["status"] == "done"


def test_a_render_keeps_the_desktop_app_open(client, clips, monkeypatch):
    import app.video
    job_id, _ = run_job(client, clips["wide"])
    hold = threading.Event()
    real = app.video.Videos._ffmpeg

    def slow(self, *args, **kwargs):
        hold.wait(10)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(app.video.Videos, "_ffmpeg", slow)
    client.post(f"/jobs/{job_id}/videos/track")
    wait_until(lambda: client.app.state.active_jobs() == 1, "a render does not count as work")
    hold.set()
    assert wait_render(client, job_id, "track")["status"] == "done"
    assert client.app.state.active_jobs() == 0


def test_closing_the_app_stops_a_render(make_client, clips, monkeypatch):
    import app.video
    closed = []
    stopped = []
    monkeypatch.setattr(app.video.Videos, "close", lambda self: stopped.append(len(closed)), raising=False)
    make_client(exit_fn=lambda: closed.append(1)).app.state.close()
    assert stopped == [0] and closed == [1]         # the renders stop before the app exits
