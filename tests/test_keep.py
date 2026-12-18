"""Nothing is lost when the tab or the app closes: finished work is kept on disk and comes back."""
import json
import shutil
import threading
import time

from fastapi.testclient import TestClient

from tests.fakes import FakeWhisper
from tests.helpers import RecordingWhisper, run_job, start, upload, wait_done, wait_status

TOKEN = {"X-Token": "secret"}
EDITED = [{"start": 0.0, "end": 1.2, "text": "Edited line.", "words": []},
          {"start": 1.2, "end": 2.0, "text": "Second.", "words": []}]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def restart(make_app, data_dir, **kwargs):
    return TestClient(make_app(token="secret", data_dir=data_dir, exit_fn=lambda: None, **kwargs),
                      base_url="http://127.0.0.1", headers=TOKEN)


def desktop(make_app, tmp_path, **kwargs):
    return restart(make_app, tmp_path / "data", **kwargs)


def wait_until(check, message, timeout=5):
    deadline = time.time() + timeout
    while not check():
        assert time.time() < deadline, message
        time.sleep(0.02)


# ---------- finished work survives a restart ----------

def test_edited_cues_come_back_after_the_app_closes_and_starts_again(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    job_id, info = run_job(client, media["one"])
    assert client.put(f"/jobs/{job_id}/cues", json=EDITED).status_code == 200
    assert client.post("/shutdown").status_code == 200

    again = desktop(make_app, tmp_path)
    info = again.get(f"/jobs/{job_id}").json()
    assert info["status"] == "done" and info["edited"] is True
    assert info["filename"] == "one track.wav" and info["source_kept"] is True
    assert again.get(f"/jobs/{job_id}/cues").json() == EDITED
    assert "Edited line." in again.get(f"/jobs/{job_id}/subtitles").text
    assert again.get(f"/uploads/{info['upload_id']}").status_code == 200       # the file still plays
    assert again.delete(f"/jobs/{job_id}/cues").status_code == 200              # and the first result is kept too
    assert again.get(f"/jobs/{job_id}/cues").json()[0]["text"] == "Hello there."


def test_unsure_word_marks_come_back_after_a_restart(make_app, media, tmp_path):
    FakeWhisper.probabilities = {"there.": 0.31}
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    first = client.get(f"/jobs/{job_id}/cues").json()
    assert first[0]["words"][1] == {"text": " there.", "start": 0.5, "end": 1.0, "probability": 0.31}
    edited = [dict(first[0], text="Hello their."), first[1]]
    assert client.put(f"/jobs/{job_id}/cues", json=edited).status_code == 200

    again = desktop(make_app, tmp_path)
    assert again.get(f"/jobs/{job_id}/cues").json() == edited
    assert again.delete(f"/jobs/{job_id}/cues").status_code == 200       # the first result keeps its marks too
    assert again.get(f"/jobs/{job_id}/cues").json() == first


def test_a_record_written_before_words_were_kept_still_opens(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    path = tmp_path / "data" / f"{job_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    for key in ("original_cues", "cues"):
        record[key] = [c[:3] for c in record[key]]
    del record["upload"]["video"]
    path.write_text(json.dumps(record), encoding="utf-8")

    again = desktop(make_app, tmp_path)
    assert again.get(f"/jobs/{job_id}").json()["status"] == "done"
    cues = again.get(f"/jobs/{job_id}/cues").json()
    assert [c["text"] for c in cues] == ["Hello there.", "This is a test."]
    assert all(c["words"] == [] for c in cues)


def test_a_record_with_broken_words_opens_without_those_words(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    path = tmp_path / "data" / f"{job_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["cues"][0][3] = [{"text": "no times"}]
    path.write_text(json.dumps(record), encoding="utf-8")
    cues = desktop(make_app, tmp_path).get(f"/jobs/{job_id}/cues").json()
    assert [c["text"] for c in cues] == ["Hello there.", "This is a test."]
    assert cues[0]["words"] == [] and cues[1]["words"]


def test_each_save_is_on_disk_at_once_and_written_whole(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    client.put(f"/jobs/{job_id}/cues", json=EDITED)
    record = json.loads((tmp_path / "data" / f"{job_id}.json").read_text(encoding="utf-8"))
    assert record["cues"][0][2] == "Edited line."
    assert list((tmp_path / "data").glob("*.tmp")) == []


def test_jobs_are_listed_newest_first(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    first, _ = run_job(client, media["one"])
    second, _ = run_job(client, media["two"])
    listed = client.get("/jobs").json()
    assert [j["job_id"] for j in listed] == [second, first]
    assert listed[0]["filename"] == "two tracks.mkv" and listed[0]["status"] == "done"
    assert len(listed[0]["audio_tracks"]) == 2 and listed[0]["size_bytes"] > 0


def test_a_removed_job_stays_removed_after_a_restart(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"])
    client.delete(f"/jobs/{job_id}")
    assert not (tmp_path / "data" / f"{job_id}.json").exists()
    assert desktop(make_app, tmp_path).get(f"/jobs/{job_id}").status_code == 404


def test_startup_removes_what_a_crash_left_but_keeps_the_work(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    job_id, info = run_job(client, media["one"])
    data = tmp_path / "data"
    for stray in ("half.wav", f"{job_id}.123.tmp", "never-used.src"):
        (data / stray).write_bytes(b"x")
    desktop(make_app, tmp_path)
    assert sorted(p.name for p in data.iterdir()) == sorted([f"{job_id}.json", f"{info['upload_id']}.src"])


# ---------- a batch that was running resumes where it stopped ----------

def crash_while_the_second_file_runs(make_app, media, tmp_path):
    """Three files: the first is done, the second runs, the third waits. Then the power goes:
    only what is on disk at that moment counts."""
    client = desktop(make_app, tmp_path)
    done, _ = run_job(client, media["one"])
    RecordingWhisper.gate = threading.Event()
    running = start(client, upload(client, media["one"]).json()["upload_id"]).json()["job_id"]
    wait_status(client, running, ("transcribing",))
    waiting = start(client, upload(client, media["two"]).json()["upload_id"]).json()["job_id"]
    after = tmp_path / "after"
    shutil.copytree(tmp_path / "data", after)
    return after, (done, running, waiting)


def test_jobs_that_were_running_or_waiting_come_back_interrupted_and_resume_in_order(make_app, media, tmp_path):
    data, (done, running, waiting) = crash_while_the_second_file_runs(make_app, media, tmp_path)
    again = restart(make_app, data)
    assert again.get(f"/jobs/{done}").json()["status"] == "done"
    for job_id in (running, waiting):
        info = again.get(f"/jobs/{job_id}").json()
        assert info["status"] == "interrupted" and info["source_kept"] is True
    assert again.get("/health").json()["active_jobs"] == 0

    RecordingWhisper.gate.set()
    assert again.post("/jobs/resume").json() == {"resumed": [running, waiting], "missing": []}
    assert wait_done(again, running)["status"] == "done"
    assert wait_done(again, waiting)["status"] == "done"
    ran_here = [c["wav_path"] for c in FakeWhisper.calls if c["wav_path"].startswith(str(data))]
    assert ran_here == [str(data / f"{running}.wav"), str(data / f"{waiting}.wav")]   # the done file did not run again


def test_an_interrupted_job_whose_file_is_gone_cannot_resume(make_app, media, tmp_path):
    data, (_, running, waiting) = crash_while_the_second_file_runs(make_app, media, tmp_path)
    gone = json.loads((data / f"{running}.json").read_text(encoding="utf-8"))["upload"]["upload_id"]
    (data / f"{gone}.src").unlink()
    again = restart(make_app, data)
    assert again.get(f"/jobs/{running}").json()["source_kept"] is False
    RecordingWhisper.gate.set()
    assert again.post("/jobs/resume").json() == {"resumed": [waiting], "missing": [running]}
    assert again.get(f"/jobs/{running}").json()["status"] == "interrupted"


def test_resume_needs_the_token(make_app, tmp_path):
    client = desktop(make_app, tmp_path)
    assert client.post("/jobs/resume", headers={"X-Token": "wrong"}).status_code == 403


# ---------- disk use stays bounded ----------

def test_file_copies_go_after_their_time_but_the_subtitles_stay_longer(make_app, media, tmp_path):
    clock = Clock()
    client = desktop(make_app, tmp_path, keep_seconds=60, keep_jobs_seconds=600,
                     cleanup_every_seconds=0.02, clock=clock)
    job_id, info = run_job(client, media["one"])
    client.put(f"/jobs/{job_id}/cues", json=EDITED)
    clock.now += 61
    wait_until(lambda: not list((tmp_path / "data").glob("*.src")), "the file copy was kept")
    assert client.get(f"/uploads/{info['upload_id']}").status_code == 404
    assert client.get(f"/jobs/{job_id}").json()["source_kept"] is False
    assert client.get(f"/jobs/{job_id}/cues").json() == EDITED
    clock.now += 601
    wait_until(lambda: not list((tmp_path / "data").glob("*.json")), "the subtitles were kept")
    assert client.get(f"/jobs/{job_id}").status_code == 404


def test_a_restart_does_not_make_old_work_young_again(make_app, media, tmp_path):
    clock = Clock()
    client = desktop(make_app, tmp_path, keep_seconds=60, clock=clock)
    job_id, _ = run_job(client, media["one"])
    clock.now += 61
    desktop(make_app, tmp_path, keep_seconds=60, cleanup_every_seconds=0.02, clock=clock)
    wait_until(lambda: not list((tmp_path / "data").glob("*.src")), "the old file copy was kept")


def test_cleanup_deletes_all_kept_work(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path)
    run_job(client, media["one"])
    assert client.post("/cleanup").status_code == 200
    assert list((tmp_path / "data").iterdir()) == []
    assert desktop(make_app, tmp_path).get("/jobs").json() == []


def test_storage_says_how_much_work_is_kept_and_for_how_long(make_app, media, tmp_path):
    client = desktop(make_app, tmp_path, storage_dir=tmp_path / "GetSubtitles", models_cache=tmp_path / "hf")
    run_job(client, media["one"])
    work = client.get("/storage").json()["work"]
    assert work["jobs"] == 1
    assert work["source_bytes"] == media["one"].stat().st_size
    assert work["subtitle_bytes"] > 0
    assert work["keep_source_days"] == 3 and work["keep_subtitle_days"] == 90


def test_the_desktop_app_keeps_its_work_in_its_own_folder(make_app, media, tmp_path):
    storage = tmp_path / "GetSubtitles"
    client = restart(make_app, None, storage_dir=storage, models_cache=tmp_path / "hf")
    run_job(client, media["one"])
    assert len(list((storage / "work").glob("*.json"))) == 1


# ---------- the public demo keeps nothing ----------

def test_the_demo_keeps_nothing_between_runs(make_client, media, tmp_path):
    client = make_client(demo=True)
    job_id, _ = run_job(client, media["one"])
    assert list((tmp_path / "data").glob("*.json")) == []
    again = make_client(demo=True)
    assert list((tmp_path / "data").iterdir()) == []
    assert again.get(f"/jobs/{job_id}").status_code == 404


def test_the_demo_does_not_list_or_resume_jobs(make_client, media):
    client = make_client(demo=True)
    run_job(client, media["one"])
    assert client.get("/jobs").status_code in (404, 405)
    assert client.post("/jobs/resume").status_code in (404, 405)
