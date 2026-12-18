"""Translations through the API, with a fake translator: asked for before or after the subtitles,
edited, downloaded, zipped, kept, and carried by the videos."""
import io
import threading
import time
import zipfile

from fastapi.testclient import TestClient

from tests.fake_translator import FakeTranslator
from tests.helpers import run_job, start, upload, wait_done
from tests.test_video import clips, make, streams  # noqa: F401  (fixture: small generated videos)


def wait_translation(client, job_id, lang, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = client.get(f"/jobs/{job_id}").json()
        tr = next((t for t in info["translations"] if t["language"] == lang), None)
        if tr and tr["status"] in ("done", "error"):
            return tr
        time.sleep(0.02)
    raise AssertionError(f"translation did not finish: {info['translations']}")


def translate(client, job_id, *languages):
    response = client.post(f"/jobs/{job_id}/translations", json={"languages": list(languages)})
    assert response.status_code == 200, response.text
    return [wait_translation(client, job_id, lang) for lang in languages]


def test_health_lists_the_languages_translation_can_reach(client):
    info = client.get("/health").json()["translation"]
    assert info["available"] is True
    assert {"tr", "nl", "de", "fr", "en"} <= set(info["targets"])


def test_finished_subtitles_are_translated_into_another_language(client, media):
    job_id, info = run_job(client, media["one"])
    assert info["translations"] == [] and info["source_language"] == "en"
    [tr] = translate(client, job_id, "tr")
    assert tr["status"] == "done"
    cues = client.get(f"/jobs/{job_id}/cues", params={"lang": "tr"}).json()
    assert [c["text"] for c in cues] == ["(tr) Hello there.", "(tr) This is a test."]
    assert cues[0]["start"] == 0.0 and cues[0]["words"] == []
    assert FakeTranslator.calls[0] == (["Hello there.", "This is a test."], "en", "tr")
    original = client.get(f"/jobs/{job_id}/cues").json()
    assert [c["text"] for c in original] == ["Hello there.", "This is a test."]


def test_languages_chosen_before_the_run_are_translated_when_the_subtitles_are_done(client, media):
    upload_id = upload(client, media["one"]).json()["upload_id"]
    job_id = start(client, upload_id, translate_to=["nl", "de"]).json()["job_id"]
    wait_done(client, job_id)
    assert wait_translation(client, job_id, "nl")["status"] == "done"
    assert wait_translation(client, job_id, "de")["status"] == "done"
    langs = [t["language"] for t in client.get(f"/jobs/{job_id}").json()["translations"]]
    assert langs == ["nl", "de"]


def test_a_translation_uses_the_subtitles_as_they_were_edited(client, media):
    job_id, _ = run_job(client, media["one"])
    client.put(f"/jobs/{job_id}/cues", json=[{"start": 0.0, "end": 2.0, "text": "Fixed by hand.", "words": []}])
    translate(client, job_id, "fr")
    assert FakeTranslator.calls[0][0] == ["Fixed by hand."]


def test_a_translation_can_be_edited_and_reset_without_touching_the_original(client, media):
    job_id, _ = run_job(client, media["one"])
    translate(client, job_id, "tr")
    edited = [{"start": 0.0, "end": 2.0, "text": "Elle düzeltildi.", "words": []}]
    assert client.put(f"/jobs/{job_id}/cues", params={"lang": "tr"}, json=edited).status_code == 200
    assert "Elle düzeltildi." in client.get(f"/jobs/{job_id}/subtitles", params={"lang": "tr"}).text
    assert client.get(f"/jobs/{job_id}").json()["translations"][0]["edited"] is True
    assert client.get(f"/jobs/{job_id}").json()["edited"] is False
    client.delete(f"/jobs/{job_id}/cues", params={"lang": "tr"})
    assert "(tr) Hello there." in client.get(f"/jobs/{job_id}/subtitles", params={"lang": "tr"}).text


def test_each_language_downloads_in_every_format_named_after_the_file(client, media):
    job_id, _ = run_job(client, media["one"])
    translate(client, job_id, "nl")
    for format in ("srt", "vtt", "txt", "ass"):
        response = client.get(f"/jobs/{job_id}/subtitles", params={"format": format, "lang": "nl"})
        assert response.status_code == 200
        assert "(nl) Hello there." in response.text
        assert f"one%20track.nl.{format}" in response.headers["content-disposition"]


def test_an_unknown_or_unfinished_language_is_refused(client, media):
    job_id, _ = run_job(client, media["one"])
    assert client.get(f"/jobs/{job_id}/cues", params={"lang": "tr"}).status_code == 404
    FakeTranslator.gate = threading.Event()
    client.post(f"/jobs/{job_id}/translations", json={"languages": ["tr"]})
    assert client.get(f"/jobs/{job_id}/cues", params={"lang": "tr"}).status_code == 409
    FakeTranslator.gate.set()
    wait_translation(client, job_id, "tr")


def test_a_language_without_a_model_is_refused(client, media):
    job_id, _ = run_job(client, media["one"])
    response = client.post(f"/jobs/{job_id}/translations", json={"languages": ["xx"]})
    assert response.status_code == 400
    upload_id = upload(client, media["one"]).json()["upload_id"]
    assert start(client, upload_id, translate_to=["xx"]).status_code == 400


def test_the_spoken_language_itself_is_not_translated(client, media):
    job_id, _ = run_job(client, media["one"])
    [tr] = translate(client, job_id, "en")
    assert tr["status"] == "error" and "already" in tr["error"]
    assert FakeTranslator.calls == []


def test_a_failed_translation_shows_its_reason(client, media):
    job_id, _ = run_job(client, media["one"])
    FakeTranslator.fail = "The translation model could not be downloaded."
    [tr] = translate(client, job_id, "tr")
    assert tr["status"] == "error" and "could not be downloaded" in tr["error"]


def test_whisper_translated_subtitles_are_english_for_the_translator(client, media):
    job_id, info = run_job(client, media["one"], language="nl", task="translate")
    assert info["source_language"] == "en"
    translate(client, job_id, "tr")
    assert FakeTranslator.calls[0][1] == "en"


def test_a_translation_can_be_removed(client, media):
    job_id, _ = run_job(client, media["one"])
    translate(client, job_id, "tr")
    assert client.delete(f"/jobs/{job_id}/translations/tr").status_code == 200
    assert client.get(f"/jobs/{job_id}").json()["translations"] == []


def test_the_zip_holds_every_language(client, media):
    a, _ = run_job(client, media["one"])
    b, _ = run_job(client, media["two"])
    translate(client, a, "tr", "nl")
    data = client.get("/zip", params={"jobs": f"{a},{b}", "format": "vtt"}).content
    names = sorted(zipfile.ZipFile(io.BytesIO(data)).namelist())
    assert names == ["one track.nl.vtt", "one track.tr.vtt", "one track.vtt", "two tracks.vtt"]


def test_the_demo_does_not_translate(make_client, media):
    client = make_client(demo=True)
    assert client.get("/health").json()["translation"]["available"] is False
    job_id, _ = run_job(client, media["one"])
    assert client.post(f"/jobs/{job_id}/translations", json={"languages": ["tr"]}).status_code == 403
    upload_id = upload(client, media["one"]).json()["upload_id"]
    assert start(client, upload_id, translate_to=["tr"]).status_code == 403


def test_translations_come_back_after_a_restart(make_app, media, tmp_path):
    def app():
        return TestClient(make_app(token="secret", exit_fn=lambda: None), base_url="http://127.0.0.1",
                          headers={"X-Token": "secret"})
    client = app()
    job_id, _ = run_job(client, media["one"])
    translate(client, job_id, "tr")
    client.put(f"/jobs/{job_id}/cues", params={"lang": "tr"},
               json=[{"start": 0.0, "end": 2.0, "text": "Kept edit.", "words": []}])
    again = app()
    info = again.get(f"/jobs/{job_id}").json()
    assert info["translations"] == [{"language": "tr", "status": "done", "progress": 1.0,
                                     "download_progress": None, "error": None, "edited": True}]
    assert [c["text"] for c in again.get(f"/jobs/{job_id}/cues", params={"lang": "tr"}).json()] == ["Kept edit."]
    again.delete(f"/jobs/{job_id}/cues", params={"lang": "tr"})
    assert "(tr) Hello there." in again.get(f"/jobs/{job_id}/subtitles", params={"lang": "tr"}).text


def test_the_track_video_carries_the_original_and_every_translation(client, clips, tmp_path):
    job_id, _ = run_job(client, clips["wide"])
    translate(client, job_id, "tr", "nl")
    assert make(client, job_id, "track")["status"] == "done"
    out = tmp_path / "tracks.mp4"
    out.write_bytes(client.get(f"/jobs/{job_id}/videos/track/file").content)
    subs = [s for s in streams(out) if s["codec_type"] == "subtitle"]
    assert [s["tags"]["language"] for s in subs] == ["eng", "tur", "nld"]


def test_burned_in_subtitles_use_the_chosen_language(client, clips):
    job_id, _ = run_job(client, clips["wide"])
    translate(client, job_id, "tr")
    response = client.post(f"/jobs/{job_id}/videos/burn", params={"lang": "tr"})
    assert response.status_code == 200
    from tests.test_video import wait_render
    info = wait_render(client, job_id, "burn")
    assert info["status"] == "done" and info["filename"] == "my clip.burned.tr.mp4"
