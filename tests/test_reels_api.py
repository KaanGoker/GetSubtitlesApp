"""Reels captions through the API: the job, its files, an edit and a restart."""
from tests.fakes import FakeWhisper
from tests.helpers import run_job
from tests.test_ass import dialogues
from tests.test_keep import desktop

YELLOW = r"{\1c&H0AD6FF&}"


def test_a_reels_job_gives_short_captions_with_their_words(client, media):
    FakeWhisper.segments = [("So today I want to show you this.", 0.0, 3.2)]
    job_id, info = run_job(client, media["one"], style="reels")
    assert info["status"] == "done" and info["style"] == "reels"
    cues = client.get(f"/jobs/{job_id}/cues").json()
    assert [c["text"] for c in cues] == ["So today I", "want to show", "you this."]
    assert all(1 <= len(c["words"]) <= 3 and len(c["text"]) <= 16 for c in cues)
    assert [w["text"].strip() for c in cues for w in c["words"]] == "So today I want to show you this.".split()


def test_the_ass_of_a_reels_job_lights_each_word_and_the_srt_is_plain(client, media):
    FakeWhisper.segments = [("Hello big world.", 0.0, 1.2)]
    job_id, _ = run_job(client, media["one"], style="reels")
    events = dialogues(client.get(f"/jobs/{job_id}/subtitles", params={"format": "ass"}).text)
    assert [e[9] for e in events] == [f"{YELLOW}Hello{{\\1c&HFFFFFF&}} big world.",
                                      f"Hello {YELLOW}big{{\\1c&HFFFFFF&}} world.",
                                      f"Hello big {YELLOW}world.{{\\1c&HFFFFFF&}}"]
    srt = client.get(f"/jobs/{job_id}/subtitles", params={"format": "srt"}).text
    assert srt == "1\n00:00:00,000 --> 00:00:01,600\nHello big world.\n\n"


def test_edited_words_drive_the_highlight(client, media):
    FakeWhisper.segments = [("Hello world.", 0.0, 1.0)]
    job_id, _ = run_job(client, media["one"], style="reels")
    edited = [{"start": 0.0, "end": 1.0, "text": "Hi there world.",
               "words": [{"text": " Hi", "start": 0.0, "end": 0.2, "probability": 1},
                         {"text": " there", "start": 0.2, "end": 0.6, "probability": 1},
                         {"text": " world.", "start": 0.6, "end": 1.0, "probability": 1}]}]
    assert client.put(f"/jobs/{job_id}/cues", json=edited).status_code == 200
    events = dialogues(client.get(f"/jobs/{job_id}/subtitles", params={"format": "ass"}).text)
    assert [(e[1], e[2]) for e in events] == [("0:00:00.00", "0:00:00.20"), ("0:00:00.20", "0:00:00.60"),
                                              ("0:00:00.60", "0:00:01.00")]
    assert YELLOW + "there" in events[1][9]


def test_a_kept_reels_job_comes_back_with_its_style_and_words(make_app, media, tmp_path):
    FakeWhisper.segments = [("Hello big world.", 0.0, 1.2)]
    client = desktop(make_app, tmp_path)
    job_id, _ = run_job(client, media["one"], style="reels")
    before = client.get(f"/jobs/{job_id}/subtitles", params={"format": "ass"}).text
    assert client.post("/shutdown").status_code == 200

    again = desktop(make_app, tmp_path)
    assert again.get(f"/jobs/{job_id}").json()["style"] == "reels"
    assert again.get(f"/jobs/{job_id}/cues").json()[0]["words"]
    assert again.get(f"/jobs/{job_id}/subtitles", params={"format": "ass"}).text == before


def test_an_unknown_style_is_still_refused(client, media):
    from tests.helpers import start, upload
    upload_id = upload(client, media["one"]).json()["upload_id"]
    assert start(client, upload_id, style="karaoke").status_code == 422


def test_a_saved_caption_text_has_a_length_limit(client, media):
    job_id, _ = run_job(client, media["one"], style="reels")
    too_long = [{"start": 0.0, "end": 1.0, "text": "x" * 501, "words": []}]
    assert client.put(f"/jobs/{job_id}/cues", json=too_long).status_code == 422
    fits = [{"start": 0.0, "end": 1.0, "text": "x" * 500, "words": []}]
    assert client.put(f"/jobs/{job_id}/cues", json=fits).status_code == 200
