"""The web page in a real browser, against the real app with a fake Whisper model."""
import shutil
import threading
import time

import httpx
import pytest

from tests.fake_translator import FakeTranslator
from tests.fakes import FakeWhisper
from tests.helpers import RecordingWhisper
from tests.test_video import clips  # noqa: F401  (fixture: small generated videos)

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect


@pytest.fixture
def open_page(browser, live_server):
    """Start the app and open its page. Returns (page, base url); page.problems lists script errors."""
    contexts = []

    def _open(**app_options):
        base = live_server(**app_options)
        context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        contexts.append(context)
        page = context.new_page()
        page.problems = []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        page.goto(base)
        expect(page.locator("#models .model").first).to_be_visible()
        return page, base

    yield _open
    for context in contexts:
        context.close()


def add(page, *paths):
    page.set_input_files("#file-input", [str(p) for p in paths])


def create(page):
    expect(page.locator("#create")).to_be_enabled()
    page.locator("#create").click()


def make_subtitles(page, path):
    """One file from drop to the open editor."""
    add(page, path)
    create(page)
    expect(page.locator("#editor")).to_be_visible()
    expect(page.locator(".cue")).to_have_count(len(FakeWhisper.segments))


def job_id_of(page):
    return page.evaluate("GS.state.rows[0].jobId")


def saved(page):
    expect(page.locator("#save-state")).to_have_text("Saved")


def srt(base, job_id):
    return httpx.get(f"{base}/jobs/{job_id}/subtitles").text


# ---------- first look ----------

def test_empty_page_invites_a_file_and_cannot_start(open_page):
    page, _ = open_page()
    expect(page.locator("#caption")).to_contain_text("Drop a video or audio file here")
    expect(page.locator("#create")).to_be_disabled()
    expect(page.locator("#models .model")).to_have_count(4)
    expect(page.locator("#close-app")).to_be_hidden()
    assert page.problems == []


def test_time_helpers(open_page):
    page, _ = open_page()
    assert page.evaluate("GS.fmtTime(3725.0406)") == "1:02:05.041"
    assert page.evaluate("GS.fmtTime(4.38)") == "0:04.380"
    assert page.evaluate("GS.parseTime('1:02:05.041')") == pytest.approx(3725.041)
    assert page.evaluate("GS.parseTime('2:03,5')") == pytest.approx(123.5)
    assert page.evaluate("GS.parseTime('63.5')") == pytest.approx(63.5)
    assert page.evaluate("['abc', '1:2:3:4', '1.5:20', ''].map(GS.parseTime)") == [None, None, None, None]


def test_wrap_helper_balances_two_lines(open_page):
    page, _ = open_page()
    text = "This sentence is clearly longer than forty-two characters in total."
    lines = page.evaluate("t => GS.wrapTwo(t, 42)", text).split("\n")
    assert len(lines) == 2 and all(len(line) <= 42 for line in lines)
    assert page.evaluate("GS.wrapTwo('Short one.', 42)") == "Short one."


# ---------- from file to subtitles ----------

def test_one_file_goes_from_drop_to_the_open_editor(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    expect(page.locator(".row-meta")).to_contain_text("Detected: English (97%)")
    expect(page.locator(".row-meta")).to_contain_text("Fast · CPU")
    expect(page.locator(".cue textarea").first).to_have_value("Hello there.")
    expect(page.locator("#settings")).to_be_hidden()
    assert page.problems == []


def test_chosen_language_and_options_reach_the_model(open_page, media):
    page, _ = open_page()
    add(page, media["one"])
    page.locator("#language").select_option("ja")
    page.locator("input[name=task][value=translate]").check(force=True)
    page.locator("input[name=model][value=best]").check(force=True)
    create(page)
    expect(page.locator(".row-meta")).to_contain_text("Japanese")
    call = FakeWhisper.calls[0]
    assert (call["language"], call["task"], call["model_id"]) == ("ja", "translate", "large-v2")


def test_settings_are_remembered_after_a_reload(open_page):
    page, _ = open_page()
    page.locator("#language").select_option("tr")
    page.locator("input[name=style][value=vertical]").check(force=True)
    page.reload()
    expect(page.locator("#language")).to_have_value("tr")
    expect(page.locator("input[name=style][value=vertical]")).to_be_checked()


def test_turbo_with_translation_says_that_best_is_used(open_page):
    page, _ = open_page()
    expect(page.locator("#turbo-note")).to_be_hidden()
    page.locator("input[name=model][value=turbo]").check(force=True)
    page.locator("input[name=task][value=translate]").check(force=True)
    expect(page.locator("#turbo-note")).to_be_visible()


def test_file_with_two_audio_tracks_lets_the_user_pick_one(open_page, media):
    page, _ = open_page()
    add(page, media["two"])
    picker = page.locator(".row-track select")
    expect(picker).to_be_visible()
    expect(picker.locator("option")).to_have_count(2)
    expect(picker.locator("option").nth(1)).to_contain_text("rus")
    picker.select_option("1")
    create(page)
    expect(page.locator(".row.is-done")).to_have_count(1)
    assert FakeWhisper.calls[0]["wav_seconds"] == pytest.approx(3.0, abs=0.15)


def test_file_with_one_audio_track_shows_no_picker(open_page, media):
    page, _ = open_page()
    add(page, media["one"])
    expect(page.locator(".row-meta")).to_contain_text("ready")
    expect(page.locator(".row-track")).to_be_hidden()


def test_unreadable_file_shows_its_error_and_cannot_start(open_page, media):
    page, _ = open_page()
    add(page, media["broken"])
    expect(page.locator(".row.is-error .row-meta")).to_contain_text("could not be read")
    expect(page.locator("#create")).to_be_disabled()


def test_failed_job_shows_the_reason(open_page, media):
    page, _ = open_page()
    FakeWhisper.fail_on_device = {"cpu"}
    add(page, media["one"])
    create(page)
    expect(page.locator(".row.is-error .row-meta")).to_contain_text("cudnn")


def test_two_files_give_two_results_and_a_zip(open_page, media):
    page, _ = open_page()
    add(page, media["one"], media["two"])
    create(page)
    expect(page.locator(".row.is-done")).to_have_count(2)
    expect(page.locator("#zip")).to_be_visible()
    expect(page.locator("#editor")).to_be_hidden()      # with several files the editor waits for a choice
    with page.expect_download() as download:
        page.locator("#zip").click()
    assert download.value.suggested_filename == "subtitles.zip"


def test_download_is_named_after_the_file(open_page, media):
    page, _ = open_page()
    add(page, media["one"])
    create(page)
    expect(page.locator(".row.is-done")).to_have_count(1)
    with page.expect_download() as download:
        page.locator(".row .btn-small", has_text=".vtt").click()
    assert download.value.suggested_filename == "one track.vtt"


def test_a_waiting_file_can_be_removed_and_never_runs(open_page, media):
    page, base = open_page()
    RecordingWhisper.gate = threading.Event()
    add(page, media["one"], media["two"])
    create(page)
    expect(page.locator(".row").nth(1).locator(".row-meta")).to_contain_text("waiting in line (1 ahead)")
    page.locator(".row").nth(1).locator(".btn-x").click()
    expect(page.locator(".row")).to_have_count(1)
    RecordingWhisper.gate.set()
    expect(page.locator(".row.is-done")).to_have_count(1)
    time.sleep(0.3)
    assert len(FakeWhisper.calls) == 1
    assert httpx.get(f"{base}/health").json()["active_jobs"] == 0


def test_screen_caption_follows_the_job(open_page, media):
    page, _ = open_page()
    RecordingWhisper.gate = threading.Event()
    add(page, media["one"])
    expect(page.locator("#caption")).to_contain_text("Ready.")
    create(page)
    expect(page.locator("#caption")).to_contain_text("Listening")
    expect(page.locator("#caption")).not_to_contain_text("%")      # no 0% before the first part is done
    expect(page.locator(".row-meta")).to_contain_text("listening")
    RecordingWhisper.gate.set()
    expect(page.locator("#editor")).to_be_visible()


def test_result_survives_a_page_refresh(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    page.reload()
    expect(page.locator(".row.is-done")).to_have_count(1)
    expect(page.locator(".row-name")).to_have_text("one track.wav")
    page.locator(".row .btn", has_text="Edit").click()
    expect(page.locator(".cue")).to_have_count(2)
    expect(page.locator("#transport")).to_be_visible()      # the file plays from the app after a reload
    assert page.problems == []


def test_creating_again_asks_before_replacing_edits(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    page.locator(".cue textarea").first.fill("Changed.")
    saved(page)
    page.locator("#editor-back").click()
    expect(page.locator("#create")).to_have_text("Create again with these settings")
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.locator("#create").click()
    time.sleep(0.3)
    assert len(FakeWhisper.calls) == 1


# ---------- editor ----------

def test_edited_text_is_saved_and_downloaded(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    page.locator(".cue textarea").first.fill("Hello, Kaan.")
    saved(page)
    assert "Hello, Kaan." in srt(base, job_id_of(page))
    expect(page.locator(".row-meta")).to_contain_text("edited")


def test_split_at_the_cursor_and_join_again(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    area = page.locator(".cue textarea").nth(1)          # "This is a test." from 1.0 to 2.0
    area.focus()
    area.evaluate("a => a.setSelectionRange(7, 7)")
    page.locator(".cue").nth(1).locator(".cue-tools button", has_text="Split").click()
    expect(page.locator(".cue")).to_have_count(3)
    expect(page.locator(".cue textarea").nth(1)).to_have_value("This is")
    expect(page.locator(".cue textarea").nth(2)).to_have_value("a test.")
    saved(page)
    cues = httpx.get(f"{base}/jobs/{job_id_of(page)}/cues").json()
    assert cues[1]["end"] == cues[2]["start"] and 1.0 < cues[1]["end"] < 2.0

    page.locator(".cue").nth(1).hover()
    page.locator(".cue").nth(1).locator(".cue-tools button", has_text="Join").click()
    expect(page.locator(".cue")).to_have_count(2)
    expect(page.locator(".cue textarea").nth(1)).to_have_value("This is a test.")


def test_delete_removes_a_line(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    page.locator(".cue").first.hover()
    page.locator(".cue").first.locator(".cue-tools button", has_text="Delete").click()
    expect(page.locator(".cue")).to_have_count(1)
    saved(page)
    assert "Hello there." not in srt(base, job_id_of(page))


def test_a_wrong_time_is_marked_and_not_saved(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    end = page.locator(".cue").first.locator(".cue-times input").nth(1)
    end.fill("nonsense")
    end.press("Enter")
    expect(end).to_have_class("is-bad")
    end.fill("0:00.000")          # would end before it starts
    end.press("Enter")
    expect(end).to_have_class("is-bad")
    end.fill("0:00.750")
    end.press("Enter")
    expect(end).not_to_have_class("is-bad")
    saved(page)
    assert "00:00:00,000 --> 00:00:00,750" in srt(base, job_id_of(page))


def test_find_and_replace_changes_every_line(open_page, media):
    page, base = open_page()
    FakeWhisper.segments = [("Kan said hello.", 0.0, 1.0), ("Then Kan left.", 1.0, 2.0)]
    make_subtitles(page, media["one"])
    page.locator(".tools summary").click()
    page.locator("#find").fill("Kan")
    page.locator("#replace").fill("Kaan")
    page.locator("#replace-all").click()
    expect(page.locator("#tool-note")).to_have_text("Replaced 2.")
    saved(page)
    assert srt(base, job_id_of(page)).count("Kaan") == 2


def test_moving_every_line_shifts_the_times(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    page.locator(".tools summary").click()
    page.locator("#shift").fill("1.5")
    page.locator("#shift-apply").click()
    saved(page)
    assert srt(base, job_id_of(page)).startswith("1\n00:00:01,500 --> 00:00:02,500\n")


def test_undo_all_edits_brings_the_first_result_back(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    page.locator(".cue textarea").first.fill("Changed.")
    saved(page)
    page.locator(".tools summary").click()
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#reset-edits").click()
    expect(page.locator(".cue textarea").first).to_have_value("Hello there.")
    assert "Hello there." in srt(base, job_id_of(page))
    expect(page.locator(".row-meta")).not_to_contain_text("edited")


def test_a_line_that_is_too_long_is_marked(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    count = page.locator(".cue").first.locator(".cue-count")
    expect(count).to_have_text("12/42")
    expect(count).not_to_have_class("cue-count is-over")
    page.locator(".cue textarea").first.fill("x" * 50)
    expect(count).to_have_text("50/42")
    expect(count).to_have_class("cue-count is-over")


def test_a_line_too_fast_to_read_is_marked_while_its_text_and_time_change(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    first, second = page.locator(".cue").nth(0), page.locator(".cue").nth(1)
    note = page.locator("#fast-note")
    expect(first.locator(".cue-cps")).to_be_hidden()
    expect(note).to_be_hidden()

    first.locator("textarea").fill("This line has far too many words.")     # 34 characters in about a second
    expect(first.locator(".cue-cps")).to_be_visible()
    expect(first.locator(".cue-cps")).to_contain_text("cps")
    expect(note).to_contain_text("1 line is too fast to read")
    second.locator("textarea").fill("And this one has too many as well.")
    expect(note).to_contain_text("2 lines are too fast to read")
    page.locator("#fast-next").click()
    expect(first.locator("textarea")).to_be_focused()
    page.locator("#fast-next").click()
    expect(second.locator("textarea")).to_be_focused()

    start = page.evaluate("GS.state.cues[0].start")
    end = first.locator("input").nth(1)
    end.fill(page.evaluate("s => GS.fmtTime(s)", start + 3))                # more time to read it
    end.press("Tab")
    expect(first.locator(".cue-cps")).to_be_hidden()
    expect(note).to_contain_text("1 line is too fast to read")
    saved(page)
    assert page.problems == []


def test_the_screen_shows_the_line_at_the_playback_position(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    expect(page.locator("#transport")).to_be_visible()
    page.evaluate("document.getElementById('player').currentTime = 1.4")
    expect(page.locator("#caption")).to_have_text("This is a test.")
    expect(page.locator(".cue.is-now textarea")).to_have_value("This is a test.")


def test_the_screen_shows_the_line_being_typed(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    area = page.locator(".cue textarea").first
    area.fill("Typed just now.")
    expect(page.locator("#caption")).to_have_text("Typed just now.")


def test_a_file_the_browser_cannot_play_can_still_be_edited(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["unplayable"])
    expect(page.locator("#caption")).to_contain_text("cannot be played here")
    expect(page.locator("#transport")).to_be_hidden()
    page.locator(".cue textarea").first.fill("Still editable.")
    saved(page)
    assert "Still editable." in srt(base, job_id_of(page))


def test_back_to_settings_closes_the_editor(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    page.locator("#editor-back").click()
    expect(page.locator("#settings")).to_be_visible()
    expect(page.locator("#editor")).to_be_hidden()
    expect(page.locator("#caption")).to_contain_text("Done.")


# ---------- nothing is lost when the tab or the app closes ----------

def test_edited_subtitles_can_be_opened_again_after_the_app_restarts(open_page, media, live_server):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    page.locator(".cue textarea").first.fill("Kept after a restart.")
    saved(page)
    live_server.servers[-1].should_exit = True

    page, _ = open_page()               # the same folder; another port, so the page remembers nothing
    expect(page.locator("#rows .row")).to_have_count(0)
    recent = page.locator("#recent")
    expect(recent).to_be_visible()
    expect(recent.locator(".row-name")).to_have_text("one track.wav")
    expect(recent.locator(".row-meta")).to_contain_text("edited")
    recent.locator(".btn", has_text="Open").click()
    expect(page.locator("#editor")).to_be_visible()
    expect(page.locator(".cue textarea").first).to_have_value("Kept after a restart.")
    expect(recent).to_be_hidden()
    assert page.problems == []


def test_kept_subtitles_whose_file_copy_is_gone_can_still_be_edited(open_page, media, live_server, tmp_path):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    live_server.servers[-1].should_exit = True
    for copy in (tmp_path / "data").glob("*.src"):
        copy.unlink()                    # its days are over

    page, _ = open_page()
    expect(page.locator("#recent .row-meta")).to_contain_text("file no longer kept")
    page.locator("#recent .btn", has_text="Open").click()
    expect(page.locator("#caption")).to_contain_text("The file is no longer kept in the app.")
    expect(page.locator(".cue textarea").first).to_have_value("Hello there.")


def test_a_batch_that_stopped_with_the_app_resumes_with_one_click(open_page, media, tmp_path):
    page, _ = open_page()
    RecordingWhisper.gate = threading.Event()
    add(page, media["one"], media["two"])
    create(page)
    expect(page.locator(".row").nth(1).locator(".row-meta")).to_contain_text("waiting in line")
    shutil.copytree(tmp_path / "data", tmp_path / "after")     # the power goes: only the disk counts

    page, _ = open_page(data_dir=tmp_path / "after")
    expect(page.locator("#resume")).to_contain_text("2 files stopped when the app closed.")
    expect(page.locator("#recent .row-meta").first).to_contain_text("stopped when the app closed")
    RecordingWhisper.gate.set()
    page.locator("#resume-go").click()
    expect(page.locator("#rows .row.is-done")).to_have_count(2)
    expect(page.locator("#resume")).to_be_hidden()
    expect(page.locator("#recent")).to_be_hidden()
    assert page.problems == []


def test_removing_a_finished_file_keeps_it_under_earlier_work_until_it_is_deleted(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    job_id = job_id_of(page)
    page.locator(".row .btn-x").click()
    expect(page.locator("#rows .row")).to_have_count(0)
    expect(page.locator("#recent .row")).to_have_count(1)
    assert httpx.get(f"{base}/jobs/{job_id}").status_code == 200
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#recent .btn-x").click()
    expect(page.locator("#recent")).to_be_hidden()
    assert httpx.get(f"{base}/jobs/{job_id}").status_code == 404


def test_footer_says_how_much_work_is_kept_and_for_how_long(open_page, media, tmp_path):
    page, _ = open_page(token="secret", storage_dir=tmp_path / "GetSubtitles", models_cache=tmp_path / "hf")
    make_subtitles(page, media["one"])
    work = page.locator("#storage-work")
    expect(work).to_contain_text("Your work: 1 file")
    expect(work).to_contain_text("3 days")
    expect(work).to_contain_text("90 days")


def test_the_demo_shows_no_earlier_work(open_page, media, live_server):
    page, _ = open_page(demo=True)
    make_subtitles(page, media["one"])
    page.locator(".row .btn-x").click()
    expect(page.locator("#rows .row")).to_have_count(0)
    expect(page.locator("#recent")).to_be_hidden()
    expect(page.locator("#resume")).to_be_hidden()


# ---------- the app around the page ----------

def test_open_page_counts_as_an_open_tab(open_page):
    page, base = open_page()
    deadline = time.time() + 5
    while httpx.get(f"{base}/health").json()["open_tabs"] != 1:
        assert time.time() < deadline
        time.sleep(0.05)


def test_demo_runs_one_model_and_points_to_the_app_for_the_others(open_page):
    page, _ = open_page(demo=True)
    expect(page.locator("#models .model")).to_have_count(4)
    expect(page.locator("#models input:enabled")).to_have_count(1)
    expect(page.locator("#models input:checked")).to_have_value("fast")
    expect(page.locator("#models .model-off")).to_have_count(3)
    link = page.locator("#models .model-off a").first
    expect(link).to_have_attribute("href", "https://github.com/KaanGoker/GetSubtitlesApp/releases/latest")
    expect(page.locator("#demo")).to_be_visible()
    expect(page.locator("#demo-limit")).to_have_text("500")
    expect(page.locator("#privacy-demo")).to_be_visible()
    expect(page.locator("#clear-all")).to_be_hidden()
    expect(page.locator("#close-app")).to_be_hidden()


def test_demo_banner_says_what_the_demo_is_and_where_the_app_is(open_page):
    page, _ = open_page(demo=True)
    banner = page.locator("#demo")
    expect(banner).to_contain_text("shared processor")
    expect(banner).to_contain_text("500 MB and 30 minutes")
    expect(banner.locator("a", has_text="Download the app")).to_be_visible()
    expect(banner.locator("a", has_text="GitHub")).to_be_visible()
    assert httpx.get(f"{page.url}health").json()["open_tabs"] == 0     # no presence stream in the demo


def test_demo_refuses_a_too_large_file_before_sending_it(open_page, media, tmp_path):
    page, _ = open_page(demo=True, max_upload_bytes=1024)
    add(page, media["one"])
    expect(page.locator(".row.is-error .row-meta")).to_contain_text("The demo takes files up to")
    assert list((tmp_path / "data").glob("*.src")) == []
    expect(page.locator("#create")).to_be_disabled()


def test_demo_shows_the_place_in_line_behind_other_visitors(open_page, media):
    page, base = open_page(demo=True)
    RecordingWhisper.gate = threading.Event()
    with open(media["one"], "rb") as f:                         # another visitor, already running
        other = httpx.post(f"{base}/uploads", params={"filename": "other.wav"}, content=f.read()).json()
    httpx.post(f"{base}/jobs", json={"upload_id": other["upload_id"]})
    add(page, media["one"])
    create(page)
    expect(page.locator("#caption")).to_contain_text("Waiting in line.")
    expect(page.locator("#caption")).to_contain_text("1 file is ahead of yours.")
    RecordingWhisper.gate.set()
    expect(page.locator("#editor")).to_be_visible()


def test_the_app_page_still_says_starting_and_keeps_its_texts(open_page):
    page, base = open_page()
    expect(page.locator("#demo")).to_be_hidden()
    assert "Start GetSubtitles again" in page.locator("#offline").text_content()
    expect(page.locator("#device")).to_have_attribute("title", "The models run on the processor. "
                                                     "Fast and Balanced are the practical choices.")


def test_with_a_token_the_page_works_and_can_close_the_app(open_page, media):
    closed = []
    page, _ = open_page(token="secret", exit_fn=lambda: closed.append(1))
    make_subtitles(page, media["one"])
    page.locator(".cue textarea").first.fill("With a token.")
    saved(page)
    page.locator("#close-app").click()
    expect(page.locator(".closed")).to_contain_text("Closed. You can close this tab.")
    assert closed == [1]


def test_free_memory_removes_the_files(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    job_id = job_id_of(page)
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#clear-all").click()
    expect(page.locator(".row")).to_have_count(0)
    expect(page.locator("#settings")).to_be_visible()
    assert httpx.get(f"{base}/jobs/{job_id}").status_code == 404


def test_page_says_when_the_app_is_gone(open_page, live_server):
    page, _ = open_page()
    expect(page.locator("#offline")).to_be_hidden()
    live_server.servers[-1].should_exit = True
    expect(page.locator("#offline")).to_be_visible(timeout=15000)


def test_a_full_length_line_stays_on_one_line_on_the_screen(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    page.locator(".cue textarea").first.fill("ask not what your country can do for you. x")   # 42 characters
    caption = page.locator("#caption")
    expect(caption).to_have_text("ask not what your country can do for you. x")
    lines = caption.evaluate("n => Math.round(n.getBoundingClientRect().height / parseFloat(getComputedStyle(n).lineHeight))")
    assert lines == 1


def test_first_run_shows_the_model_download(open_page, media):
    gate = threading.Event()

    def download(size, on_progress):
        on_progress(0.4)
        gate.wait(timeout=10)
        return size

    page, _ = open_page(download=download)
    add(page, media["one"])
    create(page)
    expect(page.locator(".row-meta")).to_contain_text("downloading the model: 40%")
    expect(page.locator("#caption")).to_contain_text("Downloading the model")
    gate.set()
    expect(page.locator("#editor")).to_be_visible()


def test_on_a_phone_wide_screen_nothing_is_squeezed_or_cut_off(open_page, media):
    page, _ = open_page()
    page.set_viewport_size({"width": 390, "height": 844})
    make_subtitles(page, media["one"])
    assert page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth") == 0
    assert page.locator(".row-name").bounding_box()["width"] > 250      # the name has the full row
    assert page.locator(".row-meta").bounding_box()["height"] < 50      # the status is not a column of words
    expect(page.locator(".cue-count").first).to_be_in_viewport()
    box = page.locator(".cue-count").first.bounding_box()
    assert box["x"] + box["width"] <= 390


def test_footer_shows_where_models_are_kept_and_opens_the_folder(open_page, tmp_path):
    opened = []
    storage = tmp_path / "GetSubtitles"
    snapshot = storage / "hf" / "hub" / "models--Systran--faster-whisper-small" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"x" * 3 * 1024 * 1024)
    page, _ = open_page(token="secret", storage_dir=storage, models_cache=storage / "hf" / "hub",
                        open_folder=opened.append)
    expect(page.locator("#storage")).to_be_visible()
    expect(page.locator("#storage")).to_contain_text(str(storage))
    expect(page.locator("#storage")).to_contain_text("Fast 3.0 MB")
    page.locator("#open-storage").click()
    for _ in range(50):
        if opened:
            break
        time.sleep(0.05)
    assert opened == [storage]
    assert page.problems == []


def test_footer_shows_the_models_beside_the_app(open_page, tmp_path):
    opened = []
    (tmp_path / "models" / "large-v2").mkdir(parents=True)
    (tmp_path / "models" / "large-v2" / "model.bin").write_bytes(b"x" * 2 * 1024 * 1024)
    page, _ = open_page(token="secret", storage_dir=tmp_path / "GetSubtitles", models_cache=tmp_path / "empty",
                        open_folder=opened.append)
    expect(page.locator("#storage-beside")).to_be_visible()
    expect(page.locator("#storage-beside")).to_contain_text(str(tmp_path / "models"))
    expect(page.locator("#storage")).to_contain_text("Models on this computer: Best 2.0 MB.")
    page.locator("#open-beside").click()
    for _ in range(50):
        if opened:
            break
        time.sleep(0.05)
    assert opened == [tmp_path / "models"]
    assert page.problems == []


def test_footer_lists_a_model_once_and_says_the_downloaded_copy_is_not_needed(open_page, tmp_path):
    (tmp_path / "models" / "small").mkdir(parents=True)
    (tmp_path / "models" / "small" / "model.bin").write_bytes(b"x" * 2 * 1024 * 1024)
    storage = tmp_path / "GetSubtitles"
    snapshot = storage / "hf" / "hub" / "models--Systran--faster-whisper-small" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"x" * 3 * 1024 * 1024)
    page, _ = open_page(token="secret", storage_dir=storage, models_cache=storage / "hf" / "hub")
    expect(page.locator("#storage-models")).to_have_text(
        "Models on this computer: Fast 2.0 MB. The app uses the Fast next to it, "
        "so the downloaded copy (3.0 MB) is not needed.")


def test_footer_has_a_feedback_mail_link(open_page):
    page, _ = open_page()
    href = page.locator("#feedback-link").get_attribute("href")
    assert href.startswith("mailto:nadirkaangoker@gmail.com?subject=GetSubtitles%20feedback")


def test_footer_hides_storage_without_a_folder(open_page):
    page, _ = open_page()
    expect(page.locator("#storage")).to_be_hidden()


def test_each_model_choice_names_its_whisper_model(open_page):
    page, _ = open_page()
    expect(page.locator(".model").first).to_contain_text("Whisper small")
    expect(page.locator("#models")).to_contain_text("Whisper large-v2")


def test_gpu_offer_downloads_gpu_support(open_page, tmp_path):
    done = []

    def fake_install(folder, on_progress):
        on_progress(1.0)
        done.append(folder)

    page, _ = open_page(token="secret", storage_dir=tmp_path, gpu_install=fake_install, gpu_present=lambda: True)
    expect(page.locator("#gpu-offer")).to_be_visible()
    expect(page.locator("#gpu-offer")).to_contain_text("NVIDIA")
    page.locator("#gpu-install").click()
    for _ in range(50):
        if done:
            break
        time.sleep(0.05)
    assert done == [tmp_path / "cuda"]
    assert page.problems == []


def test_gpu_offer_shows_the_download_going_up(open_page, tmp_path):
    step = threading.Event()

    def slow_install(folder, on_progress):
        folder.mkdir(parents=True)
        for fraction in (0.1, 0.5, 0.995):
            on_progress(fraction)
            step.wait(5)
            step.clear()

    page, _ = open_page(token="secret", storage_dir=tmp_path, gpu_install=slow_install, gpu_present=lambda: True)
    page.locator("#gpu-install").click()
    expect(page.locator("#gpu-offer")).to_contain_text("10%")
    step.set()
    expect(page.locator("#gpu-offer")).to_contain_text("50%")
    step.set()
    expect(page.locator("#gpu-offer")).to_contain_text("unpacking")
    step.set()
    # the fake engine stays on the CPU, so the page says the GPU could not be used
    expect(page.locator("#gpu-offer")).to_contain_text("could not be used")
    expect(page.locator("#gpu-install")).to_be_hidden()
    assert page.problems == []


def test_gpu_offer_is_hidden_without_a_gpu(open_page, tmp_path):
    page, _ = open_page(token="secret", storage_dir=tmp_path, gpu_install=lambda f, p: None,
                        gpu_present=lambda: False)
    expect(page.locator("#gpu-offer")).to_be_hidden()


# ---------- names and terms ----------

def test_names_and_terms_reach_the_model_for_every_file_and_are_remembered(open_page, media):
    page, _ = open_page()
    field = page.locator("#hotwords")
    expect(field).to_have_attribute("placeholder", "Kaan Goker, Leuven, Klikers")
    expect(field).to_have_attribute("maxlength", "200")
    field.fill("Tilki, Dilruba")
    add(page, media["one"], media["two"])
    create(page)
    expect(page.locator(".row.is-done")).to_have_count(2)
    assert sorted(c["hotwords"] for c in FakeWhisper.calls) == ["Tilki, Dilruba", "Tilki, Dilruba"]
    page.reload()
    expect(page.locator("#hotwords")).to_have_value("Tilki, Dilruba")


# ---------- words the model was unsure of ----------

def unsure(page):
    return page.locator(".cue mark.unsure")


def test_unsure_words_are_marked_and_the_marks_go_when_the_line_is_edited(open_page, media):
    FakeWhisper.probabilities = {"there.": 0.31, "test.": 0.2, "is": 0.5}   # 0.5 is not unsure
    page, base = open_page()
    make_subtitles(page, media["one"])
    expect(unsure(page)).to_have_text(["there.", "test."])
    expect(page.locator(".cue").first.locator(".cue-unsure")).to_have_text("1 unsure")
    expect(page.locator("#unsure-hint")).to_be_visible()
    expect(page.locator("#unsure-hint")).to_contain_text("Alt+N")
    page.locator(".cue textarea").first.fill("Hello there, Kaan.")
    expect(unsure(page)).to_have_text(["test."])
    expect(page.locator(".cue").first.locator(".cue-unsure")).to_have_text("")
    saved(page)
    page.locator("#editor-back").click()                       # the saved marks come back on reopening
    page.locator(".row button", has_text="Edit").click()
    expect(unsure(page)).to_have_text(["test."])
    assert page.problems == []


def test_without_unsure_words_there_are_no_marks_and_no_hint(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    expect(unsure(page)).to_have_count(0)
    expect(page.locator("#unsure-hint")).to_be_hidden()


def test_alt_n_jumps_to_the_next_unsure_word_and_wraps_around(open_page, media):
    FakeWhisper.probabilities = {"Hello": 0.3, "is": 0.4}
    page, _ = open_page()
    make_subtitles(page, media["one"])
    areas = page.locator(".cue textarea")
    selection = "() => [document.activeElement.value.slice(document.activeElement.selectionStart, document.activeElement.selectionEnd), [...document.querySelectorAll('.cue textarea')].indexOf(document.activeElement)]"
    page.keyboard.press("Alt+n")
    assert page.evaluate(selection) == ["Hello", 0]
    page.keyboard.press("Alt+n")
    assert page.evaluate(selection) == ["is", 1]
    page.keyboard.press("Alt+n")
    assert page.evaluate(selection) == ["Hello", 0]
    expect(areas.first).to_have_value("Hello there.")          # jumping types nothing


def test_split_and_join_keep_the_marks(open_page, media):
    FakeWhisper.segments = [("Hello there my friend.", 0.0, 2.0)]
    FakeWhisper.probabilities = {"Hello": 0.3, "friend.": 0.2}
    page, _ = open_page()
    make_subtitles(page, media["one"])
    page.locator(".cue").first.hover()
    page.locator(".cue-tools button", has_text="Split").first.click()
    expect(page.locator(".cue")).to_have_count(2)
    expect(unsure(page)).to_have_text(["Hello", "friend."])
    page.locator(".cue").first.hover()
    page.locator(".cue-tools button", has_text="Join").first.click()
    expect(page.locator(".cue")).to_have_count(1)
    expect(unsure(page)).to_have_text(["Hello", "friend."])


def test_unsure_word_helper_finds_each_word_in_the_line(open_page):
    page, _ = open_page()
    found = page.evaluate("""GS.unsureRanges('Hello there,\\nmy friend.', [
        {text: ' Hello', probability: 0.9}, {text: ' there,', probability: 0.1},
        {text: ' my', probability: 0.49}, {text: ' friend.', probability: 0.5}]).map(r => [r.start, r.end])""")
    assert found == [[6, 12], [13, 15]]
    assert page.evaluate("GS.UNSURE_BELOW") == 0.5


# ---------- videos made from the subtitles ----------


def test_audio_files_get_no_video_buttons(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    expect(page.locator("#video-out")).to_be_hidden()
    expect(page.locator(".editor-foot [data-format=ass]")).to_be_visible()


def test_ass_downloads_from_the_editor(open_page, clips):
    page, _ = open_page()
    make_subtitles(page, clips["wide"])
    with page.expect_download() as info:
        page.locator(".editor-foot [data-format=ass]").click()
    assert info.value.suggested_filename == "my clip.ass"


def test_video_with_a_subtitle_track_downloads(open_page, clips):
    page, _ = open_page()
    make_subtitles(page, clips["wide"])
    expect(page.locator("#video-out")).to_be_visible()
    with page.expect_download(timeout=20000) as info:
        page.locator("#video-track").click()
    assert info.value.suggested_filename == "my clip.subtitled.mp4"
    expect(page.locator("#video-text")).to_contain_text("my clip.subtitled.mp4")
    assert page.problems == []


def test_a_made_video_counts_in_the_storage_line(open_page, clips, tmp_path):
    page, _ = open_page(token="secret", storage_dir=tmp_path / "GetSubtitles", models_cache=tmp_path / "hf")
    make_subtitles(page, clips["wide"])
    work = page.locator("#storage-work")
    expect(work).to_contain_text("Your work: 1 file")
    before = work.text_content()
    with page.expect_download(timeout=20000):
        page.locator("#video-track").click()
    expect(work).not_to_have_text(before)
    expect(work).to_contain_text("Your work: 1 file")


def test_burned_in_video_shows_progress_and_downloads(open_page, clips):
    page, _ = open_page()
    make_subtitles(page, clips["wide"])
    with page.expect_download(timeout=30000) as info:
        page.locator("#video-burn").click()
        expect(page.locator("#video-burn")).to_be_disabled()
    assert info.value.suggested_filename == "my clip.burned.mp4"
    expect(page.locator("#video-burn")).to_be_enabled()
    expect(page.locator("#video-cancel")).to_be_hidden()
    assert page.problems == []


def test_a_burn_can_be_cancelled_from_the_page(open_page, clips):
    page, _ = open_page()
    make_subtitles(page, clips["wide"])
    page.route("**/videos/burn", lambda route: route.fulfill(json={   # hold the render at 40%
        "kind": "burn", "status": "running", "progress": 0.4, "error": None, "filename": None})
        if route.request.method == "GET" else route.continue_())
    page.locator("#video-burn").click()
    expect(page.locator("#video-text")).to_contain_text("40%")
    expect(page.locator("#video-cancel")).to_be_visible()
    page.locator("#video-cancel").click()
    expect(page.locator("#video-text")).to_have_text("Cancelled.")
    expect(page.locator("#video-burn")).to_be_enabled()


def test_a_failed_render_says_why(open_page, clips):
    page, _ = open_page()
    make_subtitles(page, clips["wide"])
    page.route("**/videos/burn", lambda route: route.fulfill(json={
        "kind": "burn", "status": "error", "progress": 0, "filename": None,
        "error": "The video could not be made: Error initializing filter 'subtitles'"})
        if route.request.method == "GET" else route.continue_())
    page.locator("#video-burn").click()
    expect(page.locator("#video-text")).to_contain_text("Error initializing filter")
    expect(page.locator("#video-status")).to_have_class("video-status is-error")


def test_the_demo_offers_the_track_and_points_to_the_app_for_burning(open_page, clips):
    page, _ = open_page(demo=True)
    make_subtitles(page, clips["wide"])
    expect(page.locator("#video-track")).to_be_enabled()
    expect(page.locator("#video-burn")).to_be_disabled()
    expect(page.locator("#video-burn-note")).to_be_visible()
    expect(page.locator("#video-burn-note a")).to_have_attribute(
        "href", "https://github.com/KaanGoker/GetSubtitlesApp/releases/latest")


# ---------- translations ----------

def translate_open(page, lang):
    page.locator("#translate-to").select_option(lang)
    page.locator("#translate-go").click()


def test_the_editor_translates_and_switches_between_languages(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    expect(page.locator("#langs .lang-tab")).to_have_count(1)
    expect(page.locator("#langs .lang-tab").first).to_have_text("Original · English")
    translate_open(page, "tr")
    tab = page.locator('#langs [data-lang="tr"]')
    expect(tab).to_have_text("Turkish")
    expect(tab).to_be_enabled()
    tab.click()
    expect(tab).to_have_attribute("aria-selected", "true")
    expect(page.locator(".cue textarea").first).to_have_value("(tr) Hello there.")
    page.locator('#langs [data-lang=""]').click()
    expect(page.locator(".cue textarea").first).to_have_value("Hello there.")
    expect(page.locator(".row-meta")).to_contain_text("also in Turkish")
    assert page.problems == []


def test_an_edit_in_a_translation_is_saved_to_that_language_only(open_page, media):
    page, base = open_page()
    make_subtitles(page, media["one"])
    translate_open(page, "nl")
    page.locator('#langs [data-lang="nl"]').click()
    expect(page.locator(".cue textarea").first).to_have_value("(nl) Hello there.")
    page.locator(".cue textarea").first.fill("Hallo daar.")
    saved(page)
    job_id = job_id_of(page)
    assert "Hallo daar." in httpx.get(f"{base}/jobs/{job_id}/subtitles?lang=nl").text
    assert "Hallo daar." not in httpx.get(f"{base}/jobs/{job_id}/subtitles").text


def test_downloads_follow_the_language_shown(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    translate_open(page, "de")
    page.locator('#langs [data-lang="de"]').click()
    expect(page.locator(".cue textarea").first).to_have_value("(de) Hello there.")
    with page.expect_download() as info:
        page.locator('.editor-foot [data-format="vtt"]').click()
    assert info.value.suggested_filename == "one track.de.vtt"


def test_a_running_translation_shows_its_progress_and_cannot_be_opened_yet(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    FakeTranslator.gate = threading.Event()
    translate_open(page, "fr")
    tab = page.locator('#langs [data-lang="fr"]')
    expect(tab).to_be_disabled()
    FakeTranslator.gate.set()
    expect(tab).to_be_enabled()


def test_languages_chosen_in_the_settings_are_translated_after_the_run(open_page, media):
    page, _ = open_page()
    page.locator("#translate-add").select_option("tr")
    page.locator("#translate-add").select_option("nl")
    expect(page.locator("#translate-chips .lang-chip")).to_have_count(2)
    page.reload()
    expect(page.locator("#translate-chips .lang-chip")).to_have_count(2)      # remembered
    make_subtitles(page, media["one"])
    expect(page.locator('#langs [data-lang="tr"]')).to_be_enabled()
    expect(page.locator('#langs [data-lang="nl"]')).to_be_enabled()
    assert {c[2] for c in FakeTranslator.calls} == {"tr", "nl"}


def test_a_failed_translation_says_why(open_page, media):
    page, _ = open_page()
    make_subtitles(page, media["one"])
    FakeTranslator.fail = "The translation model could not be downloaded."
    translate_open(page, "tr")
    expect(page.locator("#lang-note")).to_contain_text("could not be downloaded")
    expect(page.locator('#langs [data-lang="tr"]')).to_contain_text("failed")


def test_burn_in_names_the_language_shown(open_page, clips):
    page, _ = open_page()
    make_subtitles(page, clips["wide"])
    translate_open(page, "tr")
    page.locator('#langs [data-lang="tr"]').click()
    expect(page.locator("#video-burn")).to_have_text("Video with burned-in subtitles (Turkish)")


def test_the_demo_points_to_the_app_for_translation(open_page, media):
    page, _ = open_page(demo=True)
    expect(page.locator("#translate-demo")).to_be_visible()
    expect(page.locator("#translate-add")).to_be_disabled()
    make_subtitles(page, media["one"])
    expect(page.locator("#translate-more")).to_be_hidden()


# ---------- the last edit, when the tab closes right after it ----------

def long_file(page, media, words=12):
    """300 lines with words: together far above the 64 KB a closing page may send."""
    FakeWhisper.segments = [(" ".join(f"w{i}" for _ in range(words)), i * 4.0, i * 4.0 + 4) for i in range(300)]
    make_subtitles(page, media["one"])
    assert page.evaluate("JSON.stringify(GS.state.cues.map((c) => c.words)).length") > 64 * 1024


def kept_cues(base, job_id, done):
    deadline = time.time() + 5
    while True:
        cues = httpx.get(f"{base}/jobs/{job_id}/cues").json()
        if done(cues) or time.time() > deadline:
            return cues
        time.sleep(0.05)


def test_the_last_edit_is_saved_when_the_tab_closes_at_once(open_page, media):
    page, base = open_page()
    long_file(page, media)
    job_id = job_id_of(page)
    before = httpx.get(f"{base}/jobs/{job_id}/cues").json()
    page.locator(".cue textarea").nth(250).fill("The last edit.")
    page.goto("about:blank")
    cues = kept_cues(base, job_id, lambda c: c[250]["text"] == "The last edit.")
    assert cues[250]["text"] == "The last edit."
    assert cues[:250] + cues[251:] == before[:250] + before[251:]       # every other line, with its words


def test_a_split_and_an_edit_before_the_tab_closes_are_both_saved(open_page, media):
    page, base = open_page()
    long_file(page, media)
    job_id = job_id_of(page)
    page.evaluate("""() => {            // a normal save never gets through: the page closes before it is done
        const real = window.fetch;
        window.fetch = (url, options = {}) => options.method === "PUT" ? new Promise(() => {}) : real(url, options);
    }""")
    page.locator(".cue").nth(100).hover()
    page.locator(".cue").nth(100).get_by_role("button", name="Split").click()
    page.locator(".cue textarea").nth(200).fill("Edited after the split.")
    page.goto("about:blank")
    cues = kept_cues(base, job_id, lambda c: len(c) == 301)
    assert len(cues) == 301 and cues[200]["text"] == "Edited after the split."
    assert cues[100]["words"] and cues[101]["words"]


def test_the_edit_is_sent_when_the_page_goes_to_the_background(open_page, media):
    page, base = open_page()
    long_file(page, media)
    job_id = job_id_of(page)
    page.evaluate("""() => {
        const area = document.querySelectorAll(".cue textarea")[7];
        area.value = "Sent from the background.";
        area.dispatchEvent(new Event("input"));
        Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true });
        document.dispatchEvent(new Event("visibilitychange"));
        if (GS.state.saveTimer) throw new Error("still waiting");
    }""")
    assert kept_cues(base, job_id, lambda c: c[7]["text"].startswith("Sent"))[7]["text"] == "Sent from the background."
    saved(page)
    assert page.problems == []


def test_a_closing_reels_tab_keeps_the_word_times(open_page, media):
    page, base = open_page()
    page.locator("input[name=style][value=reels]").check(force=True)
    FakeWhisper.segments = [("One two.", i * 1.0, i + 1.0) for i in range(300)]
    make_subtitles(page, media["one"])
    job_id = job_id_of(page)
    page.locator(".cue textarea").nth(299).fill("One three.")
    page.goto("about:blank")
    last = kept_cues(base, job_id, lambda c: c[299]["text"] == "One three.")[299]
    assert [(w["text"], w["start"], w["end"]) for w in last["words"]] == [(" One", 299.0, 299.5), (" three.", 299.5, 300.0)]
