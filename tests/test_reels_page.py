"""Reels captions in the page: the preview over the video lights the spoken word, edits keep the words."""
import re

import httpx
import pytest

from tests.fakes import FakeWhisper
from tests.test_page import add, create, job_id_of, open_page, saved  # noqa: F401  (fixture)
from tests.test_reels import YELLOW
from tests.test_ass import dialogues
from tests.test_video import clips  # noqa: F401  (fixture: small generated videos)

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect


def make_reels(page, path, captions):
    page.locator("input[name=style][value=reels]").check(force=True)
    add(page, path)
    create(page)
    expect(page.locator("#editor")).to_be_visible()
    expect(page.locator(".cue")).to_have_count(captions)
    expect(page.locator("#transport")).to_be_visible()


def at(page, seconds):
    page.evaluate(f"document.getElementById('player').currentTime = {seconds}")


def words(page, index=0):
    return page.evaluate(f"GS.state.cues[{index}].words.map(w => [w.text.trim(), w.start, w.end])")


def test_reels_is_a_third_style_next_to_the_others(open_page):
    page, _ = open_page()
    expect(page.locator("input[name=style]")).to_have_count(3)
    expect(page.locator("#style label").nth(2)).to_have_text("Reels")
    page.locator("input[name=style][value=reels]").check(force=True)
    page.reload()
    expect(page.locator("input[name=style][value=reels]")).to_be_checked()


def test_the_preview_lights_the_word_being_spoken(open_page, clips):
    FakeWhisper.segments = [("Hello big world.", 0.0, 1.5)]       # words 0 to 0.5, 0.5 to 1, 1 to 1.5 s
    page, _ = open_page()
    make_reels(page, clips["tall"], 1)
    lit = page.locator("#caption .is-lit")
    for seconds, word in ((0.1, "Hello"), (0.7, "big"), (1.2, "world.")):
        at(page, seconds)
        expect(lit).to_have_text(word)
        expect(page.locator("#caption")).to_have_text("Hello big world.")
    expect(lit).to_have_css("color", "rgb(255, 214, 10)")
    expect(page.locator("#caption .w").first).to_have_css("color", "rgb(255, 255, 255)")

    # sized like the burned video: 16 characters of bold text across 80% of the width
    look = page.evaluate("""(() => { const s = document.getElementById('screen'), c = document.getElementById('caption');
        return [s.clientWidth, s.clientHeight, parseFloat(getComputedStyle(c).fontSize),
                getComputedStyle(c).fontWeight, s.getBoundingClientRect().bottom - c.getBoundingClientRect().bottom]; })()""")
    width, height, font, weight, bottom = look
    assert height > width
    assert font == pytest.approx(width * 0.8 / (16 * 0.58), abs=1)
    assert weight == "700"
    assert bottom == pytest.approx(height * 0.30, abs=2)
    assert page.problems == []


def test_typing_new_words_shares_the_time_out_by_their_length(open_page, clips):
    FakeWhisper.segments = [("Hello big world.", 0.0, 1.5)]
    page, base = open_page()
    make_reels(page, clips["tall"], 1)
    area = page.locator(".cue textarea").first

    area.fill("Hallo big world.")                          # the same words: their own times stay
    assert words(page) == [["Hallo", 0.0, 0.5], ["big", 0.5, 1.0], ["world.", 1.0, 1.5]]

    area.fill("Hello there world.")
    area.fill("Hi there big world")                        # four words now, 2 + 5 + 3 + 5 letters over 1.5 s
    got = words(page)
    assert [w[0] for w in got] == ["Hi", "there", "big", "world"]
    assert [round(w[1], 3) for w in got] == [0.0, 0.2, 0.7, 1.0]
    assert got[-1][2] == pytest.approx(1.5)
    area.blur()
    at(page, 0.8)
    expect(page.locator("#caption .is-lit")).to_have_text("big")
    saved(page)
    ass = httpx.get(f"{base}/jobs/{job_id_of(page)}/subtitles", params={"format": "ass"}).text
    events = dialogues(ass)
    assert len(events) == 4 and YELLOW + "big" in events[2][9]
    expect(page.locator(".cue-cps")).to_be_hidden()        # word by word captions get no reading speed advice
    assert page.problems == []


def test_split_and_join_keep_the_words(open_page, clips):
    FakeWhisper.segments = [("Hello big world.", 0.0, 1.5)]
    page, _ = open_page()
    make_reels(page, clips["tall"], 1)
    area = page.locator(".cue textarea").first
    area.focus()
    area.evaluate("a => a.setSelectionRange(9, 9)")       # after "Hello big"
    page.locator(".cue-tools button", has_text="Split").first.click()
    expect(page.locator(".cue")).to_have_count(2)
    assert [w[0] for w in words(page, 0)] == ["Hello", "big"]
    assert [w[0] for w in words(page, 1)] == ["world."]
    assert page.evaluate("GS.state.cues[1].start") == 1.0          # the cut is where the word is spoken
    page.locator(".cue-tools button", has_text="Join").first.click()
    expect(page.locator(".cue")).to_have_count(1)
    assert [w[0] for w in words(page)] == ["Hello", "big", "world."]
    at(page, 1.2)
    expect(page.locator("#caption .is-lit")).to_have_text("world.")
    assert page.problems == []


def test_lit_word_helper_follows_the_ass_events(open_page):
    page, _ = open_page()
    cue = "{start: 1, end: 3, text: 'a b', words: [{text: ' a', start: 1.5, end: 2}, {text: ' b', start: 2.2, end: 2.6}]}"
    assert page.evaluate(f"[0.9, 1, 1.4, 2.1, 2.2, 2.9, 3].map(t => GS.litWord({cue}, t))") == [-1, 0, 0, 0, 1, 1, -1]


def test_other_styles_show_the_plain_caption(open_page, clips):
    page, _ = open_page()
    add(page, clips["wide"])
    create(page)
    expect(page.locator(".cue")).to_have_count(len(FakeWhisper.segments))
    expect(page.locator("#transport")).to_be_visible()
    at(page, 0.3)
    expect(page.locator("#caption")).to_have_text("Hello there.")
    expect(page.locator("#caption .w")).to_have_count(0)
    expect(page.locator("#screen")).not_to_have_class(re.compile(r"\bis-reels\b"))


def test_a_caption_too_long_to_light_is_plain_in_the_preview_too(open_page):
    page, _ = open_page()
    long_cue = "{start: 0, end: 9, text: 'a b c d e f g h i', words: 'abcdefghi'.split('').map((c, i) => ({text: ' ' + c, start: i, end: i + 1}))}"
    assert page.evaluate(f"GS.litWord({long_cue}, 3.5)") == -1
