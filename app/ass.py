""".ass subtitles: the same cues with a style, sized to the picture, for players and for burning in.

The style matches the page preview: white Instrument Sans SemiBold on a dark box.
"""
from pathlib import Path
from typing import List, Optional, Tuple

from app.subtitles import Cue, _clean

FONT_FAMILY = "Instrument Sans"           # the family name inside FONT_FILE
FONT_FILE = Path(__file__).resolve().parent / "static" / "fonts" / "InstrumentSans-SemiBold.ttf"

# style: (usual frame, longest line in characters, bottom margin as part of the height)
STYLES = {
    "default": ((1920, 1080), 42, 0.06),     # 16:9, two lines at the bottom
    "vertical": ((1080, 1920), 38, 0.22),    # 9:16, one line in the lower centre, above the app buttons
}
FONT_HEIGHT = 0.055        # font size as part of the picture height
CHAR_WIDTH = 0.52          # average character width of the font, as part of its size
SIDE_MARGIN = 0.05         # left and right margin as part of the width
BOX_ALPHA = "48"           # the box: rgba(0, 0, 0, 0.72) as in the preview; ASS counts alpha backwards

_FIELDS = ("Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
           "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
           "MarginL, MarginR, MarginV, Encoding")


def _time(seconds: float) -> str:
    total = max(0, int(round(float(seconds) * 100)))
    h, rest = divmod(total, 360_000)
    m, rest = divmod(rest, 6000)
    s, cs = divmod(rest, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _text(text: str) -> str:
    """Plain text as ASS: line breaks become \\N, and nothing typed can become an override tag."""
    text = text.replace("\\", "\\\u2060")          # a word joiner keeps a typed \N or \h as it is
    text = text.replace("{", "\\{").replace("}", "\\}")
    return "\\N".join(text.split("\n"))


def to_ass(cues: List[Cue], style: str = "default", size: Optional[Tuple[int, int]] = None) -> str:
    """size: the width and height of the picture the subtitles go on; the style's usual frame when unknown."""
    if style == "reels":
        return to_ass_reels(cues, size)
    frame, chars, bottom = STYLES.get(style, STYLES["default"])
    width, height = size or frame
    side = round(width * SIDE_MARGIN)
    font = round(min(height * FONT_HEIGHT, (width - 2 * side) / (chars * CHAR_WIDTH)))
    box = max(1, round(font * 0.2))
    colour_box = f"&H{BOX_ALPHA}000000"
    head = (
        "[Script Info]\n"
        "; Made with GetSubtitles\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        f"Format: {_FIELDS}\n"
        f"Style: Default,{FONT_FAMILY},{font},&H00FFFFFF,&H00FFFFFF,{colour_box},{colour_box},-1,0,0,0,"
        f"100,100,0,0,3,{box},0,2,{side},{side},{round(height * bottom)},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    return head + "".join(
        f"Dialogue: 0,{_time(c.start)},{_time(c.end)},Default,,0,0,0,,{_text(c.text)}\n"
        for c in _clean(cues)
    )


# ---------- Reels captions: big bold words, the spoken one in yellow ----------
# The page preview draws the same look from the same numbers (REELS in app/static/app.js).

REELS_FONT_FILE = FONT_FILE.with_name("InstrumentSans-Bold.ttf")    # family name: FONT_FAMILY
REELS_FRAME = (1080, 1920)
REELS_FONT_HEIGHT = 0.10        # font size as part of the picture height, at most
REELS_EM = 1000 / 1336          # libass sizes a font by its full height (OS/2 win ascent + descent): 1 em is 0.75 of it
REELS_CHAR_WIDTH = 0.58         # average character width of the bold font in em, with room to spare
REELS_CHARS = 16                # app/reels.py REELS_MAX_CHARS fits one line
REELS_SIDE = 0.10               # left and right margin: clear of the like and share buttons on a phone
REELS_BOTTOM_TALL = 0.30        # a tall frame: above the caption and the name the apps lay over the bottom
REELS_BOTTOM_WIDE = 0.15
REELS_OUTLINE = 0.12            # black outline as part of the font size
REELS_SHADOW = 0.04
REELS_HIGHLIGHT = "&H0AD6FF&"   # #FFD60A, yellow, in ASS blue-green-red order
REELS_TEXT = "&HFFFFFF&"
# One event per word, each with the whole text: a caption longer than these (only an edit makes one)
# is shown plain, so the file stays small.
REELS_LIT_MAX_WORDS = 8
REELS_LIT_MAX_CHARS = 64


def font_file(style: str) -> Path:
    """The font a burn needs for this style."""
    return REELS_FONT_FILE if style == "reels" else FONT_FILE


def reels_font_size(width: int, height: int) -> int:
    usable = width * (1 - 2 * REELS_SIDE)
    return max(1, int(min(height * REELS_FONT_HEIGHT, usable / (REELS_CHARS * REELS_CHAR_WIDTH * REELS_EM))))


def _clean_keep_words(cues: List[Cue]) -> List[Cue]:
    """_clean, keeping each cue's words."""
    kept = [c for c in cues if c.text.strip()]
    return [Cue(c.start, d.end, d.text, c.words) for c, d in zip(kept, _clean(kept))]


def _spans(text: str, words: List[dict]) -> List[Tuple[int, int, dict]]:
    """Where each word sits in the text, found in order; a word no longer there is left out.
    The page finds them the same way (wordSpans in app/static/app.js)."""
    spans, at = [], 0
    for word in words:
        piece = word["text"].strip()
        found = text.find(piece, at) if piece else -1
        if found < 0:
            continue
        at = found + len(piece)
        spans.append((found, at, word))
    return spans


def _reels_events(cue: Cue, usable: float, font: int) -> List[Tuple[float, float, str]]:
    text = cue.text
    size = ""
    longest = max(len(line) for line in text.split("\n"))
    em = REELS_CHAR_WIDTH * REELS_EM
    if longest * em * font > usable:            # one long word: smaller, not cut off
        size = f"{{\\fs{int(usable / (longest * em))}}}"
    spans = _spans(text, cue.words)
    if not spans or len(spans) > REELS_LIT_MAX_WORDS or len(text) > REELS_LIT_MAX_CHARS:
        return [(cue.start, cue.end, size + _text(text))]
    events = []
    for k, (a, b, word) in enumerate(spans):
        start = cue.start if k == 0 else min(max(word["start"], cue.start), cue.end)
        end = cue.end if k + 1 == len(spans) else min(max(spans[k + 1][2]["start"], cue.start), cue.end)
        lit = (_text(text[:a]) + f"{{\\1c{REELS_HIGHLIGHT}}}" + _text(text[a:b])
               + f"{{\\1c{REELS_TEXT}}}" + _text(text[b:]))
        events.append((start, end, size + lit))
    return events


def to_ass_reels(cues: List[Cue], size: Optional[Tuple[int, int]] = None) -> str:
    width, height = size or REELS_FRAME
    side = round(width * REELS_SIDE)
    font = reels_font_size(width, height)
    bottom = REELS_BOTTOM_TALL if height > width else REELS_BOTTOM_WIDE
    head = (
        "[Script Info]\n"
        "; Made with GetSubtitles\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        f"Format: {_FIELDS}\n"
        f"Style: Default,{FONT_FAMILY},{font},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,"
        f"100,100,0,0,1,{max(1, round(font * REELS_OUTLINE))},{max(0, round(font * REELS_SHADOW))},2,"
        f"{side},{side},{round(height * bottom)},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = []
    for cue in _clean_keep_words(cues):
        for start, end, text in _reels_events(cue, width - 2 * side, font):
            if round(start * 100) < round(end * 100):       # a slice shorter than a frame of the file is left out
                lines.append(f"Dialogue: 0,{_time(start)},{_time(end)},Default,,0,0,0,,{text}\n")
    return head + "".join(lines)
