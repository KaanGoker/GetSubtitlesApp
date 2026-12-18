"""One real translation model (the West Germanic one, English to Dutch, 211 MB) through the app's own code.
Run with: pytest -m slow. The model comes from GETSUBTITLES_TRANSLATION_MODELS (a folder of
converted models, tools/convert_translation_models.py) or from the app's model repository."""
import os
from pathlib import Path

import pytest

from app.subtitles import Cue
from app.translation import FROM_ENGLISH, Translator, translate_cues

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def translator():
    folder = os.environ.get("GETSUBTITLES_TRANSLATION_MODELS")
    t = Translator(models_dir=Path(folder) if folder else None)
    try:
        t.translate(["Hello."], "en", "nl")
    except Exception as e:
        pytest.skip(f"no English to Dutch model here: {e}")
    return t


def test_a_real_model_translates_english_into_dutch(translator):
    assert FROM_ENGLISH["nl"][0]
    [out] = translator.translate(["Good morning, how are you today?"], "en", "nl")
    assert "Goedemorgen" in out or "goedemorgen" in out.lower()


def test_real_cues_come_back_on_the_speech_time(translator):
    words = [{"text": " " + w, "start": i * 0.4, "end": i * 0.4 + 0.35} for i, w in
             enumerate("The weather is nice today. We are going to the beach.".split())]
    cues = [Cue(0.0, words[4]["end"], "The weather is nice today.", words[:5]),
            Cue(words[5]["start"], words[-1]["end"], "We are going to the beach.", words[5:])]
    out = translate_cues(cues, "en", "nl", "default", translator)
    assert len(out) == 2
    assert out[0].start == 0.0 and out[1].start == pytest.approx(words[5]["start"])
    assert "strand" in out[1].text.lower()
