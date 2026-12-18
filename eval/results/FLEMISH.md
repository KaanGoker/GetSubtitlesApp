# Flemish model: kul-speech-lab/whisper_large_CGN against Best and Turbo

Machine: RTX 3070 Ti Laptop (8 GB), WSL2, faster-whisper 1.2.1, CTranslate2 4.8.5, float16 on the GPU, the app's own Engine (batched, VAD on, word timestamps on), every model told the language is Dutch.

## Result

On these sets the Flemish model does not beat the app's models. Turbo is the most accurate everywhere, and is about twice as fast.

- Flemish speakers (VoxPopuli): strict WER: Flemish 19.22, Best 17.68, Turbo 13.50. Lenient WER (spelling conventions taken out, see Method): Flemish 17.45, Best 18.09, Turbo 13.64.
- Paired bootstrap over clips (2000 draws, lenient WER), Flemish minus the other model, 95% interval:
  - Flemish speakers: minus Best -4.85 to 2.36 points (no clear difference); minus Turbo 2.21 to 5.48 points (Turbo better).
  - Netherlands speakers: minus Best -0.68 to 1.14; minus Turbo -0.23 to 1.64.
  - FLEURS: minus Best -0.25 to 1.18; minus Turbo 0.27 to 1.58.
- Every model is worse on Flemish speakers than on Netherlands speakers in the same parliament (Best 17.68 against 12.30), so the accent gap is real; this fine-tune does not close it here.
- The Flemish model writes lower case with no punctuation (0 of 289 clips, against 99% for Best), spells numbers as words and drops accents (een for één), the conventions of its CGN training text. Its subtitles read worse in the app even where the words are right.
- Its word times are the cleanest: 35 suspect word times of 6757 on the Flemish set, against 484 of 7072 for Best (mostly zero length words and words that end past the clip).

## Numbers

| Set | Model | Clips | Audio min | WER % | CER % | Lenient WER % | RTF | GPU MiB | Over line | Over cps | Over duration | Bad word times | Onsets moved (median ms) | Punctuation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| voxpopuli-flemish | flemish | 289 | 42.5 | 19.22 | 12.72 | 17.45 (268) | 0.109 | 4513 | 0.0 | 0.4269 | 0.0 | 35 of 6757 | 0.3704 (50.0) | 0.0 |
| voxpopuli-flemish | best | 289 | 42.5 | 17.68 | 12.39 | 18.09 (268) | 0.1194 | 4429 | 0.0 | 0.563 | 0.0 | 484 of 7072 | 0.3261 (50.0) | 0.9931 |
| voxpopuli-flemish | turbo | 289 | 42.5 | 13.5 | 8.79 | 13.64 (268) | 0.0581 | 2507 | 0.0 | 0.5409 | 0.0 | 54 of 6775 | 0.3386 (60.0) | 0.9862 |
| voxpopuli-netherlands | flemish | 289 | 37.6 | 14.7 | 8.75 | 12.07 (262) | 0.1327 | 4190 | 0.0 | 0.4571 | 0.0 | 45 of 6029 | 0.3777 (50.0) | 0.0 |
| voxpopuli-netherlands | best | 289 | 37.6 | 12.3 | 7.72 | 11.83 (262) | 0.1139 | 4265 | 0.0 | 0.5878 | 0.0 | 123 of 6115 | 0.3487 (50.0) | 0.9965 |
| voxpopuli-netherlands | turbo | 289 | 37.6 | 11.6 | 7.26 | 11.36 (262) | 0.0547 | 2315 | 0.0 | 0.5861 | 0.0 | 35 of 5965 | 0.341 (50.0) | 1.0 |
| fleurs-nl | flemish | 364 | 58.1 | 11.69 | 6.28 | 7.62 (292) | 0.1129 | 4209 | 0.0 | 0.753 | 0.0 | 0 of 8401 | 0.2575 (50.0) | 0.0 |
| fleurs-nl | best | 364 | 58.1 | 8.04 | 3.65 | 7.15 (292) | 0.1123 | 4182 | 0.0 | 0.8232 | 0.0 | 0 of 8405 | 0.239 (40.0) | 0.9973 |
| fleurs-nl | turbo | 364 | 58.1 | 7.55 | 3.52 | 6.68 (292) | 0.0489 | 2315 | 0.0 | 0.8261 | 0.0 | 3 of 8406 | 0.2394 (50.0) | 0.9973 |

- WER, CER: percent, jiwer 4, over all clips of the set. Lenient WER: the clips without digits in the reference (count in brackets).
- RTF: wall time of the transcribe call over audio length, clip by clip (each clip a separate app job, 5 to 30 s clips, so this includes per-call overhead). The model load is outside the clock.
- GPU MiB: peak of nvidia-smi used memory during the run minus the value before the model was loaded, polled every 0.1 s, with no other GPU job running (heavy -g).
- Over line, over cps, over duration: share of the cues the app builds (app/subtitles.py, default style, after app/align.py) that break 42 chars by 2 lines, 17 chars a second, 7 s. These short clips are fast parliamentary speech, so the cps shares are high for every model; fewer words (the Flemish model leaves out punctuation) lowers its count.
- Bad word times: words with end <= start, out of order, longer than 3 s, or ending past the clip.
- Onsets moved: share of word starts app/align.py moved later (median shift in ms).

## Real video through the app

Source: Universiteit van Vlaanderen, "Waarom word ik knettergek van een etiketje in mijn trui?", Wim Tops (UHasselt), CC BY 4.0, 613 s, Wikimedia Commons, with human nl subtitles. Run from source (launcher.py), page driven headless and muted, then the burned-in video made from the page.

| Model | App time for 613 s | WER against the human subtitles | Cues |
|---|---|---|---|
| Flemish | 23.2 s | 31.68 (lenient 31.18) | 142 |
| Best | 26.7 s (page clock) | 17.60 | 171 |

The human subtitles are clean captions (fillers and "hè" taken out), and they are public on YouTube, so they may be in Whisper's own training data: Best's first lines match them word for word. The WER here measures closeness to that caption style as much as hearing.

Side by side (0:23 to 0:50, then 5:14):

| Human subtitles | Best | Flemish |
|---|---|---|
| Wie van jullie heeft er al eens last van etiketjes in zijn hemd of trui? | Wie van jullie heeft er al eens last van etiketjes in zijn hemd of trui? | wie van jullie heeft er al ns last van etiketjes in zn hemd |
| Oké, heel wat. | Oké, heel wat. | of ter oke heel wat en wie |
| Wie vindt het aangenaam om in die rode fluwelen zetels te zitten | En wie vindt het aangenaam om in die rode fluwele zeteltjes te zitten | vindt het aangenaam om in die / rode fluwelen zeteltjes te zitten en zo over die haren te |
| Of wie krijgt daar de kriebels van? | Of wie krijgt daar een beetje de kriebels van? | strijken of wie krijgt daar een beetje de kriebels van |
| Het gaat niet alleen om etiketjes. Het gaat ook om geuren. | Het gaat niet alleen om etiketjes. / Het gaat ook om geuren. | het gaat niet alleen om etiketjes he het gaat ook om geuren he |

The Flemish model is the more literal one: it keeps the speaker's "hè" tags and contractions ('ns, z'n written as ns, zn). For subtitles that is a drawback, not a gain. Frames: ~/work/gsa-shots/flemish-frame-{flemish,best}-{25,315}.png.

## What the model can do

- Transcribe Dutch with word timestamps: yes (alignment heads of large-v2).
- Translate: no. With task translate it starts in English and falls back into Dutch in the middle of a sentence, so the app sends translate jobs to Best.
- Detect the language: still works (English clip: en 0.89, nl 0.10; Dutch clips nl 1.00), but the app always gives it nl.

## Method

- Test sets (built by eval/flemish/prepare.py):
  - voxpopuli-flemish: VoxPopuli nl test split (CC0, European Parliament), every one of the 289 utterances by a Belgian speaker. VoxPopuli's speaker_id is the Parliament's person id; the countries come from the Parliament's open data (MEPs of terms 7 to 9). 17 Flemish MEPs, 42.5 min; Philippe Lamberts (French speaking) left out.
  - voxpopuli-netherlands: 289 utterances by 36 Netherlands MEPs from the same split (seed 0 sample), 37.6 min.
  - fleurs-nl: google/fleurs nl_nl test (CC BY 4.0), 364 read sentences, 58.1 min.
- Strict normalization, the same for both sides: Whisper's BasicTextNormalizer with accents kept (lower case, punctuation and symbols to spaces), single spaces.
- Lenient: also accents removed, hyphens and apostrophes inside words dropped, and clips with digits in the reference left out.
- Scripts: eval/flemish/transcribe.py (the app's Engine, app venv), eval/flemish/score.py (jiwer and transformers, tools venv). Run per file in eval/flemish/*.py docstrings.

## Limits

- Small sets: 289 Flemish utterances from 17 speakers, all politicians reading or giving prepared speeches in a formal register. No conversational, regional or dialect speech (the CGN fine-tune was trained on much of that, so it may do better there; not measured).
- VoxPopuli references are the Parliament's edited verbatim reports: a model that writes every filler and repetition loses points. This hits the Flemish model most.
- The bootstrap draws clips, not speakers; with 17 speakers the real uncertainty is larger.
- One real video, one speaker.
- The 11.54 and 7.83 WER figures from the brief (plain large-v3 against the CGN fine-tune) were not found in a public source; the model card reports WER 9.62 on its own CGN evaluation split, with its own normalization. CGN itself is not open, so that result could not be checked here.
- Whisper's training data is not public: any set here may overlap it.

The "flemish" model choice that `eval/flemish/transcribe.py` uses is not in the app: it stays on the branch v3/flemish, because the fine-tune did not beat Turbo on these sets.
