# Measured results

What the app's subtitles look like on read speech in five languages, measured on this machine. Every number in the tables below is written by `python -m eval.report` from the JSON files in this folder; the text is written by hand from the same files.

Machine: RTX 3070 Ti Laptop (8 GB), Intel i9-12900HX, WSL2. faster-whisper 1.2.1, CTranslate2 4.8.5. Models: fast = small (int8_float16), turbo = large-v3-turbo (float16), best = large-v2 (float16). The app's own engine and cue builder (`app/engine.py`, `app/subtitles.py`, `app/align.py`), GPU in batches of 8, the language given.

## Data

- [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google, CC-BY-4.0, test split at commit `70bb2e8`. 60 different sentences per language (en_us, nl_nl, fr_fr, de_de, tr_tr), drawn with seed 2026; ids, files and texts in `eval/fleurs_sample.json`.
- 6 clips per language, 10 utterances each, joined by silences of 0.7 to 5 s (seeded) filled with noise at -80 dBFS; about 10 minutes of speech per language.
- Each utterance gets one gain so its speech sits at -23 dBFS RMS (peaks kept below -1 dBFS). FLEURS recordings differ by up to 40 dB; joined without this, Whisper skipped the quiet ones whole, which says more about the joining than about the app.

## The true start of each utterance

FLEURS has no timing, so the start is measured on each clean utterance (`eval/clips.py`): 10 ms frames, level in dB; threshold = max(noise floor + 15 dB, peak - 30 dB), at most halfway between floor and peak; the first run of 50 ms above it is the start. The search is limited to 0.3 s before the first speech Silero VAD finds, because some FLEURS files start with a loud knock. A start counts as clear when the level rises at least 10 dB across it (100 ms before against 100 ms after); the start tables use clear starts only.

How sure the start is (`onset-check.json`, clear starts):

<!-- eval:onset -->
| lang | clear / all | rise 10 dB: median, p90 abs ms | rise 20 dB: median, p90 abs ms | Silero: median, p90 abs ms, over 100 ms | readers' speed, median cps | readers over 17 cps |
|---|---|---|---|---|---|---|
| en | 49 / 60 | 0, 18 | 0, 2 | 30, 162, 8 | 16.2 | 35.0% |
| nl | 60 / 60 | 0, 31 | 0, 20 | 19, 136, 10 | 19.5 | 85.0% |
| fr | 57 / 60 | 0, 0 | 0, 10 | 20, 104, 7 | 20.3 | 86.7% |
| de | 45 / 60 | 0, 10 | 0, 0 | 16, 293, 14 | 17.0 | 50.0% |
| tr | 58 / 60 | 0, 30 | 0, 10 | 19, 99, 6 | 15.6 | 21.7% |
<!-- /eval:onset -->

The same rule at 10 or 20 dB moves the start by 0 ms in the median and at most about 30 ms at the 90th percentile. Silero VAD alone puts it 16 to 30 ms later in the median (its 32 ms windows lag the rise), and more than 100 ms away for 6 to 14 utterances per language, mostly soft first sounds and breaths. Read the start numbers as good to a few tens of ms, not better.

How the app's starts are paired with the true ones: the first cue that starts in an utterance's window (from the middle of the gap before it to the middle of the gap after it). "No start" counts utterances where no cue starts in the window (a cue ran over the gap, or the utterance was dropped). "Whisper" is the cues as Whisper timed them; "aligned" is the same cues after `app/align.py`, the app's output. Words are given to the utterance whose window holds their middle; a word more than 0.2 s away from any speech is "in silence".

## Text normalization

WER and CER are pooled over all utterances of a language (all edits over all reference words or characters). Before comparing: Unicode NFKC, lower case (Turkish dotted and dotless i kept apart), every punctuation mark and symbol replaced by a space, white space collapsed. Accents, digits and "ß" stay. Numbers are not spelled out, so "10:00" against "10" or "twelve" against "12" counts as an error. The WER and CER of `eval/metrics.py` were checked against jiwer 3.1 on the same normalized texts of the fast run: equal to 4 decimals in all five languages.

## Main table

<!-- eval:main -->
| model | lang | utts | WER | CER | start median ms (Whisper / aligned) | start p90 abs ms (Whisper / aligned) | over 100 ms early (Whisper / aligned) | no start | over lines | over 17 cps | over 7 s | RTF | GPU MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fast | en | 60 | 16.4% | 10.8% | -220 / -30 | 461 / 440 | 72.9% / 18.8% | 1 | 0.0% | 30.6% | 0.0% | 0.015 | 842 |
| fast | nl | 60 | 16.9% | 5.7% | -180 / -30 | 392 / 182 | 78.3% / 8.3% | 0 | 0.0% | 79.9% | 0.0% | 0.021 | 902 |
| fast | fr | 60 | 15.1% | 7.6% | -180 / -30 | 380 / 115 | 66.1% / 8.9% | 1 | 0.0% | 83.3% | 0.0% | 0.020 | 838 |
| fast | de | 60 | 12.0% | 6.5% | -90 / -30 | 390 / 216 | 46.5% / 0.0% | 2 | 0.0% | 43.0% | 0.0% | 0.015 | 939 |
| fast | tr | 60 | 17.5% | 7.0% | -155 / -30 | 403 / 299 | 62.1% / 1.7% | 0 | 0.0% | 22.3% | 0.0% | 0.016 | 871 |
| turbo | en | 60 | 9.6% | 5.0% | -340 / -30 | 906 / 1106 | 77.5% / 22.4% | 0 | 0.0% | 26.1% | 0.0% | 0.017 | 2764 |
| turbo | nl | 60 | 8.7% | 4.5% | -310 / -30 | 451 / 381 | 76.7% / 18.3% | 0 | 0.0% | 81.5% | 0.0% | 0.020 | 2764 |
| turbo | fr | 60 | 6.6% | 2.8% | -330 / -30 | 430 / 360 | 89.5% / 19.3% | 0 | 0.0% | 80.5% | 0.0% | 0.019 | 2764 |
| turbo | de | 60 | 5.3% | 2.0% | -310 / -30 | 482 / 386 | 80.0% / 11.1% | 0 | 0.0% | 36.6% | 0.0% | 0.016 | 2892 |
| turbo | tr | 60 | 8.3% | 3.8% | -305 / -30 | 473 / 202 | 67.2% / 3.5% | 0 | 0.0% | 21.5% | 0.0% | 0.017 | 2764 |
| best | en | 60 | 10.0% | 6.6% | -110 / -30 | 624 / 420 | 51.0% / 12.2% | 0 | 0.0% | 34.2% | 0.0% | 0.026 | 4989 |
| best | nl | 60 | 10.3% | 5.8% | -40 / -20 | 390 / 193 | 34.5% / 8.6% | 2 | 0.0% | 82.0% | 0.0% | 0.037 | 5200 |
| best | fr | 60 | 8.4% | 5.2% | -40 / -20 | 400 / 95 | 26.8% / 3.6% | 1 | 0.0% | 79.1% | 0.0% | 0.042 | 5210 |
| best | de | 60 | 8.9% | 5.9% | -55 / -30 | 390 / 186 | 33.3% / 0.0% | 3 | 0.0% | 42.6% | 0.0% | 0.035 | 5373 |
| best | tr | 60 | 11.1% | 5.6% | -25 / -20 | 403 / 285 | 22.4% / 0.0% | 0 | 0.0% | 19.1% | 0.0% | 0.029 | 5166 |
<!-- /eval:main -->

Line rules (over lines, over 17 cps, over 7 s) are on all cues of the app's standard 16:9 style. Vertical style (9:16):

<!-- eval:vertical -->
| model | lang | cues | over 1 line of 38 | over 17 cps | over 2.2 s |
|---|---|---|---|---|---|
| fast | en | 226 | 0.0% | 35.0% | 56.2% |
| fast | nl | 284 | 0.0% | 62.3% | 30.6% |
| fast | fr | 279 | 0.0% | 67.4% | 26.5% |
| fast | de | 282 | 0.0% | 36.2% | 53.2% |
| fast | tr | 225 | 0.0% | 20.4% | 59.6% |
| turbo | en | 239 | 0.0% | 33.1% | 58.2% |
| turbo | nl | 277 | 0.0% | 61.4% | 32.5% |
| turbo | fr | 284 | 0.0% | 68.3% | 27.8% |
| turbo | de | 297 | 0.0% | 33.3% | 57.6% |
| turbo | tr | 228 | 0.0% | 20.6% | 60.1% |
| best | en | 231 | 0.0% | 35.1% | 55.4% |
| best | nl | 274 | 0.0% | 62.4% | 31.0% |
| best | fr | 279 | 0.0% | 68.1% | 27.2% |
| best | de | 282 | 0.0% | 35.8% | 52.5% |
| best | tr | 228 | 0.0% | 21.1% | 58.8% |
<!-- /eval:vertical -->

## Speed and memory

<!-- eval:speed -->
| model | device | compute type | audio min | RTF (transcribe + align) | align share | peak GPU MiB above idle |
|---|---|---|---|---|---|---|
| fast | cuda | int8_float16 | 67.8 | 0.017 | 0.2% | 939 |
| turbo | cuda | float16 | 67.8 | 0.018 | 0.2% | 2892 |
| best | cuda | float16 | 67.8 | 0.034 | 0.1% | 5373 |
| fast (CPU) | cpu | int8 | 12.3 | 0.151 | 0.0% | 10 |
<!-- /eval:speed -->

RTF is wall time over audio time (the fast CPU row: en only, int8, while other jobs could use the CPU), model loaded before the clock starts, transcription plus `app/align.py`. GPU memory is sampled with nvidia-smi every 0.1 s; nvidia-smi sees the whole card, so the value is the peak above the level read before the model loaded. Other programs on the card can move it; treat it as a rough size.

## Where it goes wrong

<!-- eval:errors -->
| model | lang | word edits | edits on numbers | words in silence (not in any ref) | dropped utts | half dropped | first cue 1 s+ late: opening missing | first cue 1 s+ late: first words in the cue before | start off by 500 ms+ |
|---|---|---|---|---|---|---|---|---|---|
| fast | en | 213 | 15 | 2 (0) | 1 | 2 | 2 | 2 | 6 |
| fast | nl | 248 | 1 | 8 (1) | 0 | 0 | 1 | 0 | 2 |
| fast | fr | 245 | 4 | 1 (0) | 1 | 1 | 2 | 0 | 2 |
| fast | de | 156 | 4 | 1 (0) | 2 | 0 | 3 | 0 | 3 |
| fast | tr | 176 | 2 | 0 (0) | 0 | 0 | 4 | 0 | 5 |
| turbo | en | 125 | 10 | 12 (0) | 0 | 1 | 1 | 5 | 12 |
| turbo | nl | 128 | 3 | 9 (0) | 0 | 1 | 2 | 0 | 3 |
| turbo | fr | 107 | 4 | 3 (0) | 0 | 0 | 1 | 0 | 2 |
| turbo | de | 69 | 6 | 7 (0) | 0 | 0 | 0 | 2 | 5 |
| turbo | tr | 83 | 2 | 0 (0) | 0 | 0 | 2 | 1 | 4 |
| best | en | 130 | 10 | 2 (0) | 0 | 1 | 1 | 2 | 7 |
| best | nl | 151 | 2 | 9 (0) | 2 | 0 | 1 | 0 | 1 |
| best | fr | 136 | 5 | 1 (0) | 1 | 1 | 4 | 0 | 4 |
| best | de | 116 | 3 | 1 (0) | 3 | 0 | 2 | 0 | 2 |
| best | tr | 111 | 3 | 0 (0) | 0 | 0 | 4 | 1 | 5 |
<!-- /eval:errors -->

Counts from `python -m eval.report` (`error_counts`): "edits on numbers" touch a token with a digit on either side; a word "in silence" sits more than 0.2 s from any speech, and the number in brackets is how many of those are in no reference sentence of the language (likely invented); "opening missing" is an utterance whose first cue starts more than 1 s after the speech.

What the 25 worst utterances of turbo say (5 per language, most word edits, read by hand in `fleurs-turbo.json` against `eval/fleurs_sample.json`):

| error type | of 25 | examples |
|---|---|---|
| names and proper nouns | 7 | Geospiza fortis, Tupua Tamasese, Falkland as "Volkland", Nyiragongo, Huhne as "Une", Wong Kan Seng left out |
| opening words missing | 6 | "The pH level is indicated by the amount of Hydrogen (the H in pH)" left out, only "ions in the tested chemical." kept; same in nl, fr and twice in tr |
| numbers, times, units | 5 | "10:00-11:00 pm MDT" as "10 to 11 p.m. mountain time", "A.D." as "AD", "70km/h" as "70 km heure", "400" and "30.000" left out in de |
| grammar and word endings | 3 | French agreement (femme, mariée), German "darstellte" as "darstellt", Dutch "bloederigste" |
| other | 4 | a span left out in the middle (tr), misheard common words (nl), rare words (Turkish "voleybol", "eskrim"), a split word (tr) |

- Almost no invented text in silence: every word turbo or best put in a silence is a word of some reference sentence (first words timed early, last words timed late). fast has 1 word in nl found in no reference.
- Openings: the clearest fault. A first cue more than 1 s after the speech has two causes. With 3 or more words left out, the opening is missing from the output (12 utterances with fast, 6 with turbo, 12 with best). With fewer, the first word was timed early and joined the cue of the sentence before ("... a great number of people. The" then "pH level is ..."): 2 with fast, 8 with turbo, 3 with best. fast on the CPU, which decodes one window at a time instead of in batches, has no missing opening, no dropped utterance and 9.6% WER in en, against 16.4% for the same model in batches on the GPU; see the check below.
- Timing: Whisper puts the first word a median 305 to 340 ms early with turbo (90 to 220 ms with fast). After `app/align.py` the median is -30 ms in every row: that is the 30 ms lead the correction leaves on purpose. What stays early is where Whisper was more than 0.5 s early, the most the correction moves a start (8 of 60 en utterances with turbo), and starts inside a breath.
- best (large-v2) is not better than turbo here: higher WER in every language (8.4 to 11.1% against 5.3 to 9.6%), 6 utterances dropped whole (turbo: none) and twice the time. Its first words sit closer to the speech before correction (median -25 to -110 ms).
- Reading speed: many cues are over 17 characters per second in nl and fr (about 80%). The readers themselves speak fast: median 19.5 (nl) and 20.3 (fr) characters per second over their speech time, against 16.2 in en (onset table above). The app ends a cue at the last spoken word, so a cue cannot be slower than the speech.

### Check: batches against one window at a time

`batch-check.json` (`python -m eval.batch_check DATA turbo`): the 4 clips where turbo lost the most openings, run with turbo both ways, same options as the app.

| clip | words | deleted, batched | deleted, one window | WER batched | WER one window |
|---|---|---|---|---|---|
| en clip_02 | 194 | 18 | 3 | 16.0% | 121.7% |
| nl clip_04 | 258 | 39 | 4 | 22.9% | 10.9% |
| fr clip_00 | 287 | 14 | 2 | 10.5% | 5.2% |
| tr clip_05 | 152 | 8 | 2 | 12.5% | 9.9% |

Without batches far fewer words are lost in all four clips. But one window at a time is no clean fix: in en clip_02 it fell into a loop and repeated text (223 inserted words). An earlier run of the same check, before a restart, gave 15.98% there with 3 deletions, so the loop does not happen every time. Batches are what make the GPU path fast; changing the app is not part of this eval.

## One real video

<!-- eval:real -->
| file | variant | audio s | cues | over lines | over 17 cps | over 7 s | RTF |
|---|---|---|---|---|---|---|---|
| how_to_eat_in_space | whisper | 269.0 | 96 | 0.0% | 52.1% | 0.0% | 0.736 |
| how_to_eat_in_space | onset correction | 269.0 | 91 | 0.0% | 59.3% | 0.0% | 0.737 |
<!-- /eval:real -->

One video, not a sample: "How To Eat In Space" (NASA, public domain, 4 min 29 s, English, several speakers, some music), through `python -m eval.run_eval full` with turbo and the language given; `real-video.json`. There is no reference text or timing, so only the line rules are measured, and the cues were read by hand.

- No cue breaks the line or duration limits; 59.3% of the app's cues (after the start correction) are over 17 characters per second, against 52.1% with Whisper's own times: the correction starts cues later and so shortens them.
- Two cues hold one word for 0.12 and 0.18 s ("we", "fly", at 0:20): the splitter cut a fast segment down to single words. They flash by too fast to read.
- From 0:30 to 0:54 the text has no capitals and no punctuation ("here we are in what we call our food lab at nasa"); the rest of the video has both.
- The RTF of this run (0.74) is about 40 times the FLEURS rows. The run used the GPU (float16), but the card is shared with other programs on this machine and the run was not repeated; the cause is not known, so this number says nothing about speed.

## Limits

- Read speech by one speaker per utterance, from a script. No music, no crosstalk, no real video sound. Real videos will do worse on names, overlap and noise.
- The clips are made: gaps of clean noise between utterances that were recorded apart. The cut between utterance and gap is sharper than in a real video, which may help `app/align.py`.
- 60 utterances per language: one more or less dropped utterance moves WER by about 1 point. Differences under 2 points between models or languages are not shown to be real.
- One run per model; speed varies with what else runs on the machine.
- The true starts are good to a few tens of ms (see above); the end of a cue is not measured.
- The cps rule counts characters without line breaks; the app's own rule counts a break as a space.

FLEURS: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", 2022; CC-BY-4.0. The reference sentences quoted here are from FLEURS.
