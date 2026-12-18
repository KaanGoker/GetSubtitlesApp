# Eval

Measures what the app adds on top of Whisper: subtitle lines that are easy to read, and starts that sit where the speech begins.

## What it measures

For each subtitle file:

- **cues**: how many subtitle lines there are.
- **over lines**: share of cues over the line limits. Standard style (16:9): 2 lines of 42 characters. Vertical style (9:16): 1 line of 38 characters.
- **over 17 cps**: share of cues faster than 17 characters per second (line breaks not counted).
- **over duration**: share of cues longer than 7 s (standard) or 2.2 s (vertical).
- **start offset** (only with a reference SRT): for each reference cue, the cue of ours that overlaps it most; the mean and median of the absolute start difference in ms, the signed mean (negative: ours start early), and how many reference cues found a match.
- **wall s** and **RTF** (full mode only): time to transcribe and the real-time factor (wall time divided by the audio length).

The line and duration limits are imported from `app/subtitles.py`, so the eval follows the app when they change. The 17 cps limit is set in `eval/metrics.py`.

## Fast mode (CI)

Works on SRT files, needs no model. A reference has the same file name in the `--ref-dir` folder.

```
python -m eval.run_eval fast eval/samples/app/*.srt --ref-dir eval/samples/reference --json report.json --md report.md
```

`eval/samples/` is a small hand-made pair that only checks that the eval runs. Its numbers mean nothing. The tests workflow runs this command and uploads the JSON and the table as the `eval-report` artifact.

## Full mode (local)

Runs clips through the app's own engine and builds the cues the way the app does. Each clip is transcribed once, then measured twice: as Whisper timed it, and after the onset correction of `app/align.py`. Both rows share the same Whisper output, so the difference between them is the correction alone. The model is loaded on one second of silence before the clock starts.

```
python -m eval.run_eval full clips/*.mp4 --ref-dir refs --model fast --language en --json report.json --md report.md
```

- `--model`: fast, balanced, turbo or best. The first run downloads the model.
- `--style`: default or vertical.
- A reference for `clips/talk.mp4` is `refs/talk.srt`. Without one, the start offset columns stay empty.

No clips or references are part of the repository.

## FLEURS mode (local): accuracy, true starts, speed

Read speech from [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google, CC-BY-4.0, ungated), test split, 60 sentences per language (en, nl, fr, de, tr), drawn with a fixed seed. `eval/fleurs_sample.json` holds the ids, files, texts, the clip plan and the gaps, so every run uses the same utterances.

FLEURS has no subtitle timing, so the eval makes it: each clip joins 10 utterances with silences of known length (0.7 to 5 s, seeded; quiet noise at -80 dBFS). Each utterance gets one gain so its speech sits at -23 dBFS RMS, as in one video's sound. The true start of an utterance is its place in the clip plus its own speech start, measured on the clean file by an energy rule that differs from `app/align.py` (see `eval/clips.py`). The method, its error and the results: [results/RESULTS.md](results/RESULTS.md).

Run everything again (about 1.8 GB download; on the author's machine each run went through the `heavy` memory guard, one GPU job at a time):

```
python -m eval.fleurs prepare --data DATA
python -m eval.onset_check DATA > eval/results/onset-check.json
python -m eval.run_eval fleurs DATA --model fast  --json eval/results/fleurs-fast.json
python -m eval.run_eval fleurs DATA --model turbo --json eval/results/fleurs-turbo.json
python -m eval.run_eval fleurs DATA --model best  --json eval/results/fleurs-best.json
python -m eval.run_eval fleurs DATA --model fast --device cpu --languages en --json eval/results/fleurs-fast-cpu.json
python -m eval.batch_check DATA turbo > eval/results/batch-check.json
python -m eval.run_eval full how_to_eat_in_space.webm --model turbo --language en --json eval/results/real-video.json
python -m eval.report       # rewrites the tables in results/RESULTS.md and the README
```

The video is "How To Eat In Space" (NASA, public domain) from Wikimedia Commons. CI runs only the fast mode; the FLEURS runs stay local.
