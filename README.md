# GetSubtitlesApp

[![tests](https://github.com/KaanGoker/GetSubtitlesApp/actions/workflows/tests.yml/badge.svg)](https://github.com/KaanGoker/GetSubtitlesApp/actions/workflows/tests.yml)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/KaanGoker/GetSubtitlesApp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Subtitles for any video, in 99 languages, on your own computer.

<p align="center">
  <img src="assets/cover.png" alt="GetSubtitlesApp: subtitles in 99 languages, on your own computer" width="100%">
</p>

<h3 align="center">
  <a href="https://huggingface.co/spaces/KaanGoker/GetSubtitlesApp" target="_blank">Try the demo on Hugging Face</a>
  &nbsp;·&nbsp;
  <a href="https://github.com/KaanGoker/GetSubtitlesApp/releases/latest">Download for Windows, Linux and macOS</a>
</h3>

---

**GetSubtitles** makes subtitles for video and audio files in 99 languages. It can also translate the subtitles into 40 languages, on your own computer. It runs on OpenAI's Whisper model, through faster-whisper.

It has a **mode for vertical videos**, with the short single lines that Instagram Reels, YouTube Shorts and TikTok need.

**The problem.** Video editors offer automatic subtitles, but often only for English and a few other big languages. For anyone working in a less common language, subtitles are still slow, manual work.

**What it does.** You drop in a file, the app writes the subtitles, you fix them in the editor and download a `.srt` file or the finished video. Everything runs on your computer.

<p align="center"><img src="assets/demo.gif" alt="A video goes in with the Fast model, the subtitles come out and play on the video in the editor" width="100%"></p>

<p align="center">
  <img src="assets/reels_demo.gif" alt="Reels captions in Turkish burned into an English video: big words, the spoken one in yellow" width="75%">
  <br><sub>An English video with Turkish Reels captions, made in the app. Video: NASA, How To Eat In Space (public domain).</sub>
</p>

<p align="center">
  <img src="assets/app_screenshot.png" alt="The main page: files, language, subtitle style and model" width="100%">
</p>

<p align="center">
  <img src="assets/editor_screenshot.png" alt="The subtitle editor: the video with its lines and their times" width="100%">
</p>

---

## Features

-   **Language**: The app detects the spoken language from up to two minutes of speech, so a video that opens with music still gets the right language. When it gets it wrong, you choose the language yourself.
-   **Transcription and translation**: Subtitles in the spoken language, or translated into English by Whisper.
-   **Translation into other languages**: Translate the finished subtitles into one or more of 40 languages, before the run or later in the editor. The translation runs on your computer with OPUS-MT models (80 to 250 MB each, downloaded once). Each language gets its own tab in the editor, its own downloads, and its own track in the video.
-   **Audio tracks**: When a video has more than one audio track, you choose the one to transcribe.
-   **Four models**: `Fast`, `Balanced`, `Turbo` and `Best`, from the quickest to the most accurate. The page shows the Whisper model behind each one and its size.
-   **Subtitle styles**: Standard `16:9` videos get up to two lines of 42 characters. Vertical `9:16` videos get single lines of at most 38 characters. Reels captions show one to three big words at a time, with the spoken word in yellow, for `9:16` and `16:9` video.
-   **Timing**: Whisper tends to start a subtitle a little before the words are spoken. The app moves each start to where the speech begins, by at most half a second, so lines do not show up early.
-   **Editor**: Check the subtitles on the video and fix them in the app. Change the text and the times, split or join lines, find and replace a misheard name, move every line earlier or later.
-   **Video with subtitles**: Download the video with the subtitles as a track that viewers can turn on and off, or burned into the picture in the style you chose. The track takes a few seconds, because the video is copied as it is.
-   **Unsure words**: Words the model was unsure of are underlined in the editor, and Alt+N jumps to the next one, so you can check those first.
-   **Names and terms**: Type the names, places and terms in your video, and the model expects them.
-   **Reading speed**: A line faster than 17 characters a second, Netflix's limit for adult viewers, is marked in the editor. When the app splits the text into lines, it avoids cuts that would go over it.
-   **Formats**: Download the result as `.srt`, `.vtt`, `.txt` or `.ass`. The `.ass` file keeps the look of the subtitles in players such as VLC and mpv.
-   **Your work is kept**: Closing the tab or the app loses nothing. Your edits come back when you open the app again, and files that stopped halfway go on with one click, a batch from the first unfinished file.
-   **Several files**: Add several files at once. They run one after another, and you can download all the subtitles as one `.zip`.
-   **Silence filter**: Parts without speech are skipped, so music and silence produce less invented text.
-   **Large files**: Files up to 8 GB are written straight to disk, so a long video does not fill the memory.
-   **GPU**: On Windows and Linux with an NVIDIA graphics card, one button downloads the GPU support and the models run on the card.
-   **Download progress**: Model and GPU support downloads show their progress in percent.
-   **Cross platform**: One file to download for Windows, Linux and macOS, with `ffmpeg` inside. Docker works too.

---

## Usage

### Windows

1.  **Download**: Go to the [Releases](https://github.com/KaanGoker/GetSubtitlesApp/releases) page and download `GetSubtitlesApp.zip` from the latest release.
2.  **Extract**: Unzip it into a new folder.
3.  **Run**: Double-click `GetSubtitles.exe`. The app opens in your web browser.

Windows may show "Windows protected your PC" the first time. The exe is not code signed, so Windows does not know who made it. Click **More info**, then **Run anyway**.

The app closes itself about a minute after you close its browser tab. The **Close the app** button at the top of the page closes it right away.

### Linux

1.  Download `GetSubtitles-linux-x64.tar.gz` from the [latest release](https://github.com/KaanGoker/GetSubtitlesApp/releases/latest) and unpack it.
2.  Run `./GetSubtitles`. The app opens in your web browser.

It was built on Ubuntu 22.04 and runs on that and newer x64 systems.

### macOS (Apple Silicon)

1.  Download `GetSubtitles-macos-arm64.zip` from the [latest release](https://github.com/KaanGoker/GetSubtitlesApp/releases/latest) and unzip it.
2.  Open `GetSubtitles.app`. The app opens in your web browser.

The app is not signed by Apple, so macOS blocks it the first time. Open **System Settings**, then **Privacy & Security**, and click **Open Anyway** next to the message about GetSubtitles. On a Mac the models run on the processor; Fast, Balanced and Turbo are the practical choices. The macOS build passes an automatic test with a real file on every release, but it has not been tried by hand yet. If something goes wrong, please open an issue.

### On every system

**First run**: The app downloads a model the first time you use it, so it needs an internet connection then. Each model is downloaded once:

| Model | Whisper model | Size |
| --- | --- | --- |
| Fast | small | 0.5 GB |
| Balanced | medium | 1.5 GB |
| Turbo | large-v3-turbo | 1.6 GB |
| Best | large-v2 | 3.1 GB |

Turbo cannot translate, so a translation chosen with Turbo runs on Best.

Best is heavy. On a GPU it needs about 5 GB of graphics memory; on the processor it is slow. With a smaller card, use Turbo or Balanced.

**NVIDIA GPU (Windows and Linux)**: The app runs on the processor at first. When your PC has an NVIDIA graphics card, the page offers **Download GPU support** under the models. It downloads cuBLAS 12 and cuDNN 9 from PyPI, about 1.2 GB, once, and checks each file against its checksum. On disk it takes about 1.9 GB. After that the models run on the graphics card.

**Storage**: The models, the GPU support and the log are kept in `%LOCALAPPDATA%\GetSubtitles` on Windows, `~/.local/share/GetSubtitles` on Linux and `~/Library/Application Support/GetSubtitles` on macOS. The bottom of the page shows the folder, and **Open the folder** opens it. A `README.txt` in that folder says what each file is. Delete the folder to free the space; the app downloads a model again when it needs it.

**Models beside the app**: A `models` folder next to the app, with the subfolders `small`, `medium`, `large-v3-turbo` or `large-v2`, is used first and nothing is downloaded for those models. The page lists it under Storage when it holds a model.

**Feedback**: Something wrong or missing? **Leave feedback** at the bottom of the page opens a mail to me, and I'll fix it right away.

## For developers

### 1. Running from source

To work on the app or run it from the source code without Docker:

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/KaanGoker/GetSubtitlesApp.git
    cd GetSubtitlesApp
    ```

2.  **Set up your environment**:
    Use a Python virtual environment and install the dependencies. You also need `ffmpeg` on your PATH.
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the app**:
    ```bash
    python launcher.py
    ```
    The app starts and opens in your web browser.

    **NVIDIA GPU (optional)**: Install the CUDA libraries in the same environment and the app uses the GPU on its own. Without them it runs on the CPU.
    ```bash
    pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
    ```

4.  **Run the tests**:
    ```bash
    pip install -r requirements-dev.txt
    python -m playwright install chromium
    pytest            # fast tests and the page in a real browser, no model needed
    pytest -m slow    # the whole pipeline with the tiny Whisper model
    ```
    [docs/release-checklist.md](docs/release-checklist.md) lists the checks to do by hand before a release.

---

### 2. Using Docker (macOS, Linux, Windows)

This works on any system with Docker. The container runs the models on the CPU.

1.  Clone the repository:
    ```bash
    git clone https://github.com/KaanGoker/GetSubtitlesApp.git
    cd GetSubtitlesApp
    ```
2.  Build and run:
    ```bash
    docker compose up --build
    ```
3.  Open **`http://localhost:8000`** in your browser.

The models are kept in a Docker volume, so they are downloaded only once.

The app answers only on this computer. To open it to your network, change the port line in `docker-compose.yml` to `"8000:8000"` and add the address you use to `GETSUBTITLES_ALLOWED_HOSTS`.

---

### 3. Building the app

The app is built with **PyInstaller**, on the system it is for:

```bash
pip install pyinstaller imageio-ffmpeg
python build.py
```

The result is `dist/GetSubtitles.exe` on Windows, `dist/GetSubtitles` on Linux and `dist/GetSubtitles.app` on macOS. It holds the app, the page and a static `ffmpeg` (from `imageio-ffmpeg`, or your own build in `bin/`).

`python tools/smoke_app.py dist/GetSubtitles` starts a build, runs one real file through it and closes it.

Pushing a `v*` tag runs `.github/workflows/release.yml`: it builds the three systems on GitHub, runs that test on each, and attaches the files to the release.

---

## Measured

Measured on read speech from FLEURS (Google, CC-BY-4.0), 60 sentences per language, joined into long clips with silences of known length, through the app's own engine on an RTX 3070 Ti Laptop (fast = small, turbo = large-v3-turbo, best = large-v2). Start offset is the app's first cue of each sentence minus the true speech start (negative is early); "Whisper" is Whisper's own timing, "aligned" is after the app's start correction, which is what the app writes. Method, every table and the limits: [eval/results/RESULTS.md](eval/results/RESULTS.md).

<!-- eval:readme -->
| model | lang | WER | CER | start median ms (Whisper / aligned) | over 100 ms early (Whisper / aligned) | RTF |
|---|---|---|---|---|---|---|
| fast | en | 16.4% | 10.8% | -220 / -30 | 72.9% / 18.8% | 0.015 |
| fast | nl | 16.9% | 5.7% | -180 / -30 | 78.3% / 8.3% | 0.021 |
| fast | fr | 15.1% | 7.6% | -180 / -30 | 66.1% / 8.9% | 0.020 |
| fast | de | 12.0% | 6.5% | -90 / -30 | 46.5% / 0.0% | 0.015 |
| fast | tr | 17.5% | 7.0% | -155 / -30 | 62.1% / 1.7% | 0.016 |
| turbo | en | 9.6% | 5.0% | -340 / -30 | 77.5% / 22.4% | 0.017 |
| turbo | nl | 8.7% | 4.5% | -310 / -30 | 76.7% / 18.3% | 0.020 |
| turbo | fr | 6.6% | 2.8% | -330 / -30 | 89.5% / 19.3% | 0.019 |
| turbo | de | 5.3% | 2.0% | -310 / -30 | 80.0% / 11.1% | 0.016 |
| turbo | tr | 8.3% | 3.8% | -305 / -30 | 67.2% / 3.5% | 0.017 |
| best | en | 10.0% | 6.6% | -110 / -30 | 51.0% / 12.2% | 0.026 |
| best | nl | 10.3% | 5.8% | -40 / -20 | 34.5% / 8.6% | 0.037 |
| best | fr | 8.4% | 5.2% | -40 / -20 | 26.8% / 3.6% | 0.042 |
| best | de | 8.9% | 5.9% | -55 / -30 | 33.3% / 0.0% | 0.035 |
| best | tr | 11.1% | 5.6% | -25 / -20 | 22.4% / 0.0% | 0.029 |
<!-- /eval:readme -->

Where it goes wrong:

- **Missing openings.** Some sentences that follow a pause lose their first words, or are dropped whole (4 with fast, 6 with best, none with turbo, out of 300 per model). Decoding one window at a time lost far fewer words than decoding in batches, so the app decodes one window at a time on the GPU too. In one run that mode fell into a repeating loop; see the check in RESULTS.md.
- **Names, numbers and units.** Most errors in the worst sentences are proper nouns (Geospiza, Nyiragongo, Huhne), and numbers or times written another way ("10:00-11:00 pm" as "10 to 11 p.m."), which count as errors here.
- **Starts more than 0.5 s early.** Whisper puts first words a median 305 to 340 ms early with turbo; the start correction brings the median to 30 ms before the speech, but moves a start at most 0.5 s, so 3.5% to 22.4% of turbo's starts stay over 100 ms early.
- **Fast speakers.** In Dutch and French about 80% of cues are over 17 characters per second, because the readers speak at a median 19.5 and 20.3 characters per second and a cue ends with the last spoken word.
- **Invented text** was rare: across the three GPU runs, 1 word placed in a silence was found in no reference sentence.

This is read speech from a script, not real videos; the numbers do not show how the app does on music, noise, overlap or many speakers.

## How it works

The app is one FastAPI process. It serves its own page, takes the files, runs the jobs and serves the subtitles. The packaged app starts it on a free port and opens the browser.

-   **Upload**: The browser sends the file as a stream and the app writes it to disk. `ffmpeg` lists the audio tracks.
-   **Job**: A job extracts the chosen audio track as 16 kHz mono and gives it to `faster-whisper`. Jobs run one at a time, in the order they were started.
-   **Language**: Whisper detects the language on up to two minutes of speech, not only the first 30 seconds. A language you choose on the page skips the detection.
-   **GPU**: The app looks for cuBLAS 12 and cuDNN 9, from pip or from the GPU support the packaged app downloads on Windows and Linux. When they load, the models run on the GPU. If the GPU fails during a job, the app tries the GPU once more, then runs that job on the CPU. Only missing GPU libraries or a driver error move the whole session to the CPU.
-   **Subtitles**: The app builds the subtitle lines from the word times: two lines of at most 42 characters for standard video, single lines of at most 38 characters for vertical video, one to three words of at most 16 characters for Reels captions.
-   **Editor**: The page plays the file and shows the line at the playback position. Every edit is saved in the app, and the downloads use the edited lines. Each word keeps Whisper's probability, which marks the unsure words.
-   **Video**: `ffmpeg` copies the video and adds the subtitles as a track, or burns them in with libass and the bundled Instrument Sans font, then encodes H.264. One burn runs at a time, with progress and cancel.
-   **Translation**: The app joins the lines into sentences, translates each sentence whole, then spreads the translated words over the time the sentence was spoken and builds new lines with the same rules. It runs on the CPU, so Whisper keeps the GPU. Two languages without a model between them go through English.
-   **Kept work**: Each job is one JSON file next to the uploaded files, written whole and then swapped in, so a crash never leaves half a file. Jobs that were running when the app closed come back as stopped and can be resumed.
-   **Closing**: The page keeps one connection open. When no page is connected for about a minute and no job is running, the desktop app closes itself. Your work stays on disk.

## Project structure

```
GetSubtitlesApp/
├── app/
│   ├── main.py          the routes: page, uploads, jobs, subtitles, editing, storage, GPU support
│   ├── engine.py        Whisper models: loading, caching, download progress, GPU to CPU fallback
│   ├── gpu.py           GPU support: cuBLAS and cuDNN from PyPI, for Windows and Linux, checked by checksum
│   ├── audio.py         ffmpeg: audio tracks, 16 kHz mono wav
│   ├── subtitles.py     subtitle lines, reading speed and the .srt, .vtt, .txt writers
│   ├── reels.py         Reels captions: one to three words at a time, with their word times
│   ├── ass.py           the .ass writer, for files and for burned-in video
│   ├── video.py         videos with a subtitle track or burned-in subtitles
│   ├── translation.py   OPUS-MT models on CTranslate2: the languages, downloads, translating
│   ├── retime.py        sentences out of lines, and translated words back on the speech time
│   ├── store.py         kept jobs on disk, so nothing is lost when the app closes
│   └── static/          the page: index.html, style.css, app.js, fonts
├── launcher.py          the desktop app: free port, browser, storage folder, closing
├── build.py             builds the app for Windows, Linux or macOS with PyInstaller
├── tools/smoke_app.py   runs one real file through a built app
├── tests/               unit, API, real browser and real model tests
├── eval/                line length, reading speed and timing measured on subtitle files
├── docs/release-checklist.md
├── .github/workflows/   tests on every push; builds and attaches the three apps on a release tag
├── Dockerfile           the app in a container
├── Dockerfile.hf        the Hugging Face demo
└── docker-compose.yml
```

---

## Disclaimer and privacy

- **Accuracy**: Whisper makes mistakes, mostly with technical terms, accents and background noise. Check the subtitles before you use them.
- **The Hugging Face demo**: Files are processed on a shared server and deleted from it about an hour after you last used them. The demo counts how many times the page is opened each day; it keeps only that number, with no address, browser or text. **Do not upload sensitive, confidential or personal data** to the demo.
- **The app on your computer**: Your files are processed on your own CPU or GPU and never sent anywhere. The only downloads are the models and, if you ask for it, the GPU support. The app keeps a copy of each file for 3 days after you last use it and the subtitles for 90 days, in its own folder, and one button deletes all of it.

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE). The licenses of the third-party parts it includes are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Acknowledgements

-   OpenAI's Whisper, through faster-whisper.
-   FastAPI and uvicorn.
-   The Syne, Instrument Sans and IBM Plex Mono fonts (SIL Open Font License).
