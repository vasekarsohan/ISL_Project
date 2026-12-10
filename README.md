# VaniSetu ISL

[![VaniSetu CI/CD](https://github.com/vasekarsohan/ISL_Project/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/vasekarsohan/ISL_Project/actions/workflows/ci-cd.yml)

VaniSetu ISL is a React workspace with a Python API for bidirectional Indian Sign Language translation. Sign recognition uses a 49-class word model and an eight-class phrase model. The English-to-sign workflow translates supported English into ISL glosses and animates a signing figure from hand, face, and body landmarks.

## Run locally

Use Python 3.11 and Node.js 22.12 or later. Run the commands from the project root in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.runtime.txt
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe app.py
```

Open [VaniSetu](http://127.0.0.1:8501). In **Live Translator**, keep **Split** for both directions or choose **Signer** or **Operator** to focus on one direction. Try “Bring me food.” in the **Speaker Response** panel. The avatar supports greetings, simple statements about how someone feels, and requests to bring food or water.

In **Word Translator**, upload or capture a single ISL sign for English recognition, or type a supported English word such as `water` to animate it. Use **Supported words** to browse the English-to-sign vocabulary. ISL signer review of both animation modes is pending. The session transcript can be downloaded as text.

The repository includes the motion bank in `data/production/isl_motion.npz`. To rebuild it from the ISL-CSLRT word frames, run the following command.

```powershell
.\.venv\Scripts\python.exe -m scripts.build_isl_motion_bank
```

For frontend development, keep the Python API running and launch Vite in a second terminal.

```powershell
npm --prefix frontend run dev
```

The microphone and camera belong to the visitor's browser. Capture requires localhost or HTTPS and device permissions. Microphone transcription uses FFmpeg on the server and Google's speech recognition service. Install `ffmpeg` on your local PATH for this feature. English audio playback uses voices available in the browser.

## Run with Docker

Build a Linux image from the project root with Docker Desktop in Linux container mode. The image includes the React build, FastAPI, the two v2 classifiers, their benchmark summaries, 15 signing tracks, and FFmpeg. It runs as an unprivileged user. You can use recognition and animation without mounting any datasets.

```powershell
docker build --platform linux/amd64 -t vanisetu:local .
docker run --rm --publish 127.0.0.1:8501:8501 vanisetu:local
```

Open [VaniSetu](http://localhost:8501) or check [API health](http://localhost:8501/api/health). To use a published build, pull the GitHub Container Registry image. Private packages require a GitHub account with read access and a Docker login to `ghcr.io`.

```powershell
docker pull ghcr.io/vasekarsohan/isl_project:latest
docker run --rm --publish 127.0.0.1:8501:8501 ghcr.io/vasekarsohan/isl_project:latest
```

## GitHub Actions

Open [VaniSetu CI/CD](https://github.com/vasekarsohan/ISL_Project/actions/workflows/ci-cd.yml) and select a run to see the seven jobs. Select a job to view its logs and timing.

| Job | What it does |
| --- | --- |
| Code Quality | Compiles Python and runs Ruff to catch errors such as undefined names. |
| Backend Tests | Tests FastAPI endpoints, input validation, animation, and media handling. |
| Frontend Build | Builds the React app using the npm lockfile and saves the bundle. |
| Model Validation | Checks for overlap across benchmark splits, recalculates test accuracy from saved predictions, and exercises both serving models and all 15 motion tracks. |
| Docker Build | Packages the saved React bundle and Python service into a Linux image archive. |
| Container Testing | Starts the image with external networking disabled and verifies health, the frontend, API, models, and FFmpeg decoding. The speech service is mocked. |
| Publish to GHCR | Checks the tested archive's SHA-256 and commit label, then publishes `latest` and `sha-<commit>` tags. |

Pushes to the default branch run all seven jobs. Pull requests, other branches, and manual runs stop after container testing, so GitHub marks publication as skipped. To start a manual check, select **Run workflow** on the workflow page. The frontend bundle and Docker archive are kept as workflow artifacts for one day. Published images remain available from GHCR. Hosting the app requires a separate deployment target.

Run the same report and application checks locally after installing the runtime dependencies and FFmpeg.

```powershell
.\.venv\Scripts\python.exe -m scripts.check_sentence_reports
.\.venv\Scripts\python.exe -m scripts.smoke_test --only backend
.\.venv\Scripts\python.exe -m scripts.smoke_test --only models
.\.venv\Scripts\python.exe -m scripts.smoke_test --require-ffmpeg
```

## Project layout

| Path | Purpose |
| --- | --- |
| `frontend/` | VaniSetu React interface and Vite build |
| `app.py`, `signbridge/web.py` | Local launcher and Python HTTP API |
| `signbridge/recognition/` | Video sampling, word and sentence inference, and shared landmark features |
| `signbridge/production/` | English-to-ISL grammar and landmark timeline generation |
| `scripts/` | Landmark extraction and model training |
| `dataset/` | Original Amrita SLR and ISL-CSLRT datasets |
| `data/` | Packaged motion bank and local training arrays, mappings, and landmarks |
| `models/` | Weights, scalers, and labels used by the apps |
| `reports/` | Evaluation results, landmark extraction records, and the signer audit template |

## Recognition benchmark

For training, install the full dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. The original videos, training arrays, and local mapping files are excluded from Git and Docker. The fresh-video experiment is evaluated separately and its weights are excluded from the serving image.

Both v2 models use Extra Trees on hand shape and body-relative motion. The benchmark groups exact matches by video bytes or landmark arrays, removes conflicting duplicate groups, and assigns unique clips to train, validation, and test. The phrase test has two clips per supported phrase. The source data lacks the signer IDs needed for a signer-independent split.

| Mode | Original architecture refit | V2 model | Held-out clips |
|---|---:|---:|---:|
| Word | 117/178 (65.73%) | 120/178 (67.42%) | 178 |
| Phrase | 6/16 (37.50%) | 10/16 (62.50%) | 16 |

The full split audit, development cross-validation results, and test predictions are in `reports/model_benchmark/`. Reprocessing all 16 held-out phrase videos reproduced the cached-landmark predictions. The first phrase benchmark counted a duplicate recording in both validation and test. The final model for that benchmark used the validation clip during fitting. Word inference prepares the same 224×224 JPEG frames used for the saved Amrita landmarks.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_model_benchmark
.\.venv\Scripts\python.exe -m scripts.train_model_candidates sentence
.\.venv\Scripts\python.exe -m scripts.train_model_candidates word
.\.venv\Scripts\python.exe -m scripts.benchmark_word_gru
```

The benchmark writes development-selected models to `models/experiments/`. The app loads the evaluated v2 bundles in `models/word/` and `models/sentence/`, with support for the prior model formats. The word benchmark uses `data/words/video_index.csv` to connect array rows with the source recordings.

To regenerate the sentence landmarks from source videos, run the extractor before training.

```powershell
.\.venv\Scripts\python.exe -m scripts.extract_sentence_landmarks
```

## Full-corpus sentence experiment

The full-corpus experiment inventories every clip in `Videos_Sentence_Level` and matches folder names to the corpus gloss annotations. It records clips excluded for label review, missing hand landmarks, and duplicates. Each eligible gloss gets one validation clip and one test clip. The split is clip-level because verified signer IDs are unavailable.

The first command prepares the split. The second decodes each eligible original video and runs MediaPipe on 16 sampled frames. The third trains Extra Trees, BiGRU, and TCN with the newly extracted landmarks.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_full_sentence_benchmark
.\.venv\Scripts\python.exe -m scripts.prepare_fresh_sentence_benchmark
.\.venv\Scripts\python.exe -m scripts.train_full_sentence_benchmark --fresh
```

The extractor writes arrays to `data/sentences/fresh_video_landmarks/`. Use `--resume` with `prepare_fresh_sentence_benchmark` to continue an interrupted extraction. The extraction report and model scores are in `reports/fresh_sentence_benchmark/`, and model weights are in `models/experiments/fresh_sentence/`. The previous benchmark and its split are in `reports/full_sentence_benchmark/`.
