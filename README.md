# Deepfake detection for faces and voices

This project checks whether the face in an image or video, or the voice in a recording, has been manipulated.
The face and the voice are scored by separate models, each calibrated on held-out data. When a video has
both, the two calibrated probabilities are combined by a fusion rule chosen on validation data.
Every result comes with its evidence: per-frame scores, the face crops the model saw with heat maps of the regions that drove the score,
and per-window voice scores over a spectrogram.

The models are trained and evaluated in this repository from public datasets, and the numbers below
come from data the models never saw while being trained or tuned.

## What it looks like

<!-- DEMO VIDEO: on GitHub, edit this file and drag the .mp4 here; GitHub replaces this line with the video link. -->

A deepfake from the FaceForensics++ test split (never seen in training). Every sampled frame scores high, and the
heat maps show which parts of the face moved the score:

![Result for a face-swapped video](docs/images/result-fake-video.png)

<table>
<tr>
<td width="50%"><b>A real video from the same test split.</b> One frame scores 77%, but the video as a whole is 7%: averaging over frames keeps a single odd frame from deciding the verdict.<br><br><img src="docs/images/result-real-video.png" alt="Result for a real video"></td>
<td width="50%"><b>A synthetic voice (ASVspoof 2019, attack A17).</b> Each 2-second window of speech is scored and drawn under the spectrogram.<br><br><img src="docs/images/result-fake-voice.png" alt="Result for a synthetic voice"></td>
</tr>
<tr>
<td width="50%"><b>Upload page.</b><br><br><img src="docs/images/upload.png" alt="Upload page"></td>
<td width="50%"><b>Model page</b>, with the test-set numbers shown in the app.<br><br><img src="docs/images/models.png" alt="Model performance page"></td>
</tr>
</table>

## Results

All numbers are on test data scored once, after every choice was made on validation data.
Full tables, curves and per-method breakdowns are in [`reports/`](reports/).

### Face manipulation (FaceForensics++ c23, 280 test videos, 140 real / 140 fake)

| backbone | video ROC-AUC | EER | accuracy | precision | recall | F1 | FPR | FNR |
|---|---|---|---|---|---|---|---|---|
| **CLIP ViT-B/16 (selected)** | **0.866** | **0.225** | **0.782** | 0.797 | 0.757 | 0.777 | 0.193 | 0.243 |
| EfficientNet-B0 (ImageNet) | 0.679 | 0.350 | 0.636 | 0.606 | 0.779 | 0.681 | 0.507 | 0.221 |

Frame-level ROC-AUC for CLIP is 0.836; averaging over a video lifts it to 0.866. Detection rate by method
(test videos, threshold 0.5): Deepfakes 0.93, FaceSwap 0.89, Face2Face 0.79, FaceShifter 0.79,
**NeuralTextures 0.39**. NeuralTextures changes only the mouth region subtly, and frozen features barely
register it. The learning curve was still rising at 480 training videos, so more data would help.

### Synthetic speech (ASVspoof 2019 LA eval, 2,080 clips, attacks A07-A19)

| features | ROC-AUC | EER | accuracy | precision | recall | FPR | FNR |
|---|---|---|---|---|---|---|---|
| **wav2vec2-base layer 10 (selected)** | **0.965** | **0.099** | **0.897** | 0.978 | 0.812 | 0.018 | 0.188 |
| spectral statistics (baseline) | 0.706 | 0.368 | 0.663 | 0.794 | 0.440 | 0.114 | 0.560 |

The eval attacks are different systems from the training attacks (A01-A06), so this is a test on unseen
generators. Most attacks are caught at 0.80 or better. The exceptions are A07 (0.56) and **A10 (0.09)**,
a neural TTS system the model largely misses. The layer was chosen on the dev partition: middle-to-late
wav2vec2 layers (3-10) all beat the first and last layers.

**Out of domain, In-the-Wild (1,200 real-world clips of public figures):** ROC-AUC 0.824, EER 0.242. The
ranking transfers, but the calibration does not: at the 0.5 threshold, 52% of genuine recordings are flagged.
Do not trust the voice verdict on real-world audio without review. The spectral baseline is worse than
chance here (AUC 0.34).

### Combining face and voice

No open dataset labels the face and voice separately, so fusion rules were compared on constructed pairs:
FF++ video scores paired with ASVspoof clip scores across all four cases (real+real, fake face only, fake
voice only, both fake). Chosen on validation pairs, confirmed on test pairs:

| rule (test pairs) | ROC-AUC | accuracy | recall, face-only fakes | recall, voice-only fakes |
|---|---|---|---|---|
| **noisy-OR (selected)** | **0.919** | 0.822 | **0.766** | **0.871** |
| max | 0.915 | 0.821 | 0.762 | 0.851 |
| logistic regression | 0.908 | 0.836 | 0.501 | 0.800 |
| mean | 0.916 | 0.778 | 0.102 | 0.747 |

Averaging has a similar AUC but misses 90% of face-only fakes. A genuine voice drags a swapped face
back towards "real". Noisy-OR, P = 1 - (1 - p_face)(1 - p_voice), flags the file if either part is
manipulated.

## How it works

```
upload ──► probe (ffprobe / Pillow, by content, not extension)
             │
             ├─ image / video ─► sample 32 frames ─► YuNet face detection ─► eye-line alignment, 224 px crop
             │                     ─► IoU face tracks ─► frozen backbone ─► logistic head ─► Platt calibration
             │                     ─► per-track aggregation (rule chosen on val) ─► video-level calibration
             │                     ─► heat maps on the most suspicious frames (occlusion for CLIP, Grad-CAM for CNNs)
             │
             ├─ audio / video soundtrack ─► 16 kHz mono (ffmpeg) ─► speech detection ─► 2 s windows, 1 s hop
             │                     ─► silence trim ─► frozen wav2vec2-base layer ─► logistic head ─► Platt
             │
             └─ late fusion of calibrated probabilities (missing modality = single-branch result, never imputed)
                  ─► verdict with thresholds, limitations, JSON report
```

Design decisions worth knowing:

- **Frozen backbones and linear heads.** This was built on a laptop CPU. Pretrained EfficientNet-B0,
  CLIP ViT-B/16 and wav2vec2-base stay frozen, embeddings are cached once, and only regularised
  logistic-regression heads are trained. That keeps every experiment reproducible in minutes. Frozen
  self-supervised features also tend to generalise better to unseen generators than fully fine-tuned
  detectors (Ojha et al., 2023 for images; the SSL anti-spoofing literature for speech).
- **Selection on validation only.** Backbone, regularisation strength, wav2vec2 layer and the frame-to-video
  aggregation rule are all chosen on the validation split. Test sets are scored once.
- **Leakage control.** FaceForensics++ uses the official split by source-video pair, so no identity crosses
  splits. ASVspoof partitions have disjoint speakers, and the eval partition contains attacks never seen in
  training.
- **A known shortcut, removed.** ASVspoof 2019 can be "solved" from the length of leading silence. All audio is
  silence-trimmed in training and inference, so the model cannot use it.
- **Calibration.** Each head is Platt-scaled on validation data so that "70%" means roughly 70%. That is also
  what makes the face and voice probabilities comparable enough to fuse.
- **Fusion.** Averaging is the obvious choice and the wrong one: a face swap with a genuine voice would be
  diluted towards "real". The fusion rules are compared in `reports/fusion/`.
- **Out of scope stays out of scope.** No face means no visual score, and less than a second of speech means
  no audio score. The report says why instead of returning a number.

## Running it

Requirements: Python 3.11 or 3.12 and FFmpeg on `PATH`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m uvicorn omnimedia.api.app:create_app --factory --port 8000
```

Open http://127.0.0.1:8000 for the web app, or http://127.0.0.1:8000/docs for the API. The trained heads are
small and committed under `artifacts/models/`. The pretrained backbones download from the Hugging Face hub on
first start (about 1 GB).

Command line, without the server:

```powershell
.\.venv\Scripts\python.exe -m omnimedia path\to\video.mp4
```

Docker is optional: `docker build -t deepfake-detection . && docker run -p 8000:8000 deepfake-detection`.

### API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/analyses` | multipart upload (`file`); returns `202` with an id. Rejects unsupported (415), undecodable (422) and oversized (413) files |
| `GET` | `/api/analyses/{id}` | job state (`queued`, `running`, `done`, `failed`), current stage, and the report when done |
| `GET` | `/api/analyses` | history, newest first |
| `GET` | `/api/models` | model cards and fusion configuration |

## Reproducing the models

```powershell
python -m ml.prepare_ffpp      # ~1.8 GB of FF++ c23 videos, official split, balanced
python -m ml.prepare_audio     # ASVspoof 2019 LA + In-the-Wild parquet files must be in data/raw (see docs)
python -m ml.prepare_faces     # face crops + EfficientNet / CLIP embeddings
python -m ml.train_audio       # selection, calibration, test evaluation -> artifacts/ + reports/audio
python -m ml.train_vision      # same for faces -> artifacts/ + reports/vision
python -m ml.evaluate_fusion   # compares fusion rules -> artifacts/models/fusion + reports/fusion
```

Dataset sources, licences and split details are in [docs/DATASETS.md](docs/DATASETS.md).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest            # unit, media, API and (if models exist) end-to-end tests
.\.venv\Scripts\python.exe -m ruff check omnimedia ml tests
.\.venv\Scripts\python.exe -m mypy
```

## Layout

```
omnimedia/          inference library and API (no training code)
  media.py          probing, validation, decoding
  vision/           face detection, alignment, tracking, backbones, Grad-CAM, video analysis
  audio/            features, speech windows, audio analysis
  heads.py          trained head + calibration artifact format
  fusion.py         late fusion rules
  pipeline.py       end-to-end analysis -> AnalysisReport
  api/              FastAPI app and background job manager
ml/                 dataset preparation, training, evaluation
web/                the web app (static HTML/CSS/JS served by the API)
artifacts/models/   trained heads + model cards (small, committed)
reports/            evaluation tables and figures (committed)
tests/
```

## Limitations

These are the limits of what was built and measured, not a list for later:

- **Narrow training data.** The face model knows the five FaceForensics++ methods, on mostly frontal, lightly
  compressed (c23) news footage. Fully AI-generated faces (diffusion, GANs), newer face-swap tools and heavily
  re-encoded social-media video are out of distribution, and nothing here measures how it does on them.
- **No cross-dataset face test.** Celeb-DF and DFDC need request forms, so the face model is only tested
  in-domain. Expect real-world accuracy below the FF++ numbers.
- **Voice calibration does not transfer.** See In-the-Wild above: real recordings are often flagged.
- **Fusion is tested on constructed pairs.** That covers independent face and voice manipulation. It does not
  cover real audio-visual deepfakes, where lip sync and the voice are generated together.
- **Frozen backbones only.** Fine-tuning the backbones would very likely do better, but needs a GPU. The heads are
  linear, on 480 training videos and 3,000 training clips.
- **Speed on CPU.** A 16-second video takes about two minutes on a laptop CPU (32 frames through CLIP, plus
  occlusion maps for the explanation). A 4-second voice clip takes about 14 seconds.
- **Explanations are about the model.** The heat maps show which regions moved the score. They are not proof of
  where an edit was made.
- **A score is evidence, not a verdict.** The app shows probabilities and thresholds for that reason, and
  never shows 0% or 100%.
