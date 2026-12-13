# Datasets

Everything here is downloaded by scripts in `ml/`; nothing under `data/` is committed. All sources below are
reachable without request forms, which is why they were chosen. Each dataset keeps its own licence: read it
before using the models for anything other than research and education.

| Dataset | Used for | Source used by the scripts | Licence / terms |
|---|---|---|---|
| FaceForensics++ (c23) | visual train / val / test | Hugging Face mirror `bitmind/FaceForensicsC23` (single zip, read with HTTP range requests) | FaceForensics Terms of Use: non-commercial research. The YouTube source videos remain the property of their owners. |
| ASVspoof 2019 LA | audio train / val / test | Hugging Face mirror `Bisher/ASVspoof_2019_LA` | ODC Attribution License (ODC-By) |
| In-the-Wild | audio out-of-domain test only | `SpeechAntiSpoofingBenchmarks/InTheWild` (shards 0, 3, 6 of 8) | Apache-2.0 per the mirror; audio of public figures from public sources |

Not used, and why:

- **Celeb-DF, DFDC, FakeAVCeleb**: require access requests or account-bound terms. They are the natural next
  step for cross-dataset visual testing (Celeb-DF) and for learning a fusion model on genuinely paired
  audio-visual fakes (FakeAVCeleb).
- **The legacy "OMFB" data** from the earlier prototype: its source and labelling could not be verified, and
  the custom frames came from about ten personal videos, so any split would leak.

## FaceForensics++ subset

`python -m ml.prepare_ffpp` (defaults: 120 / 35 / 70 official pairs for train / val / test).

- **Split:** the official FF++ split files (`dataset/splits/{train,val,test}.json` in the FaceForensics
  repository), which list pairs of source-video ids. For each pair `(A, B)` the real videos `A`, `B` and the fakes
  `A_B`, `B_A` go into the same split. No identity or source video crosses splits.
- **Balance:** one fake per real video, with manipulation methods assigned round-robin across Deepfakes,
  Face2Face, FaceSwap, NeuralTextures and FaceShifter. Each split is about 50% fake and covers every method.
- **Frames:** 8 uniformly sampled frames per training video and 16 per val/test video, with the largest face
  aligned and cropped by exactly the code the server uses (`omnimedia.vision.faces`).

## ASVspoof 2019 LA

`python -m ml.prepare_audio` samples from the official partitions:

| partition | role | bonafide | spoof | attacks |
|---|---|---|---|---|
| train | fit head | all 2,580 | 5,160 (even across A01-A06) | A01-A06 |
| dev | model selection, calibration | 1,200 | 1,200 | A01-A06 |
| eval | test, scored once | 2,000 | 2,600 (200 per attack) | A07-A19, mostly unseen |

The partitions have disjoint speakers. Every clip is silence-trimmed before features are computed, because
leading/trailing silence length alone separates the classes in ASVspoof 2019 (Müller et al., 2021). Trimming
in both training and inference removes that shortcut.

## In-the-Wild

1,500 bonafide and 1,500 spoof clips sampled from three of the eight shards. It is used only as an
out-of-domain test set and never for training, selection or calibration. It measures how far performance
drops on real recordings of public figures.
