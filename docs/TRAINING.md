# Training the MudraAI sign recogniser on Colab

This guide covers what we train, why, and the exact steps.
Datasets and licences are in [DATASETS.md](DATASETS.md); the model choice is in ARCHITECTURE.md §0.1 and §4.3.

## 1. Goals

**What we are building:** an isolated-sign classifier for the demo vocabulary.
It is a 1D-CNN + Transformer (~1.7M parameters), adapted from the Google ISLR 2023 1st-place solution (hoyso48, MIT licence).
It reads our landmark features (`feature_spec fs-1.0.0`, the same ones the app computes live) and outputs one of our signs or "other / not one of our signs".
It is exported to ONNX, which then replaces the app's few-shot recogniser behind the same `MlSession` interface.

**Promotion targets.** All are measured on a **signer-independent test set** (signers never seen in training, from our own recordings). The training script prints this gate at the end of every run.

| Goal | Target |
|---|---|
| Top-1 accuracy | ≥ 85% |
| Top-3 accuracy (the "Did you mean…" choices) | ≥ 95% |
| Non-signs rejected as "other" | ≥ 90% |
| Inference, one CPU core (ONNX) | p95 ≤ 15 ms |
| Beat the few-shot recogniser | higher top-1 on the same test signers |

## 2. Where everything is

| What | Where |
|---|---|
| Downloaded videos (never uploaded anywhere) | `D:\mudraai-data\raw\` (~17 GB) |
| Landmark features, one `.npz` per clip | `D:\mudraai-data\features\` (~350 MB) |
| Clip list: dataset, sign, signer, frames | `D:\mudraai-data\features\index.csv` |
| Download log with checksums | `D:\mudraai-data\manifest.jsonl` |
| Colab upload bundle | `D:\mudraai-data\colab\MudraAI.zip` |
| Training code | `ml/train/mudra_train/` |
| Colab notebook | `ml/notebooks/train_recogniser.ipynb` |

## 3. Steps

### On the laptop (once, and again whenever the data changes)

1. Download: `python ml/datasets/download.py --out D:/mudraai-data` (done).
2. Extract landmarks: `npm run extract -- --data D:/mudraai-data` and `node --experimental-strip-types ml/extract/src/convert-phrases.ts --data D:/mudraai-data` (done).
3. Build the bundle: `python ml/train/make_bundle.py --data D:/mudraai-data`.
4. Upload `D:\mudraai-data\colab\MudraAI.zip` to Google Drive as **`MyDrive/MudraAI/MudraAI.zip`**.

### In Colab

1. Open https://colab.research.google.com, choose **File → Upload notebook**, and pick `ml/notebooks/train_recogniser.ipynb`.
2. **Runtime → Change runtime type → T4 GPU.**
3. **Runtime → Run all.** Approve the Drive access prompt. The cells then:
   1. check the GPU;
   2. mount Drive and unzip the bundle onto Colab's fast local disk;
   3. install `onnx` and `onnxruntime`;
   4. **train, evaluate and export**, writing everything to `MyDrive/MudraAI/runs/run1/` (80 epochs, a few minutes on a T4);
   5. print accuracy, the weakest signs and the confusion matrix.
4. **If Colab disconnects:** reconnect and *Run all* again. Training resumes from the last finished epoch because the checkpoint lives on Drive.
5. **For a new experiment,** change `RUN = "run1"` in cell 4. Reusing a name resumes that run.

### What the run folder contains

| File | Use |
|---|---|
| `model.onnx`, `labels.json` | The model and its class list, for the app |
| `metrics.json`, `confusion_val.png`, `confusion_test.png` | Accuracy per split, per sign, and rejection rates |
| `data_report.txt`, `splits.json` | Exactly which clips were used where, so runs are comparable |
| `model_card.md` | Data sources with the attribution CC BY requires, plus the results |
| `ckpt.pt`, `best.pt` | For resuming; not needed by the app |

### Useful options (add to the command in cell 4)

- `--epochs 120`: longer training.
- `--tiers 1`: core signs only.
- `--min-clips 20`: drop thinly covered signs.
- `--no-other`: train without the "other" class.

`python -m mudra_train.train --help` lists everything.

## 4. Rules that keep results honest

- **Only licence-cleared data trains the model.** Training reads `ml/datasets/registry.json` and uses only `role: train` sources, and a test enforces this. The ISLRTC dictionary is skipped until its permission is filed.
- **Signers never cross splits.** Until our own recordings exist, the split is **clip-level**, and every report says so in capitals. INCLUDE has no signer IDs, and Common Phrases is probably one signer. **Clip-level accuracy overstates real-world accuracy, so never promote on it.**
- **Feature spec must match.** A model trained on `fs-1.0.0` only runs with the app's `fs-1.0.0` encoder.
- **Keep every run.** Run folders stay on Drive, so later models are compared on the same test signers.

## 5. Status

| Step | Status |
|---|---|
| Download datasets | done; all checksums verified |
| Landmark extraction (`ml/extract`) | done for INCLUDE (547), ISLRTC dictionary (74), Common Phrases (1,230); ISL-CSLTR retrying 98 videos that needed transcoding |
| Training code, bundle, notebook | done; smoke-tested locally (train → evaluate → ONNX parity 4e-7 → CPU p95 10.6 ms) |
| **Own recordings: 8+ consenting signers** | **not started.** Needed for a signer-independent test set, and the only source for 8 signs |
| Load `model.onnx` in the app | after the first promoted model |
