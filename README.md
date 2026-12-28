# Speech Emotion Recognition

A Streamlit web app that predicts one of **6 emotions** (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`) from a short speech clip using a lightweight 4-block CNN exported to ONNX (`models/model.onnx`).

## What the App Does

- Lets you **record directly from your microphone** or **upload an audio file** (`.wav`, `.mp3`, `.ogg`, or `.flac`, max `10 MB`).
- Plays back your audio clip and validates that it is at least `1.0` second long and not silent.
- Extracts a standardised `16 kHz` mono `3.0`-second clip and `64`-band log-mel spectrogram via `src/audio.py`, then runs `models/model.onnx` with **ONNX Runtime** (no PyTorch needed at inference).
- Displays the top predicted emotion, confidence percentage, an *"unsure"* warning if top confidence is below `50%`, and a bar chart of all 6 emotion probabilities.

---

## Setup Commands

### 1. Run the Web App Only (Minimal Deployment Environment)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

*(No `packages.txt` system libraries are required; `soundfile` bundles `libsndfile` inside its wheel.)*

### 2. Full Training, Evaluation, and Export Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-train.txt
python -m src.data
python -m src.train_baseline
python -m src.train_cnn
python -m src.evaluate
python -m src.export_onnx
pytest -v
```

---

## Test Set Results (from `reports/results.md`)

Evaluated **once** on **1,192 held-out test clips** across **16 unseen actors** (`1,060` CREMA-D clips / `13` actors, `132` RAVDESS clips / `3` actors; zero speaker overlap with train/validation):

| Model | Test Accuracy | Test Macro-F1 |
| --- | ---: | ---: |
| Baseline (`MFCC+Delta RBF SVM`) | 50.92% (`0.5092`) | `0.5053` |
| EmotionCNN (`4-Block Log-Mel CNN`, 389,862 params) | **52.18%** (`0.5218`) | **`0.5176`** |

### Per-Dataset Test Breakdown

| Model | Dataset | Clips | Actors | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline SVM | CREMA-D | 1,060 | 13 | 51.79% (`0.5179`) | `0.5140` |
| Baseline SVM | RAVDESS | 132 | 3 | 43.94% (`0.4394`) | `0.4135` |
| EmotionCNN | CREMA-D | 1,060 | 13 | **53.87%** (`0.5387`) | **`0.5333`** |
| EmotionCNN | RAVDESS | 132 | 3 | 38.64% (`0.3864`) | `0.3747` |

---

## Limitations

- **Acted English speech only:** Trained on English actors speaking scripted sentences (RAVDESS and CREMA-D). Performance on natural conversational speech, background noise, accents, or other languages may be lower.
- **Moderate accuracy & class overlap:** Overall test accuracy is `52.18%` (`6` classes; random guessing is `16.7%`). Low-energy `fear` and `neutral` clips are frequently confused with `sad` after peak-normalisation, while high-energy `happy` overlaps with `fear` and `angry`.
- **Fixed 3-second window:** After trimming silence, clips longer than `3.0` seconds are truncated; clips shorter than `1.0` second or nearly silent are rejected.
- **Intended use & privacy:** Not for medical, hiring, or surveillance decisions. The app processes audio in memory and does not save uploaded or recorded clips.

---

## Dataset Credits & Licenses

- **RAVDESS** — Livingstone SR, Russo FA (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. Zenodo ([record 1188976](https://zenodo.org/records/1188976), DOI: `10.5281/zenodo.1188976`). Licensed under **CC BY-NC-SA 4.0** (non-commercial use, attribution, share-alike).
- **CREMA-D** — Cao H, Cooper DG, Keutmann MK, Gur RC, Nenkova A, Verma R (2014). *Crowd-sourced Emotional Multimodal Actors Dataset (CREMA-D)* ([GitHub](https://github.com/CheyneyComputerScience/CREMA-D)). Database licensed under **ODbL v1.0**; individual contents licensed under **DbCL v1.0**.
