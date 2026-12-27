# Project: Speech Emotion Recognition
## Goal
A web app that predicts one of 6 emotions (angry, disgust, fear, happy,
neutral, sad) from a short speech clip.
## User
I am a beginner. Explain each step in simple words. Give me the exact
command to run and the output I should expect.
## Stack
Python 3.12 in .venv, librosa, soundfile, numpy, pandas, scikit-learn,
PyTorch (training only), ONNX Runtime (inference), Streamlit, pytest.
## Layout
src/ (audio.py, data.py, train_baseline.py, model.py, train_cnn.py,
evaluate.py, export_onnx.py, predict.py), app.py, models/, reports/,
tests/, data/ (never committed).
## Rules
- All audio loading and feature code lives in src/audio.py. Training and
  the app must both use it.
- Split by speaker: no actor may appear in more than one of train,
  validation or test.
- Never tune on the test set. Never report a number you did not get by
  running code.
- Random seed 42.
- requirements.txt holds only what the deployed app needs.
  requirements-train.txt holds training extras.
- Do not add features I did not ask for. Ask before deleting files.
- End each task by running the code and showing me the real output.
