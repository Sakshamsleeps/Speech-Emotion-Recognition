"""ONNX Runtime inference for speech emotion recognition (no PyTorch dependency)."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any, BinaryIO

import numpy as np
import onnxruntime as ort

from src.audio import EMOTIONS, inspect_audio, load_audio, log_mel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX_PATH = PROJECT_ROOT / "models" / "model.onnx"


def load_model(model_path: str | os.PathLike[str] = DEFAULT_ONNX_PATH) -> ort.InferenceSession:
    """Load an ONNX Runtime CPU inference session."""
    return ort.InferenceSession(str(Path(model_path).resolve()), providers=["CPUExecutionProvider"])


@lru_cache(maxsize=2)
def _load_session(model_path: str) -> ort.InferenceSession:
    """Load and cache the ONNX Runtime CPU session for direct CLI/script calls."""
    return load_model(model_path)


def check_clip(
    file: str | os.PathLike[str] | BinaryIO,
    min_duration_sec: float = 1.0,
    silent_rms_threshold: float = 1e-3,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Validate that an audio clip decodes cleanly, is >= 1s, and is not nearly silent."""
    info = inspect_audio(file, silent_rms_threshold=silent_rms_threshold)
    if not info["ok"]:
        return False, "Could not decode this audio clip. Please try another WAV, MP3, OGG, or FLAC file.", info
    if info["duration_sec"] < min_duration_sec:
        return (
            False,
            f"This clip is only {info['duration_sec']:.2f} seconds long. Please provide another clip that is at least {min_duration_sec:.1f} second long.",
            info,
        )
    if info["is_silent"]:
        return (
            False,
            "This clip is silent or nearly silent. Please record or upload another clip with clearer speech.",
            info,
        )
    return True, None, info


def predict(
    file: str | os.PathLike[str] | BinaryIO,
    model_path: str | os.PathLike[str] = DEFAULT_ONNX_PATH,
    session: ort.InferenceSession | None = None,
) -> dict[str, float]:
    """Predict 6 emotion probabilities for a speech clip using src/audio.py and ONNX Runtime."""
    audio = load_audio(file)
    spec = log_mel(audio)
    batch = spec[np.newaxis, np.newaxis, :, :].astype(np.float32)

    active_session = session if session is not None else _load_session(str(Path(model_path).resolve()))
    input_name = active_session.get_inputs()[0].name
    logits = active_session.run(None, {input_name: batch})[0][0]

    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp)
    return {emotion: float(prob) for emotion, prob in zip(EMOTIONS, probs)}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.predict <path-to-audio.wav>")
    scores = predict(sys.argv[1])
    top_emotion = max(scores, key=scores.get)
    print(f"Predicted: {top_emotion} ({scores[top_emotion] * 100:.1f}%)")
    for emotion, prob in scores.items():
        print(f"  {emotion:8s}: {prob:.4f}")
