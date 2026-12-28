"""Tests for ONNX Runtime inference without PyTorch, including edge-case audio."""

from __future__ import annotations

import io
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from src.audio import EMOTIONS
from src.predict import DEFAULT_ONNX_PATH, PROJECT_ROOT, check_clip, load_model, predict


def _make_wav_buffer(
    duration_sec: float = 2.0,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.4,
) -> io.BytesIO:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sample_rate), endpoint=False, dtype=np.float32)
    mono = (amplitude * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    data = np.stack([mono] * channels, axis=1) if channels > 1 else mono
    buf = io.BytesIO()
    sf.write(buf, data, sample_rate, format="WAV", subtype="FLOAT")
    buf.seek(0)
    return buf


@pytest.mark.parametrize(
    ("duration_sec", "sample_rate", "channels", "amplitude"),
    [
        (2.0, 16000, 1, 0.4),   # standard mono 16 kHz
        (2.5, 48000, 2, 0.5),   # stereo 48 kHz
        (15.0, 16000, 1, 0.3),  # very long clip
        (2.5, 16000, 1, 0.0),   # pure silence (safe finite output)
        (0.0, 16000, 1, 0.0),   # empty 0-sample WAV (safe finite output)
    ],
)
def test_predict_returns_six_probabilities_across_edge_cases(
    duration_sec: float,
    sample_rate: int,
    channels: int,
    amplitude: float,
) -> None:
    """Verify predict(file) returns valid 6-class probabilities across stereo, long, silent, and empty WAVs."""
    if not DEFAULT_ONNX_PATH.exists():
        pytest.skip("models/model.onnx not exported yet")

    session = load_model()
    buf = _make_wav_buffer(duration_sec=duration_sec, sample_rate=sample_rate, channels=channels, amplitude=amplitude)
    probs = predict(buf, session=session)
    assert list(probs.keys()) == EMOTIONS
    values = np.array(list(probs.values()), dtype=np.float64)
    assert np.all(np.isfinite(values))
    assert np.all((values >= 0.0) & (values <= 1.0))
    assert np.isclose(np.sum(values), 1.0, atol=1e-5)


def test_check_clip_edge_cases() -> None:
    """Reject empty, short, and silent clips; accept very long and stereo clips."""
    ok_empty_bytes, _, _ = check_clip(io.BytesIO(b""))
    assert not ok_empty_bytes

    ok_empty_wav, _, _ = check_clip(_make_wav_buffer(duration_sec=0.0, amplitude=0.0))
    assert not ok_empty_wav

    ok_short, msg_short, _ = check_clip(_make_wav_buffer(duration_sec=0.6, amplitude=0.4))
    assert not ok_short
    assert "at least 1.0 second" in (msg_short or "")

    ok_silent, msg_silent, _ = check_clip(_make_wav_buffer(duration_sec=2.0, amplitude=1e-5))
    assert not ok_silent
    assert "silent" in (msg_silent or "").lower()

    ok_zero, msg_zero, _ = check_clip(_make_wav_buffer(duration_sec=2.0, amplitude=0.0))
    assert not ok_zero
    assert "silent" in (msg_zero or "").lower()

    ok_long, msg_long, _ = check_clip(_make_wav_buffer(duration_sec=15.0, amplitude=0.3))
    assert ok_long
    assert msg_long is None

    ok_stereo, msg_stereo, _ = check_clip(_make_wav_buffer(duration_sec=2.5, sample_rate=48000, channels=2, amplitude=0.4))
    assert ok_stereo
    assert msg_stereo is None


def test_predict_does_not_import_torch() -> None:
    """Ensure importing and calling src.predict never imports torch, pandas, or matplotlib."""
    if not DEFAULT_ONNX_PATH.exists():
        pytest.skip("models/model.onnx not exported yet")

    code = (
        "import sys; "
        "from src.predict import check_clip, load_model, predict; "
        "assert 'torch' not in sys.modules, 'torch was imported!'; "
        "assert 'pandas' not in sys.modules, 'pandas was imported!'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib was imported!'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout
