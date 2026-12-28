"""Audio loading and feature extraction shared by training and inference."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, BinaryIO

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000
CLIP_DURATION_SEC = 3.0
TARGET_NUM_SAMPLES = int(TARGET_SR * CLIP_DURATION_SEC)
TRIM_TOP_DB = 25

N_MELS = 64
N_FFT = 512
WIN_LENGTH = int(0.025 * TARGET_SR)  # 25 ms -> 400 samples
HOP_LENGTH = int(0.010 * TARGET_SR)  # 10 ms -> 160 samples

SILENT_RMS_THRESHOLD = 1e-4


def inspect_audio(path: str | Path) -> dict[str, Any]:
    """Read an audio file and report health, duration, and amplitude stats."""
    file_path = Path(path)
    try:
        samples, sample_rate = sf.read(file_path, dtype="float32", always_2d=False)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"decode_error: {exc}",
            "sample_rate": None,
            "num_samples": 0,
            "duration_sec": 0.0,
            "max_abs": 0.0,
            "rms": 0.0,
            "is_silent": False,
        }

    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)

    num_samples = int(samples.shape[0])
    if sample_rate <= 0 or num_samples == 0:
        return {
            "ok": False,
            "error": "empty_or_invalid_header",
            "sample_rate": int(sample_rate),
            "num_samples": num_samples,
            "duration_sec": 0.0,
            "max_abs": 0.0,
            "rms": 0.0,
            "is_silent": False,
        }

    if not np.all(np.isfinite(samples)):
        return {
            "ok": False,
            "error": "non_finite_samples",
            "sample_rate": int(sample_rate),
            "num_samples": num_samples,
            "duration_sec": float(num_samples / sample_rate),
            "max_abs": 0.0,
            "rms": 0.0,
            "is_silent": False,
        }

    max_abs = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    is_silent = max_abs == 0.0 or rms < SILENT_RMS_THRESHOLD

    return {
        "ok": True,
        "error": None,
        "sample_rate": int(sample_rate),
        "num_samples": num_samples,
        "duration_sec": float(num_samples / sample_rate),
        "max_abs": max_abs,
        "rms": rms,
        "is_silent": is_silent,
    }


def load_audio(file: str | os.PathLike[str] | BinaryIO) -> np.ndarray:
    """Load audio as mono 16 kHz, trim silence, peak-normalise, and pad/cut to 3 seconds."""
    if hasattr(file, "seek"):
        file.seek(0)

    samples, sample_rate = sf.read(file, dtype="float32", always_2d=False)
    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim > 1:
        samples = np.mean(samples, axis=1, dtype=np.float32)

    if sample_rate != TARGET_SR and samples.size > 0:
        samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=TARGET_SR)
        samples = np.asarray(samples, dtype=np.float32)

    if samples.size > 0:
        samples, _ = librosa.effects.trim(samples, top_db=TRIM_TOP_DB)

    if samples.size > 0:
        peak = float(np.max(np.abs(samples)))
        if peak > 0.0:
            samples = samples / peak

    if samples.shape[0] > TARGET_NUM_SAMPLES:
        samples = samples[:TARGET_NUM_SAMPLES]
    elif samples.shape[0] < TARGET_NUM_SAMPLES:
        pad_width = TARGET_NUM_SAMPLES - samples.shape[0]
        samples = np.pad(samples, (0, pad_width), mode="constant")

    return np.asarray(samples, dtype=np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Compute a per-clip normalised 64-band log-mel spectrogram (25 ms window, 10 ms hop)."""
    audio_f32 = np.asarray(audio, dtype=np.float32)
    mel_power = librosa.feature.melspectrogram(
        y=audio_f32,
        sr=TARGET_SR,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )

    peak_power = float(np.max(mel_power))
    ref_val = peak_power if peak_power > 0.0 else 1.0
    log_mel_db = librosa.power_to_db(mel_power, ref=ref_val, top_db=80.0)

    mean = float(np.mean(log_mel_db))
    std = float(np.std(log_mel_db))
    if std > 1e-6:
        normalised = (log_mel_db - mean) / std
    else:
        normalised = log_mel_db - mean

    return np.asarray(normalised, dtype=np.float32)
