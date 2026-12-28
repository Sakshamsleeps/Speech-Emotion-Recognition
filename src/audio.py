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
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]

N_MELS = 64
N_MFCC = 40
N_FFT = 512
WIN_LENGTH = int(0.025 * TARGET_SR)  # 25 ms -> 400 samples
HOP_LENGTH = int(0.010 * TARGET_SR)  # 10 ms -> 160 samples

SILENT_RMS_THRESHOLD = 1e-4


def inspect_audio(
    file: str | os.PathLike[str] | BinaryIO,
    silent_rms_threshold: float = SILENT_RMS_THRESHOLD,
) -> dict[str, Any]:
    """Read an audio file or stream and report health, duration, and amplitude stats."""
    try:
        if hasattr(file, "seek"):
            file.seek(0)
        samples, sample_rate = sf.read(file, dtype="float32", always_2d=False)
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
    is_silent = max_abs == 0.0 or rms < silent_rms_threshold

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


def mfcc_features(audio: np.ndarray) -> np.ndarray:
    """Compute mean and std over time of 40 MFCCs and their first-order deltas (160 features)."""
    audio_f32 = np.asarray(audio, dtype=np.float32)
    mfcc = librosa.feature.mfcc(
        y=audio_f32,
        sr=TARGET_SR,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
    )
    delta = librosa.feature.delta(mfcc)
    stacked = np.vstack([mfcc, delta])
    mean = np.mean(stacked, axis=1)
    std = np.std(stacked, axis=1)
    return np.concatenate([mean, std]).astype(np.float32)


def augment_audio(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random time shift and small Gaussian noise (training data only)."""
    shifted = np.asarray(audio, dtype=np.float32).copy()
    max_shift = int(0.25 * TARGET_SR)  # up to +-0.25s
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift > 0:
        shifted = np.pad(shifted[:-shift], (shift, 0), mode="constant")
    elif shift < 0:
        shifted = np.pad(shifted[-shift:], (0, -shift), mode="constant")

    noise_std = float(rng.uniform(0.0, 0.015))
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=shifted.shape).astype(np.float32)
        shifted = shifted + noise

    peak = float(np.max(np.abs(shifted)))
    if peak > 1.0:
        shifted = shifted / peak
    return np.asarray(shifted, dtype=np.float32)


def spec_augment(
    spec: np.ndarray,
    rng: np.random.Generator,
    max_freq_mask: int = 8,
    max_time_mask: int = 30,
) -> np.ndarray:
    """Apply SpecAugment frequency and time masking to a normalized log-mel spectrogram."""
    augmented = np.asarray(spec, dtype=np.float32).copy()
    num_mels, num_frames = augmented.shape

    freq_width = int(rng.integers(0, max_freq_mask + 1))
    if freq_width > 0:
        f0 = int(rng.integers(0, max(1, num_mels - freq_width + 1)))
        augmented[f0 : f0 + freq_width, :] = 0.0

    time_width = int(rng.integers(0, max_time_mask + 1))
    if time_width > 0:
        t0 = int(rng.integers(0, max(1, num_frames - time_width + 1)))
        augmented[:, t0 : t0 + time_width] = 0.0

    return augmented
