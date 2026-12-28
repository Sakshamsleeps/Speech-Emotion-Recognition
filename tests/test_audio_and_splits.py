"""Tests for speaker-independent splits and fixed-shape audio/log-mel outputs."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.audio import N_MELS, TARGET_NUM_SAMPLES, inspect_audio, load_audio, log_mel
from src.data import METADATA_PATH, PROJECT_ROOT, SPLITS_PATH, load_dataset_with_splits

EXPECTED_SPEC_SHAPE = (N_MELS, 301)


def _make_wav_buffer(duration_sec: float, sample_rate: int, channels: int = 1, amplitude: float = 0.5) -> io.BytesIO:
    """Create an in-memory WAV file with a sine wave (or silence if amplitude == 0)."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, num=num_samples, endpoint=False, dtype=np.float32)
    mono = (amplitude * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    if channels > 1:
        data = np.stack([mono] * channels, axis=1)
    else:
        data = mono
    buf = io.BytesIO()
    sf.write(buf, data, sample_rate, format="WAV", subtype="FLOAT")
    buf.seek(0)
    return buf


def test_splits_have_no_actor_overlap() -> None:
    """Fail if any actor appears in more than one split or a dataset is missing from a split."""
    assert SPLITS_PATH.exists(), f"Missing splits file: {SPLITS_PATH}"
    splits_df = pd.read_csv(SPLITS_PATH)

    assert set(splits_df.columns) == {"dataset", "actor_id", "split"}
    assert set(splits_df["split"].unique()) == {"train", "val", "test"}

    splits_per_actor = splits_df.groupby("actor_id")["split"].nunique()
    overlapping = splits_per_actor[splits_per_actor > 1]
    assert overlapping.empty, f"Actors found in multiple splits: {overlapping.index.tolist()}"

    for dataset, group in splits_df.groupby("dataset"):
        assert set(group["split"].unique()) == {"train", "val", "test"}, (
            f"Dataset {dataset} is missing at least one split."
        )


def test_metadata_splits_disjoint_if_present() -> None:
    """If data/metadata.csv exists locally, verify joined clips have zero speaker leakage."""
    if not METADATA_PATH.exists():
        pytest.skip("data/metadata.csv not present locally")

    merged = load_dataset_with_splits(METADATA_PATH, SPLITS_PATH)
    train_actors = set(merged.loc[merged["split"] == "train", "actor_id"])
    val_actors = set(merged.loc[merged["split"] == "val", "actor_id"])
    test_actors = set(merged.loc[merged["split"] == "test", "actor_id"])

    assert train_actors.isdisjoint(val_actors), "Actor overlap between train and val"
    assert train_actors.isdisjoint(test_actors), "Actor overlap between train and test"
    assert val_actors.isdisjoint(test_actors), "Actor overlap between val and test"


@pytest.mark.parametrize(
    ("duration_sec", "sample_rate", "channels", "amplitude"),
    [
        (0.0, 16000, 1, 0.0),   # empty 0-sample WAV -> safe zeros
        (1.0, 16000, 1, 0.4),   # shorter than 3s -> padded
        (3.0, 16000, 1, 0.5),   # exact 3s
        (5.2, 16000, 1, 0.3),   # longer than 3s -> cut
        (15.0, 16000, 1, 0.3),  # very long clip -> cut to 3s
        (2.2, 48000, 2, 0.6),   # stereo 48 kHz -> mono 16 kHz padded
        (2.5, 16000, 1, 0.0),   # pure silence -> safe zeros
    ],
)
def test_load_audio_and_log_mel_consistent_shapes(
    duration_sec: float,
    sample_rate: int,
    channels: int,
    amplitude: float,
) -> None:
    """Fail if load_audio or log_mel outputs differ in shape across input variations."""
    wav_buf = _make_wav_buffer(duration_sec, sample_rate, channels=channels, amplitude=amplitude)
    audio = load_audio(wav_buf)

    assert audio.shape == (TARGET_NUM_SAMPLES,)
    assert audio.dtype == np.float32
    assert np.all(np.isfinite(audio))

    if amplitude > 0.0 and duration_sec > 0.0:
        assert np.isclose(np.max(np.abs(audio)), 1.0, atol=1e-4)
    else:
        assert np.all(audio == 0.0)

    spec = log_mel(audio)
    assert spec.shape == EXPECTED_SPEC_SHAPE
    assert spec.dtype == np.float32
    assert np.all(np.isfinite(spec))

    if amplitude > 0.0 and duration_sec > 0.0:
        assert abs(float(np.mean(spec))) < 1e-4
        assert abs(float(np.std(spec)) - 1.0) < 1e-3


def test_inspect_audio_edge_cases() -> None:
    """Verify inspect_audio handles empty, silent, very long, and stereo buffers safely."""
    empty_bytes = inspect_audio(io.BytesIO(b""))
    assert not empty_bytes["ok"]

    zero_samples = inspect_audio(_make_wav_buffer(0.0, 16000, channels=1, amplitude=0.0))
    assert not zero_samples["ok"]
    assert zero_samples["error"] == "empty_or_invalid_header"

    silent = inspect_audio(_make_wav_buffer(2.5, 16000, channels=1, amplitude=0.0))
    assert silent["ok"]
    assert silent["is_silent"]

    very_long = inspect_audio(_make_wav_buffer(15.0, 16000, channels=1, amplitude=0.3))
    assert very_long["ok"]
    assert not very_long["is_silent"]
    assert np.isclose(very_long["duration_sec"], 15.0, atol=1e-3)

    stereo = inspect_audio(_make_wav_buffer(2.5, 48000, channels=2, amplitude=0.4))
    assert stereo["ok"]
    assert not stereo["is_silent"]
    assert stereo["sample_rate"] == 48000


def test_real_clips_consistent_shape_if_present() -> None:
    """Verify real RAVDESS (48 kHz) and CREMA-D (16 kHz) clips share identical output shapes."""
    if not METADATA_PATH.exists():
        pytest.skip("data/metadata.csv not present locally")

    df = pd.read_csv(METADATA_PATH)
    shapes = set()
    for dataset in ["cremad", "ravdess"]:
        sample_rel = df.loc[df["dataset"] == dataset, "path"].iloc[0]
        audio = load_audio(Path(PROJECT_ROOT) / sample_rel)
        spec = log_mel(audio)
        assert audio.shape == (TARGET_NUM_SAMPLES,)
        shapes.add(spec.shape)

    assert shapes == {EXPECTED_SPEC_SHAPE}
