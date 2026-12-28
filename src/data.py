"""Download RAVDESS and CREMA-D, build metadata.csv, split by actor, and explore data."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import urllib.request
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audio import CLIP_DURATION_SEC, N_MELS, inspect_audio, load_audio, log_mel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAVDESS_DIR = RAW_DIR / "RAVDESS"
RAVDESS_ZIP = RAW_DIR / "Audio_Speech_Actors_01-24.zip"
CREMAD_DIR = RAW_DIR / "CREMA-D"
CREMAD_WAV_DIR = CREMAD_DIR / "AudioWAV"
METADATA_PATH = DATA_DIR / "metadata.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
SPLITS_PATH = REPORTS_DIR / "splits.csv"

RAVDESS_URL = "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
RAVDESS_MD5 = "bc696df654c87fed845eb13823edef8a"
CREMAD_REPO_URL = "https://github.com/CheyneyComputerScience/CREMA-D.git"

RANDOM_SEED = 42
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]

RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
}
RAVDESS_DROPPED_EMOTIONS = {"02", "08"}

CREMAD_EMOTION_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def md5_checksum(path: Path) -> str:
    """Compute MD5 hex digest of a file in streaming chunks."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _print_ravdess_manual_steps() -> None:
    print(
        "\nManual fallback for RAVDESS:\n"
        "1. Open https://zenodo.org/records/1188976 in your browser.\n"
        "2. Scroll to 'Files' and click Download next to Audio_Speech_Actors_01-24.zip.\n"
        f"3. Save the zip to: {RAVDESS_ZIP}\n"
        f"4. Extract it into: {RAVDESS_DIR}\n"
        "5. Re-run: .\\.venv\\Scripts\\python.exe -m src.data\n"
    )


def _print_cremad_manual_steps() -> None:
    print(
        "\nManual fallback for CREMA-D:\n"
        "1. Open https://github.com/CheyneyComputerScience/CREMA-D in your browser.\n"
        "2. Make sure Git LFS is installed, then run these commands in PowerShell:\n"
        f"   $env:GIT_LFS_SKIP_SMUDGE='1'; git clone --depth 1 --sparse {CREMAD_REPO_URL} \"{CREMAD_DIR}\"\n"
        f"   git -C \"{CREMAD_DIR}\" sparse-checkout set AudioWAV\n"
        f"   git -C \"{CREMAD_DIR}\" lfs pull --include=\"AudioWAV/*\"\n"
        "3. Re-run: .\\.venv\\Scripts\\python.exe -m src.data\n"
    )


def download_ravdess() -> None:
    """Download and extract RAVDESS speech-only audio archive if missing."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing_wavs = list(RAVDESS_DIR.rglob("*.wav")) if RAVDESS_DIR.exists() else []
    if len(existing_wavs) >= 1440:
        print(f"RAVDESS already present ({len(existing_wavs)} .wav files).")
        return

    need_download = True
    if RAVDESS_ZIP.exists():
        print(f"Checking existing zip checksum: {RAVDESS_ZIP.name} ...")
        if md5_checksum(RAVDESS_ZIP) == RAVDESS_MD5:
            need_download = False
            print("Checksum matches.")
        else:
            print("Existing zip checksum mismatch; re-downloading.")

    if need_download:
        print("Downloading RAVDESS Audio_Speech_Actors_01-24.zip (~199 MB)...")
        tmp_zip = RAVDESS_ZIP.with_suffix(".zip.part")
        try:
            req = urllib.request.Request(RAVDESS_URL, headers={"User-Agent": "speech-emotion-recognition/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_zip.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                next_report = 25 * 1024 * 1024
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total and downloaded >= next_report:
                        pct = downloaded * 100.0 / total
                        print(f"  Downloaded {downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.0f}%)")
                        next_report += 25 * 1024 * 1024
            tmp_zip.replace(RAVDESS_ZIP)
        except Exception as exc:
            print(f"ERROR downloading RAVDESS: {exc}")
            _print_ravdess_manual_steps()
            raise SystemExit(1)

        actual_md5 = md5_checksum(RAVDESS_ZIP)
        if actual_md5 != RAVDESS_MD5:
            print(f"ERROR: MD5 mismatch for {RAVDESS_ZIP} (got {actual_md5}, expected {RAVDESS_MD5}).")
            _print_ravdess_manual_steps()
            raise SystemExit(1)
        print("RAVDESS download verified (MD5 OK).")

    print(f"Extracting {RAVDESS_ZIP.name} into {RAVDESS_DIR} ...")
    RAVDESS_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAVDESS_ZIP, "r") as zf:
        zf.extractall(RAVDESS_DIR)
    extracted_wavs = list(RAVDESS_DIR.rglob("*.wav"))
    print(f"Extracted {len(extracted_wavs)} RAVDESS .wav files.")


def _is_lfs_pointer(wav_path: Path) -> bool:
    with wav_path.open("rb") as handle:
        header = handle.read(32)
    return header.startswith(b"version https://git-lfs")


def _run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, check=True, env=env)


def download_cremad() -> None:
    """Clone CREMA-D AudioWAV folder only via sparse checkout and Git LFS."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing_wavs = list(CREMAD_WAV_DIR.glob("*.wav")) if CREMAD_WAV_DIR.exists() else []
    if existing_wavs and not _is_lfs_pointer(existing_wavs[0]):
        print(f"CREMA-D AudioWAV already present ({len(existing_wavs)} .wav files).")
        return

    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"

    try:
        if not (CREMAD_DIR / ".git").exists():
            print("Cloning CREMA-D metadata (shallow sparse checkout, AudioWAV only)...")
            _run_cmd(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--sparse",
                    CREMAD_REPO_URL,
                    str(CREMAD_DIR),
                ],
                env=env,
            )
        print("Selecting AudioWAV folder via sparse-checkout...")
        _run_cmd(["git", "-C", str(CREMAD_DIR), "sparse-checkout", "set", "AudioWAV"], env=env)
        print("Pulling AudioWAV files with Git LFS (this downloads ~600 MB of .wav audio)...")
        _run_cmd(["git", "-C", str(CREMAD_DIR), "lfs", "pull", "--include=AudioWAV/*"])
    except Exception as exc:
        print(f"ERROR downloading CREMA-D: {exc}")
        _print_cremad_manual_steps()
        raise SystemExit(1)

    wavs = list(CREMAD_WAV_DIR.glob("*.wav")) if CREMAD_WAV_DIR.exists() else []
    if not wavs or _is_lfs_pointer(wavs[0]):
        print("ERROR: CREMA-D .wav files are still Git LFS pointers or missing.")
        _print_cremad_manual_steps()
        raise SystemExit(1)
    print(f"CREMA-D AudioWAV ready ({len(wavs)} .wav files).")


def parse_ravdess_filename(wav_path: Path) -> dict[str, str] | None:
    """Parse RAVDESS filename into metadata record, returning None for dropped emotions."""
    parts = wav_path.stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Unexpected RAVDESS filename format: {wav_path.name}")

    emotion_code = parts[2]
    if emotion_code in RAVDESS_DROPPED_EMOTIONS:
        return None
    if emotion_code not in RAVDESS_EMOTION_MAP:
        raise ValueError(f"Unknown RAVDESS emotion code '{emotion_code}' in {wav_path.name}")

    actor_code = parts[6]
    return {
        "path": wav_path.relative_to(PROJECT_ROOT).as_posix(),
        "dataset": "ravdess",
        "actor_id": f"ravdess_{actor_code}",
        "emotion": RAVDESS_EMOTION_MAP[emotion_code],
    }


def parse_cremad_filename(wav_path: Path) -> dict[str, str]:
    """Parse CREMA-D filename (ActorID_Sentence_Emotion_Level.wav) into metadata record."""
    parts = wav_path.stem.split("_")
    if len(parts) != 4:
        raise ValueError(f"Unexpected CREMA-D filename format: {wav_path.name}")

    actor_code, _, emotion_code, _ = parts
    if emotion_code not in CREMAD_EMOTION_MAP:
        raise ValueError(f"Unknown CREMA-D emotion code '{emotion_code}' in {wav_path.name}")

    return {
        "path": wav_path.relative_to(PROJECT_ROOT).as_posix(),
        "dataset": "cremad",
        "actor_id": f"cremad_{actor_code}",
        "emotion": CREMAD_EMOTION_MAP[emotion_code],
    }


def build_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan downloaded WAVs, inspect audio health, and save data/metadata.csv."""
    records: list[dict[str, str]] = []
    dropped_ravdess = 0

    for wav_path in sorted(RAVDESS_DIR.rglob("*.wav")):
        parsed = parse_ravdess_filename(wav_path)
        if parsed is None:
            dropped_ravdess += 1
        else:
            records.append(parsed)

    for wav_path in sorted(CREMAD_WAV_DIR.glob("*.wav")):
        records.append(parse_cremad_filename(wav_path))

    print(f"\nParsed filenames: {len(records)} kept clips (dropped {dropped_ravdess} RAVDESS calm/surprised clips).")
    print("Inspecting every audio file for duration, sample rate, brokenness, and silence...")

    inspected_rows: list[dict[str, object]] = []
    for rec in records:
        info = inspect_audio(PROJECT_ROOT / rec["path"])
        inspected_rows.append({**rec, **info})

    full_df = pd.DataFrame(inspected_rows)
    broken_df = full_df[~full_df["ok"]]
    usable_df = full_df[full_df["ok"]].copy()

    metadata_df = usable_df[["path", "dataset", "actor_id", "emotion"]].sort_values(
        by=["dataset", "actor_id", "path"]
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata_df.to_csv(METADATA_PATH, index=False)
    print(f"Saved {len(metadata_df)} usable rows to {METADATA_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    if not broken_df.empty:
        print(f"Excluded {len(broken_df)} broken/unreadable file(s) from metadata.csv.")

    return full_df, metadata_df


def make_splits(metadata_df: pd.DataFrame | None = None, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Split actors 70/15/15 per dataset with fixed seed and save to reports/splits.csv."""
    if metadata_df is None:
        metadata_df = pd.read_csv(METADATA_PATH)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, str]] = []

    for dataset in sorted(metadata_df["dataset"].unique()):
        actors = np.array(sorted(metadata_df.loc[metadata_df["dataset"] == dataset, "actor_id"].unique()))
        rng.shuffle(actors)

        n_total = len(actors)
        n_train = round(0.70 * n_total)
        n_val = round(0.15 * n_total)

        split_assignments = (
            [(actor, "train") for actor in actors[:n_train]]
            + [(actor, "val") for actor in actors[n_train : n_train + n_val]]
            + [(actor, "test") for actor in actors[n_train + n_val :]]
        )
        for actor_id, split in split_assignments:
            rows.append({"dataset": dataset, "actor_id": str(actor_id), "split": split})

    splits_df = pd.DataFrame(rows).sort_values(by=["dataset", "split", "actor_id"]).reset_index(drop=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(SPLITS_PATH, index=False)
    print(f"Saved speaker splits ({len(splits_df)} actors) to {SPLITS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    return splits_df


def load_dataset_with_splits(
    metadata_path: Path = METADATA_PATH,
    splits_path: Path = SPLITS_PATH,
) -> pd.DataFrame:
    """Join metadata.csv with reports/splits.csv and verify zero actor overlap."""
    metadata_df = pd.read_csv(metadata_path)
    splits_df = pd.read_csv(splits_path)

    if splits_df.groupby("actor_id")["split"].nunique().max() != 1:
        raise ValueError("Invalid splits.csv: at least one actor appears in multiple splits.")

    merged = metadata_df.merge(splits_df, on=["dataset", "actor_id"], how="left", validate="many_to_one")
    if merged["split"].isna().any():
        missing = merged.loc[merged["split"].isna(), "actor_id"].unique().tolist()
        raise ValueError(f"Actors missing from splits.csv: {missing}")

    return merged


def print_split_summary(merged_df: pd.DataFrame) -> None:
    """Print actor and clip counts per split and dataset."""
    print("\n=== Actor Counts per Dataset and Split ===")
    actor_table = (
        merged_df.drop_duplicates(subset=["dataset", "actor_id"])
        .pivot_table(index="dataset", columns="split", values="actor_id", aggfunc="count", fill_value=0)
    )
    actor_table = actor_table[["train", "val", "test"]]
    actor_table["Total"] = actor_table.sum(axis=1)
    print(actor_table.to_string())

    print("\n=== Clip Counts per Dataset and Split ===")
    clip_table = merged_df.pivot_table(index="dataset", columns="split", values="path", aggfunc="count", fill_value=0)
    clip_table = clip_table[["train", "val", "test"]]
    clip_table["Total"] = clip_table.sum(axis=1)
    print(clip_table.to_string())

    print("\n=== Clip Counts per Emotion and Split ===")
    emo_table = merged_df.pivot_table(index="emotion", columns="split", values="path", aggfunc="count", fill_value=0)
    emo_table = emo_table.reindex(EMOTIONS)[["train", "val", "test"]]
    emo_table["Total"] = emo_table.sum(axis=1)
    print(emo_table.to_string())


def save_plots(usable_df: pd.DataFrame) -> None:
    """Save emotion distribution and clip duration plots to reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    counts = (
        usable_df.pivot_table(
            index="emotion",
            columns="dataset",
            values="path",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(EMOTIONS)
    )

    x = np.arange(len(EMOTIONS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    bars_r = ax.bar(x - width / 2, counts.get("ravdess", 0), width, label="RAVDESS", color="#4C78A8")
    bars_c = ax.bar(x + width / 2, counts.get("cremad", 0), width, label="CREMA-D", color="#F58518")
    ax.bar_label(bars_r, padding=3, fontsize=9)
    ax.bar_label(bars_c, padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([e.capitalize() for e in EMOTIONS])
    ax.set_ylabel("Number of clips")
    ax.set_title("Clip Counts per Emotion and Dataset")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    counts_path = REPORTS_DIR / "emotion_counts.png"
    fig.savefig(counts_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for dataset, label, color in [("ravdess", "RAVDESS", "#4C78A8"), ("cremad", "CREMA-D", "#F58518")]:
        durations = usable_df.loc[usable_df["dataset"] == dataset, "duration_sec"]
        ax.hist(durations, bins=40, alpha=0.55, label=f"{label} (median {durations.median():.2f}s)", color=color)
        ax.axvline(durations.median(), color=color, linestyle="--", linewidth=1.5)
    ax.set_xlabel("Clip duration (seconds)")
    ax.set_ylabel("Number of clips")
    ax.set_title("Clip Duration Distribution by Dataset")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    dur_path = REPORTS_DIR / "clip_durations.png"
    fig.savefig(dur_path, dpi=150)
    plt.close(fig)

    print(f"Saved plots: {counts_path.relative_to(PROJECT_ROOT).as_posix()}, {dur_path.relative_to(PROJECT_ROOT).as_posix()}")


def save_emotion_spectrograms(metadata_df: pd.DataFrame) -> list[Path]:
    """Save one normalized log-mel spectrogram PNG per emotion to reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for emotion in EMOTIONS:
        candidates = metadata_df[metadata_df["emotion"] == emotion]
        chosen_row = None
        for _, row in candidates.iterrows():
            info = inspect_audio(PROJECT_ROOT / row["path"])
            if info["ok"] and not info["is_silent"]:
                chosen_row = row
                break
        if chosen_row is None:
            raise RuntimeError(f"No non-silent clip found for emotion: {emotion}")

        clip_path = PROJECT_ROOT / chosen_row["path"]
        audio = load_audio(clip_path)
        spec = log_mel(audio)

        fig, ax = plt.subplots(figsize=(8, 4))
        img = ax.imshow(
            spec,
            origin="lower",
            aspect="auto",
            extent=[0.0, CLIP_DURATION_SEC, 0, N_MELS],
            cmap="magma",
        )
        fig.colorbar(img, ax=ax, label="Normalized log-mel (z-score)")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Mel band")
        ax.set_title(f"{emotion.capitalize()} — {chosen_row['dataset']} ({clip_path.name})")
        fig.tight_layout()

        out_path = REPORTS_DIR / f"spectrogram_{emotion}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_paths.append(out_path)

    rel_paths = [p.relative_to(PROJECT_ROOT).as_posix() for p in saved_paths]
    print(f"Saved {len(saved_paths)} emotion spectrograms: {', '.join(rel_paths)}")
    return saved_paths


def print_report(full_df: pd.DataFrame) -> None:
    """Print dataset counts, speaker counts, clip length stats, and broken/silent files."""
    usable_df = full_df[full_df["ok"]]
    broken_df = full_df[~full_df["ok"]]
    silent_df = usable_df[usable_df["is_silent"]]

    print("\n=== Counts per Emotion and Dataset ===")
    counts = pd.crosstab(usable_df["emotion"], usable_df["dataset"], margins=True)
    order = [e for e in EMOTIONS if e in counts.index] + ["All"]
    print(counts.reindex(order).to_string())

    print("\n=== Unique Speakers (actor_id) per Dataset ===")
    for dataset, group in usable_df.groupby("dataset"):
        print(f"  {dataset}: {group['actor_id'].nunique()} actors, {len(group)} clips")

    print("\n=== Sample Rates Found ===")
    for sr, cnt in usable_df["sample_rate"].value_counts().sort_index().items():
        print(f"  {int(sr)} Hz: {cnt} clips")

    print("\n=== Clip Lengths (seconds) ===")
    for label, subset in [("overall", usable_df)] + list(usable_df.groupby("dataset")):
        d = subset["duration_sec"]
        print(
            f"  {label:8s}: n={len(d):4d}, min={d.min():.3f}s, "
            f"p50={d.median():.3f}s, mean={d.mean():.3f}s, "
            f"p95={d.quantile(0.95):.3f}s, max={d.max():.3f}s"
        )

    print(f"\n=== Broken Files ({len(broken_df)}) ===")
    if broken_df.empty:
        print("  None")
    else:
        for _, row in broken_df.iterrows():
            print(f"  {row['path']} -> {row['error']}")

    print(f"\n=== Silent / Near-Silent Files ({len(silent_df)}) ===")
    if silent_df.empty:
        print("  None")
    else:
        for _, row in silent_df.iterrows():
            print(
                f"  {row['path']} -> dur={row['duration_sec']:.3f}s, "
                f"max_abs={row['max_abs']:.6e}, rms={row['rms']:.6e}"
            )


def main(argv: list[str] | None = None) -> int:
    """Run full data pipeline or generate splits and spectrograms from existing metadata."""
    parser = argparse.ArgumentParser(description="Prepare datasets, speaker splits, and exploratory plots.")
    parser.add_argument(
        "--make-splits",
        action="store_true",
        help="Generate reports/splits.csv and emotion spectrograms from existing data/metadata.csv.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download datasets and build data/metadata.csv without overwriting reports/splits.csv.",
    )
    args = parser.parse_args(argv)

    if args.prepare_only:
        download_ravdess()
        download_cremad()
        build_metadata()
        return 0

    if args.make_splits:
        metadata_df = pd.read_csv(METADATA_PATH)
        make_splits(metadata_df)
        merged_df = load_dataset_with_splits()
        print_split_summary(merged_df)
        save_emotion_spectrograms(merged_df)
        return 0

    download_ravdess()
    download_cremad()
    full_df, metadata_df = build_metadata()
    usable_df = full_df[full_df["ok"]]
    print_report(full_df)
    save_plots(usable_df)
    make_splits(metadata_df)
    merged_df = load_dataset_with_splits()
    print_split_summary(merged_df)
    save_emotion_spectrograms(merged_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
