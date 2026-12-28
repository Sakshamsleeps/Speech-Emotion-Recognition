"""Train EmotionCNN on log-mel spectrograms with augmentation, class weights, and early stopping."""

from __future__ import annotations

import argparse
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.audio import augment_audio, load_audio, log_mel, spec_augment
from src.data import EMOTIONS, PROJECT_ROOT, RANDOM_SEED, REPORTS_DIR, load_dataset_with_splits
from src.model import EmotionCNN, count_parameters

MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "cnn.pt"
DEFAULT_CURVES_PATH = REPORTS_DIR / "cnn_training_curves.png"
EMOTION_TO_IDX = {label: idx for idx, label in enumerate(EMOTIONS)}


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preload_waveforms(df: pd.DataFrame, split_name: str) -> np.ndarray:
    """Load and standardize waveforms once in float16 to avoid repeated disk resampling."""
    total = len(df)
    waveforms = np.empty((total, 48000), dtype=np.float16)
    start = time.perf_counter()
    for idx, rel_path in enumerate(df["path"]):
        waveforms[idx] = load_audio(PROJECT_ROOT / rel_path).astype(np.float16)
        if (idx + 1) % 1000 == 0 or (idx + 1) == total:
            elapsed = time.perf_counter() - start
            print(f"  [{split_name}] preloaded {idx + 1}/{total} clips ({elapsed:.1f}s)")
    return waveforms


class SpectrogramDataset(Dataset):
    """Dataset returning (1, 64, 301) log-mel tensors and integer emotion labels."""

    def __init__(
        self,
        waveforms: np.ndarray,
        labels: np.ndarray,
        train: bool,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.waveforms = waveforms
        self.labels = labels
        self.train = train
        self.rng = np.random.default_rng(seed)

        self.cached_specs: np.ndarray | None = None
        if not train:
            specs = [log_mel(w.astype(np.float32)) for w in waveforms]
            self.cached_specs = np.stack(specs, axis=0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cached_specs is not None:
            spec = self.cached_specs[idx]
        else:
            audio = self.waveforms[idx].astype(np.float32)
            audio = augment_audio(audio, self.rng)
            spec = log_mel(audio)
            spec = spec_augment(spec, self.rng)

        tensor = torch.from_numpy(spec).unsqueeze(0)  # (1, 64, 301)
        target = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return tensor, target


def stratified_subset(df: pd.DataFrame, max_files: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Take a balanced subset up to max_files across emotions for smoke testing."""
    if max_files <= 0 or max_files >= len(df):
        return df.reset_index(drop=True)

    per_class = max(1, max_files // len(EMOTIONS))
    parts = []
    for emotion in EMOTIONS:
        group = df[df["emotion"] == emotion]
        n = min(len(group), per_class)
        parts.append(group.sample(n=n, random_state=seed))
    subset = pd.concat(parts, ignore_index=True)
    if len(subset) < max_files:
        remaining = df.drop(index=subset.index, errors="ignore")
        extra_n = min(len(remaining), max_files - len(subset))
        if extra_n > 0:
            subset = pd.concat([subset, remaining.sample(n=extra_n, random_state=seed)], ignore_index=True)
    return subset.head(max_files).reset_index(drop=True)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    """Run one training or evaluation epoch and return (loss, accuracy, macro_f1)."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * targets.size(0)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    avg_loss = total_loss / len(y_true)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def save_training_curves(history: list[dict[str, float]], out_path: Path) -> None:
    """Save loss and macro-F1 curves to reports/."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="Train loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], marker="o", label="Val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].set_title("CNN Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [r["train_f1"] for r in history], marker="o", label="Train macro-F1")
    axes[1].plot(epochs, [r["val_f1"] for r in history], marker="o", label="Val macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title("CNN Training & Validation Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Train EmotionCNN on train/val splits and save best checkpoint and curves."""
    parser = argparse.ArgumentParser(description="Train EmotionCNN on log-mel spectrograms.")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience on val macro-F1.")
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Optional cap on training files (and proportional val files) for quick smoke testing.",
    )
    args = parser.parse_args(argv)

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_dataset_with_splits()
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    assert "test" not in set(train_df["split"]) | set(val_df["split"])
    assert set(train_df["actor_id"]).isdisjoint(set(val_df["actor_id"]))

    if args.max_files > 0:
        train_df = stratified_subset(train_df, args.max_files, seed=RANDOM_SEED)
        val_cap = max(30, args.max_files // 4)
        val_df = stratified_subset(val_df, val_cap, seed=RANDOM_SEED)

    model = EmotionCNN(num_classes=len(EMOTIONS)).to(device)
    n_params = count_parameters(model)
    assert n_params < 2_000_000, f"Model exceeds 2M parameter cap: {n_params}"

    print(f"Device: {device} | EmotionCNN parameters: {n_params:,}")
    print(
        f"Splits: train={len(train_df)} clips ({train_df['actor_id'].nunique()} actors), "
        f"val={len(val_df)} clips ({val_df['actor_id'].nunique()} actors). Test untouched."
    )

    train_waves = preload_waveforms(train_df, "train")
    val_waves = preload_waveforms(val_df, "val")

    y_train = train_df["emotion"].map(EMOTION_TO_IDX).to_numpy(dtype=np.int64)
    y_val = val_df["emotion"].map(EMOTION_TO_IDX).to_numpy(dtype=np.int64)

    train_ds = SpectrogramDataset(train_waves, y_train, train=True, seed=RANDOM_SEED)
    val_ds = SpectrogramDataset(val_waves, y_val, train=False, seed=RANDOM_SEED)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    counts = np.bincount(y_train, minlength=len(EMOTIONS)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = counts.sum() / (len(EMOTIONS) * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(val_f1)
        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "train_f1": train_f1,
                "val_f1": val_f1,
            }
        )

        print(
            f"Epoch {epoch:2d}/{args.epochs} ({elapsed:.1f}s) | lr={lr_now:.2e} | "
            f"train_loss={train_loss:.4f} train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "emotions": EMOTIONS,
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "val_acc": best_val_acc,
                    "num_params": n_params,
                    "seed": RANDOM_SEED,
                },
                DEFAULT_MODEL_PATH,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs (best epoch={best_epoch}).")
                break

    save_training_curves(history, DEFAULT_CURVES_PATH)
    print(
        f"\nBest model (epoch {best_epoch}): val_acc={best_val_acc:.4f}, val_macro_f1={best_val_f1:.4f}"
    )
    print(f"Saved checkpoint: {DEFAULT_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved curves: {DEFAULT_CURVES_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
