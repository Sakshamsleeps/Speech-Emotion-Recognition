"""Run one-time test set evaluation for baseline SVM and CNN and save reports/results.md."""

from __future__ import annotations

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch

from src.audio import load_audio, log_mel, mfcc_features
from src.data import EMOTIONS, PROJECT_ROOT, REPORTS_DIR, load_dataset_with_splits
from src.model import EmotionCNN

MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline.joblib"
CNN_MODEL_PATH = MODELS_DIR / "cnn.pt"
RESULTS_PATH = REPORTS_DIR / "results.md"


def extract_test_inputs(test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load each test clip once and return MFCC vectors, log-mel specs, and string labels."""
    n = len(test_df)
    mfcc_mat = np.empty((n, 160), dtype=np.float32)
    mel_mat = np.empty((n, 64, 301), dtype=np.float32)
    labels = test_df["emotion"].to_numpy()

    start = time.perf_counter()
    for idx, rel_path in enumerate(test_df["path"]):
        audio = load_audio(PROJECT_ROOT / rel_path)
        mfcc_mat[idx] = mfcc_features(audio)
        mel_mat[idx] = log_mel(audio)
        if (idx + 1) % 300 == 0 or (idx + 1) == n:
            elapsed = time.perf_counter() - start
            print(f"  [test] prepared {idx + 1}/{n} clips ({elapsed:.1f}s)")

    return mfcc_mat, mel_mat, labels


def predict_cnn(mel_mat: np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, dict[str, object]]:
    """Run EmotionCNN inference on test log-mel spectrograms and return predictions + metadata."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CNN_MODEL_PATH, map_location=device)
    ckpt_emotions = list(ckpt.get("emotions", EMOTIONS))
    if ckpt_emotions != EMOTIONS:
        raise ValueError(f"Checkpoint emotion order mismatch: {ckpt_emotions} != {EMOTIONS}")

    model = EmotionCNN(num_classes=len(EMOTIONS)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(mel_mat), batch_size):
            batch = torch.from_numpy(mel_mat[start : start + batch_size]).unsqueeze(1).to(device)
            logits = model(batch)
            idx_preds = torch.argmax(logits, dim=1).cpu().numpy()
            preds.append(idx_preds)

    pred_indices = np.concatenate(preds)
    pred_labels = np.array([EMOTIONS[i] for i in pred_indices])
    meta = {
        "epoch": ckpt.get("epoch"),
        "val_acc": ckpt.get("val_acc"),
        "val_macro_f1": ckpt.get("val_macro_f1"),
        "num_params": ckpt.get("num_params"),
    }
    return pred_labels, meta


def compute_metrics(test_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute overall, per-class, confusion matrix, and per-dataset metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    report = classification_report(y_true, y_pred, labels=EMOTIONS, digits=4)
    cm = confusion_matrix(y_true, y_pred, labels=EMOTIONS)

    per_dataset: list[dict[str, object]] = []
    for dataset in sorted(test_df["dataset"].unique()):
        mask = (test_df["dataset"] == dataset).to_numpy()
        ds_true = y_true[mask]
        ds_pred = y_pred[mask]
        per_dataset.append(
            {
                "dataset": dataset,
                "clips": int(mask.sum()),
                "actors": int(test_df.loc[mask, "actor_id"].nunique()),
                "accuracy": float(accuracy_score(ds_true, ds_pred)),
                "macro_f1": float(f1_score(ds_true, ds_pred, average="macro")),
            }
        )

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "report": report,
        "cm": cm,
        "per_dataset": per_dataset,
    }


def format_confusion_markdown(cm: np.ndarray, labels: list[str]) -> str:
    """Format confusion matrix as a Markdown table."""
    header = "| True \\ Pred | " + " | ".join(labels) + " |"
    sep = "| --- | " + " | ".join(["---:"] * len(labels)) + " |"
    rows = [header, sep]
    for label, counts in zip(labels, cm):
        rows.append(f"| **{label}** | " + " | ".join(str(int(c)) for c in counts) + " |")
    return "\n".join(rows)


def top_confusions(cm: np.ndarray, labels: list[str], top_k: int = 5) -> list[tuple[str, str, int]]:
    """Return top off-diagonal (true, predicted, count) confusion pairs."""
    pairs: list[tuple[str, str, int]] = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append((true_label, pred_label, int(cm[i, j])))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:top_k]


def update_results_markdown(
    test_df: pd.DataFrame,
    baseline_metrics: dict[str, object],
    cnn_metrics: dict[str, object],
    cnn_meta: dict[str, object],
) -> None:
    """Preserve validation baseline section and write/replace the Final Test Evaluation section."""
    existing = RESULTS_PATH.read_text(encoding="utf-8") if RESULTS_PATH.exists() else "# Model Results\n"
    marker = "\n## Final Test Set Evaluation"
    prefix = existing.split(marker)[0].rstrip()

    cnn_top = top_confusions(cnn_metrics["cm"], EMOTIONS, top_k=5)
    base_top = top_confusions(baseline_metrics["cm"], EMOTIONS, top_k=5)

    lines = [
        prefix,
        "",
        "## Final Test Set Evaluation (Run Once on Held-Out Test Actors)",
        "",
        f"- **Test split:** {len(test_df)} clips across {test_df['actor_id'].nunique()} unseen actors "
        f"(CREMA-D: {(test_df['dataset'] == 'cremad').sum()} clips / "
        f"{test_df.loc[test_df['dataset'] == 'cremad', 'actor_id'].nunique()} actors, "
        f"RAVDESS: {(test_df['dataset'] == 'ravdess').sum()} clips / "
        f"{test_df.loc[test_df['dataset'] == 'ravdess', 'actor_id'].nunique()} actors)",
        f"- **CNN checkpoint:** `models/cnn.pt` (best epoch `{cnn_meta['epoch']}`, "
        f"val accuracy `{cnn_meta['val_acc']:.4f}`, val macro-F1 `{cnn_meta['val_macro_f1']:.4f}`, "
        f"parameters `{cnn_meta['num_params']:,}`)",
        "",
        "### Overall Test Comparison",
        "",
        "| Model | Test Accuracy | Test Macro-F1 |",
        "| --- | ---: | ---: |",
        f"| Baseline (MFCC+Delta RBF SVM) | {baseline_metrics['accuracy']:.4f} ({baseline_metrics['accuracy'] * 100:.2f}%) | {baseline_metrics['macro_f1']:.4f} |",
        f"| EmotionCNN (4-Block Log-Mel CNN) | {cnn_metrics['accuracy']:.4f} ({cnn_metrics['accuracy'] * 100:.2f}%) | {cnn_metrics['macro_f1']:.4f} |",
        "",
        "### Test Results per Dataset",
        "",
        "| Model | Dataset | Clips | Actors | Accuracy | Macro-F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for model_name, metrics in [("Baseline SVM", baseline_metrics), ("EmotionCNN", cnn_metrics)]:
        for ds in metrics["per_dataset"]:
            lines.append(
                f"| {model_name} | {ds['dataset']} | {ds['clips']} | {ds['actors']} | "
                f"{ds['accuracy']:.4f} ({ds['accuracy'] * 100:.2f}%) | {ds['macro_f1']:.4f} |"
            )

    for title, metrics in [
        ("Baseline (MFCC+Delta RBF SVM) — Test Metrics", baseline_metrics),
        ("EmotionCNN (4-Block Log-Mel CNN) — Test Metrics", cnn_metrics),
    ]:
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "```text",
                str(metrics["report"]).rstrip(),
                "```",
                "",
                format_confusion_markdown(metrics["cm"], EMOTIONS),
            ]
        )

    lines.extend(
        [
            "",
            "### Top Observed Confusions (Test Set)",
            "",
            "- **EmotionCNN top off-diagonal pairs:** "
            + ", ".join(f"`{t} -> {p}` ({c})" for t, p, c in cnn_top),
            "- **Baseline SVM top off-diagonal pairs:** "
            + ", ".join(f"`{t} -> {p}` ({c})" for t, p, c in base_top),
            "",
        ]
    )

    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """Evaluate baseline and CNN once on test actors and write reports/results.md."""
    df = load_dataset_with_splits()
    train_actors = set(df.loc[df["split"] == "train", "actor_id"])
    val_actors = set(df.loc[df["split"] == "val", "actor_id"])
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_actors = set(test_df["actor_id"])

    assert test_actors.isdisjoint(train_actors), "Actor leakage between test and train!"
    assert test_actors.isdisjoint(val_actors), "Actor leakage between test and val!"

    print(
        f"Evaluating once on held-out test set: {len(test_df)} clips across {len(test_actors)} unseen actors."
    )
    X_test_mfcc, X_test_mel, y_true = extract_test_inputs(test_df)

    baseline_pipe = joblib.load(BASELINE_MODEL_PATH)
    baseline_pred = baseline_pipe.predict(X_test_mfcc)
    baseline_metrics = compute_metrics(test_df, y_true, baseline_pred)

    cnn_pred, cnn_meta = predict_cnn(X_test_mel)
    cnn_metrics = compute_metrics(test_df, y_true, cnn_pred)

    update_results_markdown(test_df, baseline_metrics, cnn_metrics, cnn_meta)

    for name, m in [("Baseline SVM", baseline_metrics), ("EmotionCNN", cnn_metrics)]:
        print(f"\n=== {name} (Test) ===")
        print(f"Accuracy : {m['accuracy']:.4f} ({m['accuracy'] * 100:.2f}%)")
        print(f"Macro-F1 : {m['macro_f1']:.4f}")
        for ds in m["per_dataset"]:
            print(
                f"  {ds['dataset']:7s}: n={ds['clips']:4d} ({ds['actors']:2d} actors) | "
                f"acc={ds['accuracy']:.4f}, macro_f1={ds['macro_f1']:.4f}"
            )
        print("\nPer-class report:")
        print(m["report"])
        print("Confusion matrix (rows=true, cols=pred):")
        print(pd.DataFrame(m["cm"], index=EMOTIONS, columns=EMOTIONS).to_string())

    print(f"\nSaved full results to: {RESULTS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
