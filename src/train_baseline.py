"""Train and tune an RBF SVM baseline on MFCC + delta summary features."""

from __future__ import annotations

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.audio import load_audio, mfcc_features
from src.data import EMOTIONS, PROJECT_ROOT, RANDOM_SEED, REPORTS_DIR, load_dataset_with_splits

MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline.joblib"
RESULTS_PATH = REPORTS_DIR / "results.md"

C_GRID = [0.1, 1.0, 3.0, 10.0, 30.0]
GAMMA_GRID: list[str | float] = ["scale", 0.001, 0.005, 0.01, 0.05]


def extract_feature_matrix(df: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract 160-dim MFCC+delta summary vectors for every clip in a split."""
    total = len(df)
    features = np.empty((total, 160), dtype=np.float32)
    labels = df["emotion"].to_numpy()

    start = time.perf_counter()
    for idx, rel_path in enumerate(df["path"]):
        audio = load_audio(PROJECT_ROOT / rel_path)
        features[idx] = mfcc_features(audio)
        if (idx + 1) % 1000 == 0 or (idx + 1) == total:
            elapsed = time.perf_counter() - start
            print(f"  [{split_name}] extracted {idx + 1}/{total} clips ({elapsed:.1f}s)")

    if not np.all(np.isfinite(features)):
        raise ValueError(f"Non-finite features detected in {split_name} split.")

    return features, labels


def tune_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[Pipeline, list[dict[str, object]], dict[str, object]]:
    """Grid-search C and gamma using validation actors only (macro-F1 primary metric)."""
    results: list[dict[str, object]] = []
    best_pipe: Pipeline | None = None
    best_row: dict[str, object] | None = None
    best_score = (-1.0, -1.0)

    total_runs = len(C_GRID) * len(GAMMA_GRID)
    run_idx = 0
    for c_val in C_GRID:
        for gamma_val in GAMMA_GRID:
            run_idx += 1
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svm",
                        SVC(
                            kernel="rbf",
                            C=c_val,
                            gamma=gamma_val,
                            class_weight="balanced",
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            val_pred = pipe.predict(X_val)
            val_acc = float(accuracy_score(y_val, val_pred))
            val_f1 = float(f1_score(y_val, val_pred, average="macro"))

            row = {
                "C": c_val,
                "gamma": gamma_val,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
            }
            results.append(row)
            print(
                f"  [{run_idx:2d}/{total_runs}] C={c_val:<4} gamma={str(gamma_val):<6} -> "
                f"val_acc={val_acc:.4f}, val_macro_f1={val_f1:.4f}"
            )

            score = (val_f1, val_acc)
            if score > best_score:
                best_score = score
                best_pipe = pipe
                best_row = row

    assert best_pipe is not None and best_row is not None
    return best_pipe, results, best_row


def format_confusion_markdown(cm: np.ndarray, labels: list[str]) -> str:
    """Format confusion matrix as a Markdown table."""
    header = "| True \\ Pred | " + " | ".join(labels) + " |"
    sep = "| --- | " + " | ".join(["---:"] * len(labels)) + " |"
    rows = [header, sep]
    for label, counts in zip(labels, cm):
        rows.append(f"| **{label}** | " + " | ".join(str(int(c)) for c in counts) + " |")
    return "\n".join(rows)


def write_results_markdown(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    best_row: dict[str, object],
    val_acc: float,
    val_f1: float,
    cls_report: str,
    cm: np.ndarray,
    grid_results: list[dict[str, object]],
) -> None:
    """Write validation results to reports/results.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    top5 = sorted(grid_results, key=lambda r: (r["val_macro_f1"], r["val_accuracy"]), reverse=True)[:5]

    lines = [
        "# Model Results",
        "",
        "## Baseline: MFCC + Delta Summary Features + RBF SVM",
        "",
        "- **Features:** 40 MFCCs + 40 first-order deltas (mean and std over time = 160 features)",
        "- **Classifier:** `StandardScaler` + `SVC(kernel='rbf', class_weight='balanced', random_state=42)`",
        f"- **Train split:** {len(train_df)} clips across {train_df['actor_id'].nunique()} actors",
        f"- **Validation split:** {len(val_df)} clips across {val_df['actor_id'].nunique()} actors",
        "- **Test split:** Untouched",
        f"- **Best hyperparameters (chosen on validation actors):** `C={best_row['C']}`, `gamma={best_row['gamma']}`",
        f"- **Validation Accuracy:** `{val_acc:.4f}` ({val_acc * 100:.2f}%)",
        f"- **Validation Macro-F1:** `{val_f1:.4f}`",
        "",
        "### Top 5 Validation Grid Configurations",
        "",
        "| C | gamma | Validation Accuracy | Validation Macro-F1 |",
        "| ---: | --- | ---: | ---: |",
    ]
    for r in top5:
        lines.append(f"| {r['C']} | `{r['gamma']}` | {r['val_accuracy']:.4f} | {r['val_macro_f1']:.4f} |")

    lines.extend(
        [
            "",
            "### Validation Per-Class Metrics",
            "",
            "```text",
            cls_report.rstrip(),
            "```",
            "",
            "### Validation Confusion Matrix",
            "",
            format_confusion_markdown(cm, EMOTIONS),
            "",
        ]
    )
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """Train baseline SVM, tune on validation set only, and save model and report."""
    df = load_dataset_with_splits()
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    assert "test" not in set(train_df["split"]) | set(val_df["split"])
    assert set(train_df["actor_id"]).isdisjoint(set(val_df["actor_id"]))

    print(
        f"Loaded train ({len(train_df)} clips, {train_df['actor_id'].nunique()} actors) "
        f"and val ({len(val_df)} clips, {val_df['actor_id'].nunique()} actors). Test split untouched."
    )

    print("\nExtracting 160 MFCC + delta features...")
    X_train, y_train = extract_feature_matrix(train_df, "train")
    X_val, y_val = extract_feature_matrix(val_df, "val")

    print("\nTuning RBF SVM (C, gamma) on validation actors only...")
    best_pipe, grid_results, best_row = tune_svm(X_train, y_train, X_val, y_val)

    val_pred = best_pipe.predict(X_val)
    val_acc = float(accuracy_score(y_val, val_pred))
    val_f1 = float(f1_score(y_val, val_pred, average="macro"))
    cls_report = classification_report(y_val, val_pred, labels=EMOTIONS, digits=4)
    cm = confusion_matrix(y_val, val_pred, labels=EMOTIONS)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, BASELINE_MODEL_PATH)
    write_results_markdown(train_df, val_df, best_row, val_acc, val_f1, cls_report, cm, grid_results)

    print("\n=== Best Baseline Validation Results ===")
    print(f"Best params     : C={best_row['C']}, gamma={best_row['gamma']}")
    print(f"Val Accuracy    : {val_acc:.4f} ({val_acc * 100:.2f}%)")
    print(f"Val Macro-F1    : {val_f1:.4f}")
    print("\nPer-class report:")
    print(cls_report)
    print("Confusion matrix (rows=true, cols=pred):")
    cm_df = pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS)
    print(cm_df.to_string())
    print(f"\nSaved model to: {BASELINE_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Saved report to: {RESULTS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
