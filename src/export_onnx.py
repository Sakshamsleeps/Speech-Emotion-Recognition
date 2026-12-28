"""Export EmotionCNN to a single self-contained ONNX file and verify against PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.audio import EMOTIONS, load_audio, log_mel
from src.data import PROJECT_ROOT, RANDOM_SEED, load_dataset_with_splits
from src.model import EmotionCNN

MODELS_DIR = PROJECT_ROOT / "models"
CNN_MODEL_PATH = MODELS_DIR / "cnn.pt"
ONNX_MODEL_PATH = MODELS_DIR / "model.onnx"


def export_self_contained_onnx() -> None:
    """Export models/cnn.pt to one self-contained models/model.onnx file."""
    ckpt = torch.load(CNN_MODEL_PATH, map_location="cpu")
    model = EmotionCNN(num_classes=len(EMOTIONS))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy = torch.zeros(1, 1, 64, 301, dtype=torch.float32)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sidecar = Path(str(ONNX_MODEL_PATH) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    torch.onnx.export(
        model,
        dummy,
        str(ONNX_MODEL_PATH),
        input_names=["log_mel"],
        output_names=["logits"],
        dynamic_axes={"log_mel": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=18,
    )

    # Ensure everything is embedded inside models/model.onnx with no external .data sidecar.
    onnx_model = onnx.load(str(ONNX_MODEL_PATH), load_external_data=True)
    onnx.save_model(onnx_model, str(ONNX_MODEL_PATH), save_as_external_data=False)
    if sidecar.exists():
        sidecar.unlink()

    checked = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(checked)
    size_mb = ONNX_MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Exported self-contained ONNX model: {ONNX_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()} ({size_mb:.2f} MB)")


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def verify_against_pytorch(num_clips: int = 20) -> None:
    """Verify ONNX Runtime and PyTorch agree on 20 validation clips."""
    df = load_dataset_with_splits()
    val_df = df[df["split"] == "val"].sample(n=num_clips, random_state=RANDOM_SEED).reset_index(drop=True)

    specs = np.stack(
        [log_mel(load_audio(PROJECT_ROOT / rel_path)) for rel_path in val_df["path"]],
        axis=0,
    ).astype(np.float32)
    inputs = specs[:, np.newaxis, :, :]  # (20, 1, 64, 301)

    ckpt = torch.load(CNN_MODEL_PATH, map_location="cpu")
    model = EmotionCNN(num_classes=len(EMOTIONS))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(inputs)).numpy()
    pt_probs = _softmax_np(pt_logits)

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_logits = session.run(None, {input_name: inputs})[0]
    ort_probs = _softmax_np(ort_logits)

    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    max_prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
    pt_labels = np.argmax(pt_probs, axis=1)
    ort_labels = np.argmax(ort_probs, axis=1)
    agreements = int(np.sum(pt_labels == ort_labels))

    print(f"Verified on {num_clips} validation clips:")
    print(f"  Label agreement   : {agreements}/{num_clips}")
    print(f"  Max |logit diff|  : {max_logit_diff:.3e}")
    print(f"  Max |prob diff|   : {max_prob_diff:.3e}")

    assert agreements == num_clips, f"PyTorch vs ONNX disagreed on {num_clips - agreements} clips!"
    assert max_logit_diff < 1e-4, f"Logit difference too large: {max_logit_diff}"
    assert max_prob_diff < 1e-4, f"Probability difference too large: {max_prob_diff}"


def main() -> int:
    """Export CNN to ONNX and verify equivalence with PyTorch."""
    export_self_contained_onnx()
    verify_against_pytorch(num_clips=20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
