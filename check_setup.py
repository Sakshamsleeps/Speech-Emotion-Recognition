"""Verify Python version and installed project libraries."""

import importlib
from importlib import metadata
import sys

PACKAGES = [
    ("librosa", "librosa"),
    ("soundfile", "soundfile"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("torch", "torch"),
    ("onnxruntime", "onnxruntime"),
    ("streamlit", "streamlit"),
    ("pytest", "pytest"),
]


def main() -> int:
    """Import every required library and print its version."""
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    failed = False
    for import_name, dist_name in PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", None) or metadata.version(dist_name)
            print(f"{dist_name}: {version}")
        except Exception as exc:
            print(f"{dist_name}: FAILED ({exc})")
            failed = True

    if failed:
        return 1

    print("All libraries imported successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
