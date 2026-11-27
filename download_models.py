import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()

REPO_ID = os.getenv("HF_REPO_ID", "vel740/ikd-app-reviews-id")
RESULT_DIR = Path("Result")


def download_models() -> None:
    # Ubah string kosong "" pada .env menjadi None agar tidak error saat akses repo publik
    token = os.getenv("HF_TOKEN") or None
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading model artifacts from '{REPO_ID}'...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns="models/*",
        local_dir=str(RESULT_DIR),
        token=token,
    )

    model_dir = RESULT_DIR / "models"
    files = sorted(p.name for p in model_dir.glob("*") if p.is_file())
    print(f"\nSaved to '{model_dir}/':")
    for fname in files:
        print(f"  - {fname}")


if __name__ == "__main__":
    download_models()