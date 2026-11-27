import json
import os
import re
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()

REPO_ID = "vel740/ikd-app-reviews-id"
RESULT_DIR = Path("Result")
MODEL_DIR = RESULT_DIR / "models"

ARTIFACT_FILES = [
    "best_5_Tuned_UniLSTM_Optuna_v3.pt",
    "lstm_vocab.json",
    "best_lstm_summary.json",
]


class UniLSTMClassifier(nn.Module):
    """
    CATATAN: Pastikan nama atribut layer (embedding, lstm, fc/classifier)
    dan metode pooling sama persis dengan definisi di Notebook 06
    agar tidak terjadi error key mismatch saat load_state_dict().
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 192,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Sesuaikan input linear layer jika menggunakan concat(mean_pool, max_pool) -> hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1).float()
        embedded = self.embed_dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embedded)

        # Mean + Max Pooling dengan masking token <PAD>
        sum_pooled = (lstm_out * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1e-9)
        mean_pooled = sum_pooled / lengths

        masked_max = lstm_out.masked_fill(mask == 0, -1e9)
        max_pooled, _ = masked_max.max(dim=1)

        features = torch.cat([mean_pooled, max_pooled], dim=1)
        return self.classifier(features).squeeze(-1)


def ensure_artifacts() -> dict[str, Path]:
    """Mengunduh bobot model, vocab, dan summary dari Hugging Face jika belum ada di lokal."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN")
    local_paths = {}

    for fname in ARTIFACT_FILES:
        target_path = MODEL_DIR / fname
        if not target_path.exists():
            hf_hub_download(
                repo_id=REPO_ID,
                filename=f"models/{fname}",
                repo_type="dataset",
                local_dir=str(RESULT_DIR),
                token=token,
            )
        local_paths[fname] = target_path

    return local_paths


def clean_text(text: str) -> str:
    """
    SESUAIKAN DENGAN NOTEBOOK PREPROCESSING:
    Tambahkan normalisasi colloquial-indonesian-lexicon.csv / stopword / stemming
    yang digunakan saat membuat ulasan_ikd_preprocessed.csv.
    """
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int) -> torch.Tensor:
    pad_idx = vocab.get("<PAD>", 0)
    unk_idx = vocab.get("<UNK>", 1)

    encoded_batch = []
    for raw_text in texts:
        tokens = clean_text(raw_text).split()
        ids = [vocab.get(tok, unk_idx) for tok in tokens[:max_len]]
        if len(ids) < max_len:
            ids += [pad_idx] * (max_len - len(ids))
        encoded_batch.append(ids)

    return torch.tensor(encoded_batch, dtype=torch.long)


class IKDUniLSTMPredictor:
    def __init__(self, device: str | None = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        paths = ensure_artifacts()

        with open(paths["lstm_vocab.json"], "r", encoding="utf-8") as f:
            self.vocab = json.load(f)

        with open(paths["best_lstm_summary.json"], "r", encoding="utf-8") as f:
            self.summary = json.load(f)

        params = self.summary.get("hyperparameters", self.summary)
        self.max_len = int(params.get("max_len", 38))
        self.threshold = float(self.summary.get("best_threshold", 0.5))

        self.model = UniLSTMClassifier(
            vocab_size=len(self.vocab),
            embed_dim=int(params.get("embed_dim", 256)),
            hidden_dim=int(params.get("hidden_dim", 192)),
            num_layers=int(params.get("num_layers", 2)),
            dropout=float(params.get("dropout", 0.3)),
            pad_idx=self.vocab.get("<PAD>", 0),
        ).to(self.device)

        state_dict = torch.load(
            paths["best_5_Tuned_UniLSTM_Optuna_v3.pt"],
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.no_grad()
    def predict(self, texts: Union[str, list[str]]) -> list[dict]:
        if isinstance(texts, str):
            texts = [texts]

        inputs = encode_texts(texts, self.vocab, self.max_len).to(self.device)
        logits = self.model(inputs)
        probs = torch.sigmoid(logits).cpu().tolist()

        if isinstance(probs, float):
            probs = [probs]

        results = []
        for text, prob in zip(texts, probs):
            pred_label = int(prob >= self.threshold)
            results.append(
                {
                    "text": text,
                    "probability": round(prob, 4),
                    "label": pred_label,
                    "sentiment": "Positif" if pred_label == 1 else "Negatif",
                }
            )
        return results


if __name__ == "__main__":
    predictor = IKDUniLSTMPredictor()
    sample_reviews = [
        "aplikasi sangat membantu mengurus ktp digital jadi cepat",
        "sering force close dan gagal verifikasi wajah terus",
    ]
    for item in predictor.predict(sample_reviews):
        print(item)