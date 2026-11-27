# IKD Pre-Thesis: Indonesian Sentiment Analysis & Modeling Pipeline

This repository contains the pre-thesis research on sentiment analysis for the **Identitas Kependudukan Digital (IKD)** mobile application ([`gov.dukcapil.mobile_id`](https://play.google.com/store/apps/details?id=gov.dukcapil.mobile_id)) on Google Play Store.

The objective of this phase is to establish a reproducible, leakage-free NLP pipeline, evaluate preprocessing ablation techniques on informal Indonesian text, and benchmark classical machine learning (**TF-IDF + Linear SVM**) against deep learning sequence models (**Unidirectional LSTM & BiLSTM** with Global Pooling) optimized via Bayesian hyperparameter tuning (**Optuna**).

---

## 📌 Project Overview

* **Domain:** Indonesian Natural Language Processing (NLP) / Sentiment Analysis
* **Data Source:** Google Play Store user reviews for the official IKD application (`34,902` cleaned reviews)
* **Classification Task:** Binary Sentiment Classification
  * `0`: Negative (Ratings 1–2)
  * `1`: Positive (Ratings 4–5)
  * *(Ambiguous neutral reviews with rating 3 are excluded)*
* **Data Splitting Strategy:** Stratified `64%` Train (`22,336`) / `16%` Validation (`5,585`) / `20%` Blind Test (`6,981`)
* **Models Evaluated:**
  * **Classical Baseline:** TF-IDF Vectorizer + Support Vector Machine (`LinearSVC` / `SVC`)
  * **Deep Learning:** PyTorch `SentimentLSTM` (Embedding + LSTM/BiLSTM + Masked Mean & Max Pooling)
* **Optimization & Artifact Storage:** Optuna (TPE Sampler + MedianPruner with SQLite backends) synced with **Hugging Face Hub** (`vel740/ikd-app-reviews-id`)

---

## 📂 Repository Structure

```text
├── 01_data_gathering.ipynb       # Scrapes reviews via google-play-scraper & syncs raw data
├── 02_data_cleaning.ipynb        # Cleans noise, filters rating 3, and assigns binary labels
├── 03_data_preprocessing.ipynb   # Slang normalization, cleaning, and stopword ablation variants
├── 04_baseline_model.ipynb       # TF-IDF + SVC baseline & preprocessing ablation analysis
├── 05_tune_baseline.ipynb        # Bayesian hyperparameter optimization for TF-IDF + SVM
├── 06_lstm_model.ipynb           # PyTorch LSTM/BiLSTM ablation, threshold tuning & Optuna optimization
├── download_models.py            # Pulls trained model artifacts from Hugging Face Hub
├── Resource/
│   └── colloquial-indonesian-lexicon.csv  # Informal Indonesian dictionary for slang normalization
├── Result/
│   ├── review_ikd_raw.csv                 # Raw scraped reviews (ignored in Git; synced via Cloud)
│   ├── ulasan_ikd_clean.csv               # Filtered & binary-labeled reviews
│   ├── ulasan_ikd_preprocessed.csv        # Preprocessed dataset with ablation text columns
│   ├── learning_curve_*.png               # Training & validation convergence plots
│   ├── optuna/
│   │   └── lstm_tuning.sqlite3            # Synced Optuna study database for LSTM/BiLSTM
│   └── models/
│       ├── lstm_vocab.json                # Training-only vocabulary (5,279 tokens) & max_len (38)
│       ├── best_lstm_summary.json         # Best model metadata, validation metrics & test benchmark
│       └── best_*.pt                      # Saved PyTorch model checkpoints (ignored in Git)
├── svm_tuning.sqlite3            # Optuna study database for Linear SVM
├── lstm_tuning.sqlite3           # Local Optuna study database for LSTM/BiLSTM
├── pyproject.toml                # uv project configuration (with PyTorch CUDA 12.8 index)
├── uv.lock                       # Locked dependency tree for deterministic reproducibility
├── .env.example                  # Environment variable template for Hugging Face Hub
├── .gitignore                    # Git ignore rules for datasets, checkpoints, and local secrets
└── .python-version               # Pinned Python version (3.12)
```

---

## 🔬 Pipeline & Experimental Flow

1. **`01_data_gathering.ipynb` (Data Collection):**
   * Scrapes complete user reviews using `google-play-scraper`.
   * Persists raw data locally to Result/review_ikd_raw.csv and syncs to cloud storage.

2. **`02_data_cleaning.ipynb` (Data Cleaning & Labeling):**
   * Discards ambiguous/neutral reviews (Rating 3).
   * Maps ratings 1–2 to negative (`0`) and ratings 4–5 to positive (`1`).
   * Eliminates empty entries and duplicates, outputting `ulasan_ikd_clean.csv`.

3. **`03_data_preprocessing.ipynb` (Preprocessing & Stopword Ablation Setup):**
   * Normalizes informal Indonesian slang using `colloquial-indonesian-lexicon.csv`.
   * Strips emojis, URLs, mentions, and non-alphanumeric noise.
   * Produces `ulasan_ikd_preprocessed.csv` (34,902 rows) with three feature variants:
      * `text_baseline`: Cleaned & normalized text without stopword removal.
      * `text_standard`: Standard Indonesian stopword removal via PySastrawi.
      * `text_custom`: Domain-adapted stopword removal preserving negation cues.

4. **`04_baseline_model.ipynb` (Baseline Evaluation & Preprocessing Ablation):**
   * Evaluates all three preprocessing variants using default TF-IDF + Linear/RBF SVC.
   * **Key Finding**: `text_baseline` (retaining stopwords) achieved the highest Macro F1-Score (`~0.9237`), confirming that TF-IDF sublinear weighting suppresses high-frequency noise without destroying critical negation context in short app reviews.

5. **`05_tune_baseline.ipynb` (Hyperparameter Tuning):**
   * Splits data into Stratified Train (64%), Validation (16%), and Blind Test (20%).
   * Uses Optuna with TPE sampler to search over TF-IDF parameters (`ngram_range`, `min_df`, `max_df`) and SVM hyperparameters (`C`, `kernel`, `gamma`).
   * **Final Test Evaluation (Blind Test Set):**
     * **Macro F1:** ~0.9306
     * **Accuracy:** ~93.37%

6. **`06_lstm_model.ipynb` (Deep Learning Sequence Modeling & Ablation):**
   - Constructs a leak-free vocabulary (`min_freq=2`, `5,279` tokens) and P95 sequence length (`38` tokens) strictly from `X_train`.
   - Evaluates a custom PyTorch `SentimentLSTM` architecture (Embedding + SpatialDropout1D + LSTM/BiLSTM + Masked Mean & Max Pooling) across progressive ablation stages and Optuna Bayesian tuning (`15` trials with `MedianPruner`).
   - **Final Test Evaluation Summary (Blind Test Set — 6,981 reviews):**
     - **Unidirectional LSTM (Baseline):** Macro F1 = `0.9273` | Accuracy = `93.04%`
     - **BiLSTM + Dual Pooling (Best Test Generalization):** Macro F1 = `0.9310` | Accuracy = `93.40%`
     - **BiLSTM + Threshold Tuning:** Macro F1 = `0.9308` | Accuracy = `93.37%` *(Threshold = `0.485`)*
     - **BiLSTM + Class Weight & Threshold Tuning:** Macro F1 = `0.9281` | Accuracy = `93.11%` *(Threshold = `0.510`)*
     - **Optuna-Tuned UniLSTM (Selected via Val F1 `0.9255`):** Macro F1 = `0.9279` | Accuracy = `93.11%` *(Threshold = `0.510`)*
     - **Key Takeaway:** `BiLSTM + Dual Pooling` (`0.9310` Macro F1) marginally outperforms `Tuned Linear SVM` (`0.9306` Macro F1) by `+0.0004`, whereas the larger Optuna-selected model (`0.9279`) overfits slightly on short reviews (`P95 = 38` tokens) trained without pretrained embeddings.
---

## 🛠️ Environment Setup & Getting Started

This project uses [`uv`](https://github.com/astral-sh/uv) for fast, deterministic Python environment and dependency management, pre-configured with the **PyTorch CUDA 12.8 (`cu128`)** index for NVIDIA GPU acceleration (supporting architectures up to Blackwell `sm_120`).

### Prerequisites

Ensure you have `uv` installed on your machine:
```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd IKD-PreThesis
   ```

2. Synchronize dependencies:
   ```bash
   uv sync
   ```
   `uv` will automatically provision Python `3.12` and install all packages (including `torch+cu128`) into `.venv/`.

### Configuration (`.env`)

For notebooks interacting with cloud storage (`01_data_gathering.ipynb`, `02_data_cleaning.ipynb`, etc.), create a `.env` file in the root directory:

```env
HF_REPO_ID="vel740/ikd-app-reviews-id"
HF_TOKEN=""
```

---

---

## 📦 Downloading Pretrained Artifacts (Hugging Face)

Because large `.pt` model checkpoints are excluded from Git tracking, you can pull the trained model weights (`best_*.pt`), vocabulary (`lstm_vocab.json`), and evaluation summary (`best_lstm_summary.json`) directly from Hugging Face Hub (`vel740/ikd-app-reviews-id`) into `Result/models/`:

```bash
uv run python download_models.py
```


## 🚀 Running the Notebooks

### Option 1: In VS Code / Cursor / PyCharm
Open any `.ipynb` file and select the virtual environment kernel:
```text
.venv/bin/python (macOS/Linux)
.venv\Scripts\python.exe (Windows)
```

### Option 2: Using JupyterLab via CLI
```bash
uv run jupyter lab
```
or
```bash
uvx --with jupyter jupyter lab
```

### Option 3: Inspecting Optuna Tuning Studies
To launch the Optuna Dashboard and visualize tuning trials:
```bash
# Classical SVM tuning study
uv run optuna-dashboard sqlite:///svm_tuning.sqlite3

# BiLSTM tuning study
uv run optuna-dashboard sqlite:///lstm_tuning.sqlite3
```
or
```bash
# Classical SVM tuning study
uvx optuna-dashboard sqlite:///svm_tuning.sqlite3

# BiLSTM tuning study
uvx optuna-dashboard sqlite:///lstm_tuning.sqlite3
```