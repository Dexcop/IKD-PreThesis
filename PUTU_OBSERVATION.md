# Date : 2026 December 06

## Observations on LSTM Modeling & Comparison Against SVM (`06_lstm_model.ipynb` & `07_model_comparison.ipynb`)

**To:** Ardelle & Revel  
**From:** Putu  
**Subject:** Review of LSTM Setup, Preprocessing Fairness, and SVM vs. LSTM Benchmark Results

---

Hi Ardelle & Revel,

I was reviewing `06_lstm_model.ipynb` alongside your earlier preprocessing (`03_data_preprocessing.ipynb`), SVM tuning (`05_tune_baseline.ipynb`), and comparison notebook (`07_model_comparison.ipynb`).

One thing that immediately caught my attention in the final table of `06_lstm_model.ipynb` is that the **Tuned Linear SVM** (`0.9306` Test Macro F1, `0.9337` Test Micro F1, `93.37%` Test Accuracy) performs slightly better across all three metrics than your Optuna-tuned LSTM (`5_Tuned_UniLSTM_Optuna_v3`: `0.9279` Test Macro F1, `0.9311` Test Micro F1, `93.11%` Test Accuracy).

I wanted to check whether this is a **genuine finding**, or if there is something in the model setup or data preprocessing that caused the LSTM to underperform. After going through the code and outputs, here is what I found:

---

### 1. This Is a Genuine Finding (Not a Bug or Data Leakage)

First, your data preprocessing and evaluation setup are clean and fair:
* Both SVM and LSTM use the exact same `text_baseline` column from `03_data_preprocessing.ipynb` (where stopwords are preserved so negations like `tidak` and `belum` remain intact) and the exact same 6,981-row stratified blind test split (`random_state=42`).
* There is no data leakage: the LSTM vocabulary (`min_freq=2`, 5,279 tokens) is built strictly from `X_train`, TF-IDF is fit inside the CV pipeline, and the blind test set is never touched during tuning or threshold calibration.
* Your `SentimentLSTM` architecture itself is well-constructed (`pack_padded_sequence`, `SpatialDropout1D`, masked mean + max pooling, `LayerNorm`, gradient clipping, and `ReduceLROnPlateau`).
* Most importantly, your **McNemar's test** in `07_model_comparison.ipynb` shows **`p = 0.243`** (`significant_at_0_05 = False`, with 115 vs. 97 discordant predictions). Statistically, Tuned Linear SVM and Optuna-Tuned UniLSTM perform on par with each other.

---

### 2. Why Linear SVM Matches (or Slightly Beats) LSTM Here

Scientifically, it makes a lot of sense that TF-IDF + Linear SVM holds its own against a scratch-trained LSTM on this dataset:

1. **Short, keyword-driven reviews:** The 95th percentile review length is only **38 tokens** (`MAX_LEN = 38`). For short app reviews, TF-IDF with unigrams and bigrams (`ngram_range=(1, 2)`) directly captures strong sentiment phrases (e.g., *"tidak bisa"*, *"loading lama"*) without needing to learn sequence representations from scratch.
2. **Randomly initialized embeddings & fast overfitting:** The LSTM learns its 5,279-token embedding matrix from scratch on 22,336 reviews without pretrained word vectors (e.g., fastText) or a pretrained language model (e.g., IndoBERT). Looking at the training log of `5_Tuned_UniLSTM_Optuna_v3`, validation loss bottoms out at Epoch 5 (`0.2071`) and climbs to `0.2736` by Epoch 11 while train F1 reaches `0.9684`—meaning it starts overfitting quickly.
3. **Validation vs. Test variance:** Interestingly, `2_BiLSTM_Pooling` in `06_lstm_model.ipynb` actually achieved **`0.9310` Test Macro F1** and **`0.9340` Test Accuracy** (marginally higher than Tuned Linear SVM), but it wasn't selected because you properly chose the winner using *Validation* Macro F1 (`0.9255` for `5_Tuned_UniLSTM_Optuna_v3` vs. `0.9208` for `2_BiLSTM_Pooling`) to avoid test-set selection leakage.

---

### 3. Setup Factors That Slightly Disadvantage the LSTM (Good to Note in Your Thesis)

While none of these invalidate your experiment, there are a few methodological asymmetries worth noting in your thesis discussion (or exploring if you want to push the LSTM further):

1. **Training data size (64% vs. 80%):** In `05_tune_baseline.ipynb`, Tuned Linear SVM is tuned with 5-fold CV on `X_temp` (**27,921** rows) and then **refit on all 27,921 rows**. In `06_lstm_model.ipynb`, the LSTM only trains on `X_train` (**22,336** rows) because 5,585 rows are held out for early stopping and validation. That gives SVM 25% more training data.
2. **OOV rate vs. TF-IDF bigrams:** With `min_freq=2` on `X_train`, the LSTM has a **3.70% `<UNK>` rate** on the blind test set, whereas SVM uses TF-IDF bigrams fit across the larger 27,921-row corpus.
3. **Optuna budget & early stopping metric:** Optuna v3 only ran 15 trials (7 of which were pruned, leaving 8 completed trials), and `train_and_validate` triggers checkpointing/early stopping on single-split `val_macro_f1` rather than `val_loss`.

---

### 4. Recommended Next Step: Error Analysis on Both Models

Since you asked whether there is a need to do an error analysis across both models—**yes, I think it makes a lot of sense to do it**, especially because the aggregate metrics are statistically tied (`p = 0.243`).

Looking at your McNemar breakdown in `07_model_comparison.ipynb`, the 6,981 blind test reviews already split into four natural groups:
* **Both correct:** 6,403
* **SVM right, LSTM wrong:** 115
* **LSTM right, SVM wrong:** 97
* **Both wrong:** 366

Analyzing those three error/disagreement buckets will let you explicitly show the strengths and limitations of each model rather than just reporting overall scores:

1. **SVM-only correct (115 reviews):** Check how many of these contain out-of-vocabulary (`<UNK>`) tokens for the LSTM (which has a 3.70% OOV rate) or strong standalone keywords/bigrams where TF-IDF works best.
2. **LSTM-only correct (97 reviews):** Check whether these involve contrast/mixed sentiment (e.g., *"awalnya bagus tapi sekarang error"*), negation scope, or word-order cues where bag-of-words TF-IDF gets misled by isolated keywords.
3. **Both wrong (366 reviews):** Inspecting a sample (e.g., 30–50 reviews) will help you see how much of the remaining error comes from rating-vs.-text mismatches (for example, even row 3 in `03_data_preprocessing.ipynb` has complaint text with `label = 1`), sarcasm, or ambiguous short reviews. That also explains the ~93–94% performance ceiling on this dataset.

Since `y_pred_svm` and `y_pred_optuna_lstm` are already computed in `07_model_comparison.ipynb`, exporting those three subsets and manually categorizing a sample (e.g., 30 reviews per bucket) will give you concrete examples for your Discussion chapter and thesis defense.

---

### Takeaway for Your Thesis

You do **not** need to force the LSTM to beat SVM—showing that a well-tuned TF-IDF + Linear SVM matches a scratch-trained LSTM on short Indonesian app reviews (with `p = 0.243` on McNemar's test, while training in ~1.14s vs. minutes and running faster inference) is a strong, honest, and defensible finding. Just make sure you explain *why* (short review length, lack of pretrained embeddings, and the 64% vs. 80% training data split) in your analysis chapter.

---

# Date : 2026 November 22

## Feedback on Baseline Model & Optuna Tuning (`04_baseline_model.ipynb` & `05_tune_baseline.ipynb`)

**To:** Ardelle  & Revel
**From:** Putu  
**Subject:** Code Review & Methodological Feedback on Baseline SVM & Optuna Tuning

---

Hi Ardelle,

I was reviewing your notebooks for the baseline SVM model and the Optuna hyperparameter tuning. 

In your conclusion in `05_tune_baseline.ipynb`, you noted that the default baseline scored **0.9269** while the Optuna-tuned model scored slightly lower at **0.9256**, concluding that hyperparameter tuning didn’t improve performance. 

I took a closer look at the code, and it turns out **your Optuna optimization actually worked and improved the model to ~0.9288 Macro F1**. However, a scoping bug in the final evaluation cell caused the notebook to evaluate the wrong model configuration. 

Here is what is happening and what you need to adjust:

---

### 1. The Variable Scope Bug in `05_tune_baseline.ipynb` (Cell 7)

During the final evaluation step on the test set, you properly re-initialized the SVM using `best_params`:
```python
best_svm = SVC(
    C=best_params['C'],
    kernel=best_params['kernel'],
    gamma=best_params['gamma'],
    random_state=42
)
```

However, you didn't re-initialize `tfidf` with the tuned parameters (`ngram_range`, `min_df`, `max_df`):
```python
# Here, Python silently reused the default `tfidf` from Cell 3!
X_train_val_vec = tfidf.fit_transform(X_temp)
X_test_final_vec = tfidf.transform(X_test)
```

Because `tfidf` inside your `objective()` function was a local variable, Cell 7 ended up using the global `TfidfVectorizer()` with default settings (`min_df=1`, `max_df=1.0`). In other words, you evaluated:
* **What you intended to evaluate:** Tuned TF-IDF + Tuned RBF SVM
* **What actually got evaluated:** Default TF-IDF + Tuned RBF SVM $\rightarrow$ **0.9256**

When you properly instantiate `TfidfVectorizer` with `best_params` before transforming the test data:
* **Tuned TF-IDF + Tuned RBF SVM:** $\rightarrow$ **0.9288** *(this successfully outperforms your baseline)*

---

### 2. Methodological Observations for Your Thesis

Aside from the bug fix, there are a couple of points regarding your methodology that you should address before we move on to deep learning:

1. **Comparing Linear vs. RBF Kernels:**
   In Notebook 04, your baseline was `SVC(kernel='linear')`. In Notebook 05, Optuna selected `kernel='rbf'`. Text data with TF-IDF is already high-dimensional and typically linearly separable. When you pair an RBF kernel with default TF-IDF (without the `min_df=4` filter), it easily overfits noisy features. It would be cleaner to either tune `LinearSVC` and `SVC(rbf)` separately, or report both so the comparison is apples-to-apples.

2. **Optuna Exploration in 20 Trials:**
   Looking at your tuning history in `svm_tuning.sqlite3`, Optuna only tested `linear` 6 times, and in all 6 instances it was paired with `bigram` (which yielded lower scores). The sampler prematurely converged to `rbf` and never evaluated `linear` with `unigram`. Consider increasing the trial count (e.g., 50 trials) or tuning Linear SVM explicitly.

3. **Validation Strategy:**
   Currently, Optuna optimizes on a single 16% validation split (5,585 samples). The difference between trials is tiny ($\pm 0.0005$, or just 2–3 reviews). To make your pre-thesis findings methodologically sound and defensible during examination, use **Stratified 5-Fold Cross-Validation** inside the objective function instead of a single split.

---

### Next Steps

1. In Cell 7 of `05_tune_baseline.ipynb`, rebuild the vectorizer before fitting:
   ```python
   ngram_param = (1, 1) if best_params['ngram_range'] == 'unigram' else (1, 2)
   best_tfidf = TfidfVectorizer(
       ngram_range=ngram_param,
       min_df=best_params['min_df'],
       max_df=best_params['max_df']
   )
   X_train_val_vec = best_tfidf.fit_transform(X_temp)
   X_test_final_vec = best_tfidf.transform(X_test)
   ```
2. Re-run the final test evaluation and update your Markdown commentary with the corrected results.
3. Once that is validated, let's schedule time to discuss your results and next steps.