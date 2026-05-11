# Fraud Detection Demo with Qdrant

A simple Streamlit web app that detects suspicious financial transactions using **Qdrant** in-memory vector search and **cosine similarity**.

## What it does

- Loads a credit-card transaction dataset and stores each transaction as a vector in a Qdrant in-memory collection.
- Classifies new transactions by looking at their **k nearest neighbors** in vector space.
- Labels a transaction **SUSPICIOUS** when enough neighbors are known frauds with high similarity.

## Dataset

The app uses the **European Credit Card Fraud dataset** (MLG-ULB), a real-world benchmark for fraud detection.

### Description

- **284,807 transactions** from European cardholders in September 2013.
- Only **492 frauds** (~0.17% of all transactions) — a highly imbalanced dataset.
- Each transaction has **31 columns**:

| Column(s) | Description |
|-----------|-------------|
| `V1` – `V28` | PCA-transformed numerical features (original features hidden for confidentiality). |
| `Time` | Seconds elapsed between this transaction and the first transaction in the dataset. |
| `Amount` | Transaction amount in euros. |
| `Class` | Label: `0` = legitimate, `1` = fraud. |

Because the original features were PCA-transformed by the dataset authors, the `V` columns are anonymous and already scaled — they represent the principal components of the original feature space.

### Source

- **Kaggle**: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Zenodo**: [creditcard.csv](https://zenodo.org/records/7395559)

### How the app uses it

- By default, the app generates a **synthetic subset** (2000 transactions, 40 frauds) so it works out of the box without downloading anything.
- To use the **full real dataset**, download `creditcard.csv` from one of the sources above and place it in the project folder before running the app. The app will detect it automatically.

## Project files

| File | Description |
|------|-------------|
| `app.py` | Streamlit application |
| `requirements.txt` | Python dependencies |
| `run.bat` | **Windows double-click launcher** — opens the app in your browser automatically |
| `creditcard.csv` | Real dataset (optional — place manually); synthetic data generated if absent |

## Quick start for friends (Windows)

### 1. Install Python
Make sure **Python 3.10+** is installed and added to PATH.

### 2. Open a terminal in this folder
- Right-click inside the folder → **Open in Terminal** (or use PowerShell / Command Prompt and `cd` into the folder).

### 3. Install dependencies (one time only)
```powershell
pip install -r requirements.txt
```

### 4. Run the app

**Option A — Double-click:**  
Simply double-click `run.bat`. A console window will open and your browser should launch automatically at `http://localhost:8501`.

**Option B — Terminal:**
```powershell
python -m streamlit run app.py
```
Then open the URL shown in the terminal (usually `http://localhost:8501`).

## How the settings work

| Setting | What it controls |
|---------|----------------|
| **Neighbors (k)** | How many similar historical transactions Qdrant looks up. Small k = faster but noisier; large k = smoother but may dilute fraud signals. |
| **Suspicion score threshold** | Minimum average similarity of the fraud neighbors. Lower = more alerts and false positives; higher = only near-identical frauds trigger alerts. |
| **Fraud ratio threshold** | Minimum share of neighbors that must be fraud. Lower = any nearby fraud raises suspicion; higher = most neighbors must be fraud to alert. |

## How `app.py` works — technical overview

### Architecture

The app follows a simple pipeline:

```
CSV → DataFrame → Normalize → Qdrant (vectors) → k-NN query → Suspicion scoring → Prediction
```

- **Frontend**: Streamlit (single-page app with 4 tabs)
- **Vector database**: Qdrant in `:memory:` mode (no persistence)
- **Processing**: NumPy, Pandas, scikit-learn (PCA)

### Data pipeline

1. **Dataset loading** — `load_dataset()` reads `creditcard.csv` or generates synthetic data via `generate_synthetic()` (2000 rows, 40 frauds, 28 `V` features + `Amount` + `Time`).
2. **Feature normalization** — `normalize_transaction()` applies z-score standardization `(x - μ) / σ` to all 30 numeric features. This ensures every feature contributes equally to cosine similarity.
3. **Qdrant indexing** — `init_qdrant()` creates an in-memory collection with `COSINE` distance, then upserts every transaction as a `PointStruct` (vector + payload with `amount`, `time`, `is_fraud`).
4. **PCA projection** — A 3-component PCA is fit on the normalized matrix for the 3D visualization tab.

### Classification logic (`classify_transaction`)

When a transaction is classified:

1. Its 30 features are **normalized** using the same μ/σ computed from the full dataset.
2. Qdrant performs a **k-NN cosine similarity search** against all stored vectors.
3. The `k` nearest neighbors are inspected:
   - **Fraud ratio** = `fraud_neighbors / k` — what fraction of neighbors are known frauds.
   - **Suspicion score** = average cosine similarity of the fraud neighbors only.
4. The prediction is **SUSPICIOUS** only when **both** thresholds are met:
   - `fraud_ratio >= fraud_ratio_threshold`
   - `suspicion_score >= score_threshold`

This two-threshold design prevents false positives from distant fraud neighbors (low similarity) or isolated frauds in an otherwise legit neighborhood (low ratio).

### UI tabs

| Tab | Description |
|-----|-------------|
| **🧪 Classify Transaction** | Pick an existing dataset row by index and classify it with current settings. Shows the real label for comparison. |
| **🎲 Generate & Test** | Generate a synthetic transaction (random, forced fraud, or forced legitimate) and classify it. Shows whether the prediction was correct. |
| **📋 Dataset** | Browse the first 200 rows of the dataset and see class distribution / amount charts. |
| **🔮 Vector Space 3D** | PCA-reduced 3D scatter plot of all transactions. Red = fraud, Blue = legitimate. Useful to visually inspect whether frauds cluster together. |

### Proper usage

1. **Tune thresholds iteratively**: Start with `k=5`, `score_threshold=0.50`, `fraud_ratio_threshold=0.30`. Adjust based on results in the **Generate & Test** tab.
2. **Explore before classifying**: Use the **3D Vector Space** tab to see if frauds form visible clusters — if they don't, increase `k`.
3. **Use real data for serious use**: The synthetic dataset is simplistic. Replace `creditcard.csv` with the real [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) for meaningful results.
4. **k controls sensitivity vs. stability**: Low `k` (3-5) reacts quickly to nearby frauds but is noisy. High `k` (15-20) is more stable but may miss sparse frauds.

## Tech stack

- [Streamlit](https://streamlit.io) — UI
- [Qdrant](https://qdrant.tech) — vector database (in-memory mode)
- [NumPy](https://numpy.org) + [Pandas](https://pandas.pydata.org) — data processing

## Notes

- The app uses an **in-memory** Qdrant instance, so nothing is persisted between runs.
