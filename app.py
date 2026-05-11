"""
Fraud Detection Demo with Qdrant - Streamlit Interface
Run with:
    python -m streamlit run app.py
Or double-click run.bat (Windows)
"""

import os
import ssl
from urllib import request

os.environ["PYTHONHTTPSVERIFY"] = "0"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.decomposition import PCA
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

st.set_page_config(page_title="Fraud Detector - Qdrant Demo", layout="wide")

CSV_PATH = "creditcard.csv"
COLLECTION_NAME = "transactions_demo"

# ============================================================================
# FUNCTIONS
# ============================================================================

@st.cache_data
def load_dataset():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
    else:
        df = generate_synthetic(n=2000, n_fraud=40, seed=42)
        df.to_csv(CSV_PATH, index=False)
    if len(df) > 5000:
        fraud = df[df["Class"] == 1]
        legit = df[df["Class"] == 0].sample(5000 - len(fraud), random_state=42)
        df = pd.concat([fraud, legit]).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def generate_synthetic(n=2000, n_fraud=40, seed=42):
    rng = np.random.default_rng(seed)
    data = []
    for i in range(n):
        is_fraud = 1 if i < n_fraud else 0
        shift = 2.0 if is_fraud else 0.0
        features = rng.normal(loc=shift, scale=1.5, size=28)
        amount = rng.lognormal(mean=3.0 if is_fraud else 4.5, sigma=1.0)
        time = rng.integers(0, 172800)
        row = {"Time": int(time), **{f"V{j+1}": float(v) for j, v in enumerate(features)},
               "Amount": float(amount), "Class": int(is_fraud)}
        data.append(row)
    df = pd.DataFrame(data)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def normalize_transaction(df_row, means, stds, feature_cols):
    x = df_row[feature_cols].values.astype(np.float32)
    return ((x - means) / stds).tolist()


def init_qdrant(df):
    feature_cols = [c for c in df.columns if c.startswith("V")] + ["Amount", "Time"]
    X = df[feature_cols].values.astype(np.float32)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0
    X_norm = (X - means) / stds

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=X_norm.shape[1], distance=Distance.COSINE),
    )

    points = []
    for idx, row in df.iterrows():
        payload = {
            "id_original": int(idx),
            "amount": float(row["Amount"]),
            "time": float(row["Time"]),
            "is_fraud": int(row["Class"]),
        }
        for c in feature_cols[:5]:
            payload[c] = float(row[c])
        points.append(PointStruct(id=idx, vector=X_norm[idx].tolist(), payload=payload))

    client.upsert(collection_name=COLLECTION_NAME, points=points)

    # PCA for 3D visualization
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_norm)

    return client, means, stds, feature_cols, X_pca, pca


def classify_transaction(client, vector, k=5, score_threshold=0.50, fraud_ratio_threshold=0.3):
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=k,
        with_payload=True,
    ).points

    if not results:
        return {"suspicion_score": 0.0, "prediction": "LEGITIMATE", "fraud_ratio": 0.0, "neighbors": []}

    neighbors = []
    fraud_count = 0
    fraud_score_sum = 0.0

    for r in results:
        p = r.payload
        is_fraud = int(p.get("is_fraud", 0))
        score = float(r.score)
        if is_fraud:
            fraud_count += 1
            fraud_score_sum += score
        neighbors.append({
            "id": int(p.get("id_original", r.id)),
            "score": score,
            "amount": float(p.get("amount", 0)),
            "is_fraud": is_fraud,
        })

    fraud_ratio = fraud_count / len(results)
    suspicion_score = (fraud_score_sum / fraud_count) if fraud_count else 0.0
    prediction = "SUSPICIOUS" if (fraud_ratio >= fraud_ratio_threshold and suspicion_score >= score_threshold) else "LEGITIMATE"

    return {
        "suspicion_score": round(suspicion_score, 4),
        "prediction": prediction,
        "fraud_ratio": round(fraud_ratio, 4),
        "neighbors": neighbors,
    }


# ============================================================================
# INITIALIZE STATE
# ============================================================================

if "df" not in st.session_state:
    with st.spinner("Loading dataset..."):
        st.session_state.df = load_dataset()
        st.session_state.client, st.session_state.means, st.session_state.stds, st.session_state.feature_cols, st.session_state.X_pca, st.session_state.pca = init_qdrant(st.session_state.df)
    st.success(f"Dataset loaded: {len(st.session_state.df)} transactions ({st.session_state.df['Class'].sum()} frauds)")

df = st.session_state.df
client = st.session_state.client
means = st.session_state.means
stds = st.session_state.stds
feature_cols = st.session_state.feature_cols
X_pca = st.session_state.X_pca
pca = st.session_state.pca

# ============================================================================
# UI
# ============================================================================

st.title("🔍 Fraud Detector - Semantic Search with Qdrant")
st.markdown("This demo uses **in-memory Qdrant** + cosine similarity on transaction vectors to classify new operations as **legitimate** or **suspicious**.")

# Sidebar: metrics
st.sidebar.header("📊 Loaded Dataset")
st.sidebar.metric("Total transactions", len(df))
st.sidebar.metric("Confirmed frauds", int(df["Class"].sum()))
st.sidebar.metric("Fraud ratio", f"{df['Class'].mean()*100:.2f}%")

# Sidebar: settings
st.sidebar.header("⚙️ Settings")
k = st.sidebar.slider("Neighbors (k)", 3, 20, 5)
score_threshold = st.sidebar.slider("Suspicion score threshold", 0.0, 1.0, 0.50, 0.05)
fraud_ratio_threshold = st.sidebar.slider("Fraud ratio threshold", 0.0, 1.0, 0.30, 0.05)

with st.sidebar.expander("ℹ️ How do the parameters work?", expanded=False):
    st.markdown("""
    **Neighbors (k)**  
    Number of most similar historical transactions Qdrant searches for in vector space.
    - *Small k (3-5)*: faster, but more sensitive to noise from a single anomalous transaction.
    - *Large k (15-20)*: averages better, but may dilute fraud signals if few historical cases are nearby.

    **Suspicion score threshold**  
    Minimum average similarity that fraudulent neighbors must have for the alert to be valid.
    - *Low threshold (0.3-0.4)*: catches more cases, but with more false positives.
    - *High threshold (0.7-0.8)*: only alerts when neighbors are practically identical to known frauds. Very strict.

    **Fraud ratio threshold**  
    Minimum percentage of neighbors that must be fraudulent to declare suspicion.
    - *Low threshold (0.1-0.2)*: any nearby fraud presence triggers an alert. Useful when frauds are very rare.
    - *High threshold (0.6-0.8)*: demands most neighbors be frauds. Reduces false positives but may miss atypical frauds.
    """)

# Tabs
tab_classify, tab_generate, tab_dataset, tab_3d = st.tabs(["🧪 Classify Transaction", "🎲 Generate & Test", "📋 Dataset", "🔮 Vector Space 3D"])

# ---- TAB 1: Classify existing transaction ----
with tab_classify:
    st.subheader("Classify a transaction from the dataset")
    idx = st.number_input("Transaction index", min_value=0, max_value=len(df)-1, value=0, step=1)
    tx = df.iloc[idx]
    real_label = "🚨 FRAUD" if tx["Class"] == 1 else "✅ Legitimate"

    c1, c2, c3 = st.columns(3)
    c1.metric("Amount", f"${tx['Amount']:.2f}")
    c2.metric("Time", f"{tx['Time']:.0f}s")
    c3.metric("Real label", real_label)

    if st.button("Classify this transaction", key="btn_classify"):
        vector = normalize_transaction(tx, means, stds, feature_cols)
        res = classify_transaction(client, vector, k=k, score_threshold=score_threshold,
                                     fraud_ratio_threshold=fraud_ratio_threshold)

        pred_color = "🟠" if res["prediction"] == "SUSPICIOUS" else "🟢"
        st.markdown(f"### {pred_color} Prediction: **{res['prediction']}**")
        st.write(f"- Suspicion score: `{res['suspicion_score']}`")
        st.write(f"- Fraud neighbor ratio: `{res['fraud_ratio']}`")

        st.subheader("Closest neighbors")
        neighbors_df = pd.DataFrame(res["neighbors"])
        neighbors_df["label"] = neighbors_df["is_fraud"].apply(lambda x: "🚨 Fraud" if x else "✅ Legitimate")
        st.dataframe(neighbors_df[["id", "score", "amount", "label"]].rename(columns={
            "id": "Neighbor ID", "score": "Similarity", "amount": "Amount ($)", "label": "Label"
        }), use_container_width=True)

# ---- TAB 2: Generate and test ----
with tab_generate:
    st.subheader("Generate random transaction and classify")
    tx_type = st.selectbox("Transaction type to generate", ["Random (mixed)", "Force FRAUD", "Force LEGITIMATE"])

    if st.button("Generate & classify", key="btn_generate"):
        if tx_type == "Force FRAUD":
            new_tx = generate_synthetic(n=1, n_fraud=1, seed=np.random.randint(0, 999999)).iloc[0]
        elif tx_type == "Force LEGITIMATE":
            new_tx = generate_synthetic(n=100, n_fraud=0, seed=np.random.randint(0, 999999)).iloc[0]
        else:
            new_tx = generate_synthetic(n=1, n_fraud=1 if np.random.rand() > 0.5 else 0,
                                    seed=np.random.randint(0, 999999)).iloc[0]

        real = int(new_tx["Class"])
        real_str = "🚨 FRAUD" if real == 1 else "✅ Legitimate"

        c1, c2, c3 = st.columns(3)
        c1.metric("Amount", f"${new_tx['Amount']:.2f}")
        c2.metric("Time", f"{new_tx['Time']:.0f}s")
        c3.metric("Real label (generated)", real_str)

        with st.spinner("Querying neighbors in Qdrant..."):
            vector = normalize_transaction(new_tx, means, stds, feature_cols)
            res = classify_transaction(client, vector, k=k, score_threshold=score_threshold,
                                         fraud_ratio_threshold=fraud_ratio_threshold)

        pred_color = "🟠" if res["prediction"] == "SUSPICIOUS" else "🟢"
        correct = (res["prediction"] == "SUSPICIOUS" and real == 1) or (res["prediction"] == "LEGITIMATE" and real == 0)
        st.markdown(f"### {pred_color} Prediction: **{res['prediction']}** {'✅ CORRECT' if correct else '❌ WRONG'}")
        st.write(f"- Suspicion score: `{res['suspicion_score']}`")
        st.write(f"- Fraud neighbor ratio: `{res['fraud_ratio']}`")

        st.subheader("Closest neighbors in Qdrant")
        neighbors_df = pd.DataFrame(res["neighbors"])
        neighbors_df["label"] = neighbors_df["is_fraud"].apply(lambda x: "🚨 Fraud" if x else "✅ Legitimate")
        st.dataframe(neighbors_df[["id", "score", "amount", "label"]].rename(columns={
            "id": "Neighbor ID", "score": "Similarity", "amount": "Amount ($)", "label": "Label"
        }), use_container_width=True)

# ---- TAB 3: Dataset ----
with tab_dataset:
    st.subheader("Dataset view (first 200 rows)")
    st.dataframe(df.head(200), use_container_width=True)
    st.bar_chart(df["Class"].value_counts().rename({0: "Legitimate", 1: "Fraud"}))

    st.subheader("Amount distribution")
    st.line_chart(df[["Amount"]].head(500))

# ---- TAB 4: 3D Vector Space ----
with tab_3d:
    st.subheader("3D Visualization of Transaction Vector Space (PCA)")
    st.markdown("""
    Each point is a transaction projected into 3D using **PCA** (Principal Component Analysis).
    - **Red** = Fraud transactions
    - **Blue** = Legitimate transactions
    - Hover to see details. Click & drag to rotate.
    """)

    sample_size = st.slider("Sample size for visualization", min_value=100, max_value=min(len(df), 2000), value=500, step=100)

    viz_df = df.copy()
    viz_df["PC1"] = X_pca[:, 0]
    viz_df["PC2"] = X_pca[:, 1]
    viz_df["PC3"] = X_pca[:, 2]
    viz_df["Label"] = viz_df["Class"].apply(lambda x: "🚨 Fraud" if x == 1 else "✅ Legitimate")
    viz_df["Color"] = viz_df["Class"].apply(lambda x: "Fraud" if x == 1 else "Legitimate")

    # Sample for performance
    if len(viz_df) > sample_size:
        fraud_sample = viz_df[viz_df["Class"] == 1]
        legit_sample = viz_df[viz_df["Class"] == 0].sample(min(len(viz_df[viz_df["Class"] == 0]), sample_size - len(fraud_sample)), random_state=42)
        viz_df = pd.concat([fraud_sample, legit_sample]).sample(frac=1, random_state=42)

    fig = px.scatter_3d(
        viz_df,
        x="PC1", y="PC2", z="PC3",
        color="Color",
        color_discrete_map={"Fraud": "#FF4B4B", "Legitimate": "#4B9FFF"},
        hover_data={"Amount": True, "Time": True, "Class": False, "Color": False},
        opacity=0.7,
        title=f"Transaction vectors in 3D PCA space (n={len(viz_df)})",
        height=700,
    )
    fig.update_traces(marker=dict(size=5))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("PCA Explained Variance")
    explained = pca.explained_variance_ratio_ * 100
    st.write(f"- PC1: {explained[0]:.2f}%")
    st.write(f"- PC2: {explained[1]:.2f}%")
    st.write(f"- PC3: {explained[2]:.2f}%")
    st.write(f"- **Total explained by 3D**: {explained.sum():.2f}%")
    st.caption("Note: Since we compress ~30 dimensions into 3, some separation may be lost. Points that overlap in 3D may still be far apart in the full vector space where Qdrant computes similarity.")
