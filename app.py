# app.py — simple UI with country filter + adjustable blended scoring
import pickle
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

st.set_page_config(page_title="Find Your Next Research Collaborator", page_icon="🎓", layout="centered")

@st.cache_resource
def load_assets():
    with open("index.pkl", "rb") as f:
        blob = pickle.load(f)
    model = SentenceTransformer(blob["model_name"])
    rows = blob["rows"]
    emb = blob["embeddings"]        # L2-normalized embeddings from build_index.py
    num_names = blob.get("num_feat_names", [])
    num_scaled = blob.get("num_feat_scaled", None)  # shape [N,5] = works, cited, h, i10, 2y
    return rows, emb, num_names, num_scaled, model

rows, EMB, NUM_NAMES, NUM_SCALED, model = load_assets()
N = len(rows)

# Country codes for dropdown
countries = sorted({
    r.get("institution_country_code")
    for r in rows
    if isinstance(r.get("institution_country_code"), str) and r.get("institution_country_code")
})

st.title("🎓 Find Your Next Research Collaborator")
st.write("Type your research interests and (optionally) filter by country. Top 10 results shown.")

query = st.text_area(
    "Your interests:",
    height=100,
    placeholder="e.g., haptics in robotics, computer vision, computational fluid dynamics, biodegradable polymers"
)

sel_country = st.selectbox("Country code (optional)", ["All"] + countries)

use_blend = st.checkbox("Use blended scoring", value=True)

# Adjustable weights (kept simple & bounded)
if use_blend:
    st.markdown("**Adjust blended scoring weights** (values are combined into a single score).")
    col1, col2 = st.columns(2)
    with col1:
        W_SIM = st.slider("Semantic similarity", 0.0, 1.0, 0.70, 0.05)
        W_H   = st.slider("h-index",              0.0, 1.0, 0.10, 0.01)
        W_CIT = st.slider("Citations (total)",    0.0, 1.0, 0.10, 0.01)
    with col2:
        W_WRK = st.slider("Works (count)",        0.0, 1.0, 0.05, 0.01)
        W_I10 = st.slider("i10-index",            0.0, 1.0, 0.05, 0.01)
        W_2Y  = st.slider("2-yr citedness",       0.0, 1.0, 0.00, 0.01)

if st.button("Recommend"):
    if not query.strip():
        st.warning("Please enter your interests.")
    else:
        # Encode query and compute cosine similarity
        qv = model.encode([query])
        qv = normalize(qv).astype(np.float32)
        sim = (qv @ EMB.T).ravel()  # cosine similarity to each prof

        # Country filter
        mask = np.ones(N, dtype=bool)
        if sel_country != "All":
            mask = np.array(
                [r.get("institution_country_code") == sel_country for r in rows],
                dtype=bool
            )

        # Score
        if use_blend and NUM_SCALED is not None:
            # NUM_SCALED columns order from build_index.py:
            # [works_count, cited_by_count, h_index, i10_index, citedness2y]
            works = NUM_SCALED[:, 0]
            cited = NUM_SCALED[:, 1]
            hidx  = NUM_SCALED[:, 2]
            i10   = NUM_SCALED[:, 3]
            c2y   = NUM_SCALED[:, 4]
            score = (W_SIM*sim + W_H*hidx + W_CIT*cited + W_WRK*works + W_I10*i10 + W_2Y*c2y)
        else:
            score = sim

        # Rank & show top 10
        idx = np.argsort(-score)
        idx = [i for i in idx if mask[i]][:10]

        if not idx:
            st.warning("No professors found for that country.")
        else:
            st.subheader("Top Matches")
            for rank, i in enumerate(idx, 1):
                r = rows[i]
                st.markdown(
                    f"**{rank}. {r.get('name','(unknown)')}** — {r.get('institution','')}\n\n"
                    f"**Score:** {score[i]:.3f} · **Similarity:** {sim[i]:.3f}  \n"
                    f"**Research:** {r.get('research_keywords','')}  \n"
                )
