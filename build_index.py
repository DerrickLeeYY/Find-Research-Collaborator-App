import json, pandas as pd, numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize, MinMaxScaler
import pickle
import re

CSV_PATH = "profs.csv"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def safe_list_from_json(s):
    if pd.isna(s) or not isinstance(s, str) or not s.strip():
        return []
    try:
        obj = json.loads(s)
        # topics_json/x_concepts_json are lists of dicts; pick display_name if present
        if isinstance(obj, list):
            out = []
            for item in obj:
                if isinstance(item, dict):
                    dn = item.get("display_name") or item.get("id") or ""
                    if dn:
                        out.append(str(dn))
                elif isinstance(item, str):
                    out.append(item)
            return out
        return []
    except Exception:
        return []

def build_profile_text(row):
    # 1) keywords
    kws = []
    if isinstance(row.get("research_keywords"), str):
        kws.extend([t.strip() for t in row["research_keywords"].split(";") if t.strip()])

    # 2) topics/x_concepts (dedupe, keep top ~20)
    topics = safe_list_from_json(row.get("topics_json", ""))
    xcs    = safe_list_from_json(row.get("x_concepts_json", ""))
    kwset = []
    for src in (kws + topics + xcs):
        if src and src.lower() not in kwset:
            kwset.append(src.lower())
    kwset = kwset[:24]  # cap length

    # 3) light context
    parts = [
        row.get("name",""),
        f"Affiliation: {row.get('institution','')}",
        f"Type: {row.get('institution_type','')}",
        f"Country: {row.get('institution_country_code','')}",
        "Research: " + ", ".join(kwset)
    ]
    text = " | ".join([p for p in parts if isinstance(p, str) and p.strip()])
    # clean whitespace
    text = re.sub(r"\s+", " ", text)
    return text

def main():
    df = pd.read_csv(CSV_PATH)

    # Build the text to embed
    texts = df.apply(build_profile_text, axis=1).tolist()

    # Embed
    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(texts, batch_size=64, show_progress_bar=True)
    emb = normalize(emb)  # cosine via dot

    # Numeric features to optionally blend with similarity
    num_feats = pd.DataFrame({
        "works_count": df["works_count"].fillna(0).astype(float),
        "cited_by_count": df["cited_by_count"].fillna(0).astype(float),
        "h_index": df["h_index"].fillna(0).astype(float),
        "i10_index": df["i10_index"].fillna(0).astype(float),
        "citedness2y": df["2yr_mean_citedness"].fillna(0).astype(float),
    })

    # Cap extreme outliers then scale to [0,1]
    capped = num_feats.copy()
    for col in capped.columns:
        q99 = np.nanpercentile(capped[col], 99) if capped[col].notna().any() else 0
        if q99 > 0:
            capped[col] = np.clip(capped[col], 0, q99)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(capped.values)

    # Save everything
    blob = {
        "rows": df.to_dict(orient="records"),
        "texts": texts,
        "embeddings": emb.astype(np.float32),
        "model_name": MODEL_NAME,
        "num_feat_names": list(num_feats.columns),
        "num_feat_scaled": scaled.astype(np.float32),  # shape [N,5]
        "scaler_params": {"min_": scaler.min_.tolist(), "scale_": scaler.scale_.tolist()},
    }
    with open("index.pkl","wb") as f:
        pickle.dump(blob, f)
    print(f"Indexed {len(df)} professors → index.pkl")

if __name__ == "__main__":
    main()
