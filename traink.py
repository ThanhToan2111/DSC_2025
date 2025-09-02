# train.py
import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import torch
from transformers import AutoTokenizer, AutoModel


def retrieval_score(query, context_list, tfidf):
    """Tính score giữa response và context bằng cosine TF-IDF"""
    vecs = tfidf.transform([query] + context_list)
    sims = cosine_similarity(vecs[0:1], vecs[1:]).flatten()
    return sims


def encode_pair_batch(tokenizer, model, contexts, responses, device="cpu", max_len=256, batch_size=32):
    """Encode danh sách (context, response) thành CLS embeddings"""
    all_embs = []
    model.eval()
    for i in range(0, len(contexts), batch_size):
        batch_ctx = contexts[i:i+batch_size]
        batch_resp = responses[i:i+batch_size]
        batch_text = [f"Context: {c} Response: {r}" for c, r in zip(batch_ctx, batch_resp)]

        inputs = tokenizer(batch_text, truncation=True, max_length=max_len,
                           padding="max_length", return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embs.append(cls_emb)
    return np.vstack(all_embs)


def build_features(contexts, responses, tfidf, tokenizer, model, device="cpu"):
    """Tạo feature: [CLS embedding + retrieval score]"""
    print("Encoding transformer embeddings...")
    embs = encode_pair_batch(tokenizer, model, contexts, responses, device=device)

    print("Computing retrieval scores...")
    sims = []
    for ctx, resp in zip(contexts, responses):
        sim = retrieval_score(resp, [ctx], tfidf)[0]
        sims.append(sim)
    sims = np.array(sims).reshape(-1, 1)

    # Kết hợp embedding + retrieval score
    feats = np.concatenate([embs, sims], axis=1)
    return feats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    parser.add_argument("--out_dir", type=str, default="saved_model", help="Directory to save model")
    parser.add_argument("--model_name", type=str, default="xlm-roberta-base", help="Transformer model")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    df = pd.read_csv(args.data)
    contexts = df["context"].tolist()
    responses = df["response"].tolist()
    y = df["label"].tolist()

    # Split
    X_train_c, X_val_c, X_train_r, X_val_r, y_train, y_val = train_test_split(
        contexts, responses, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit TF-IDF trên toàn bộ dataset
    tfidf = TfidfVectorizer(max_features=5000)
    tfidf.fit(contexts + responses)

    # Load transformer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    nli_model = AutoModel.from_pretrained(args.model_name).to(args.device)

    # Tạo features
    print("Building train features...")
    X_train_feats = build_features(X_train_c, X_train_r, tfidf, tokenizer, nli_model, device=args.device)
    print("Building val features...")
    X_val_feats = build_features(X_val_c, X_val_r, tfidf, tokenizer, nli_model, device=args.device)

    # Train classifier
    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train_feats, y_train)

    # Eval
    y_pred = clf.predict(X_val_feats)
    print(classification_report(y_val, y_pred))
    print("Macro F1:", f1_score(y_val, y_pred, average="macro"))

    # Save pipeline
    joblib.dump({
        "clf": clf,
        "tokenizer_name": args.model_name,
        "tfidf": tfidf
    }, os.path.join(args.out_dir, "pipeline.joblib"))
    print(f"✅ Saved model to {args.out_dir}/pipeline.joblib")


if __name__ == "__main__":
    main()
