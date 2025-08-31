import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import joblib


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="saved_model")
    args = parser.parse_args()


    df = pd.read_csv(args.data)
    X = df[["context", "prompt", "response"]].agg(" ".join, axis=1)
    y = df["label"]


    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)


    clf = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000)),
    ("lr", LogisticRegression(max_iter=200))
    ])


    clf.fit(X_train, y_train)


    y_pred = clf.predict(X_val)
    print(classification_report(y_val, y_pred))
    print("Macro F1:", f1_score(y_val, y_pred, average="macro"))


    import os
    os.makedirs(args.out_dir, exist_ok=True)
    joblib.dump(clf, f"{args.out_dir}/model.joblib")