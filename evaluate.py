import argparse
import pandas as pd
from sklearn.metrics import classification_report, f1_score, confusion_matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=str, required=True)
    parser.add_argument("--gold", type=str, required=True)
    args = parser.parse_args()


    df_pred = pd.read_csv(args.pred)
    df_gold = pd.read_csv(args.gold)


    y_true = df_gold["label"]
    y_pred = df_pred["pred"]


    print(classification_report(y_true, y_pred))
    print("Macro F1:", f1_score(y_true, y_pred, average="macro"))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))