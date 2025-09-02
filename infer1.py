from retrieval import SentenceIndex
from nli_model import CrossEncoderNLI
from classifier import build_features_for_df, rule_decide
import pandas as pd

df = pd.read_csv("vihallu-warmup.csv")
contexts = df["context"].tolist()
index = SentenceIndex(contexts, method="bm25")  # or "bi-encoder" or "tfidf"


# nli = CrossEncoderNLI("path_or_hf_id_xlm-r-nli-3label")

# compute features and details
features_list, details = build_features_for_df(df, index, nli_model=None, topk=5)

# rule decide each sample
preds = [rule_decide(f, tau_c=0.25, tau_u=0.5) for f in features_list]

# build submit.csv
out = pd.DataFrame({"id": df["id"], "predict_label": preds})
out.to_csv("submit.csv", index=False)
# compress if needed
import zipfile
with zipfile.ZipFile("submit.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write("submit.csv")
