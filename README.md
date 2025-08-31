# ViHallu Baseline

This repository contains a reproducible baseline for the ViHallu hallucination detection challenge.

## Contents

- `notebook.ipynb` - Guided notebook with exploratory steps and baseline pipeline.
- `train.py` - Train a baseline classifier (TF-IDF retrieval + handcrafted features + LogisticRegression).
- `infer.py` - Run inference on a CSV and output predictions.
- `evaluate.py` - Evaluate predictions vs gold labels and print metrics / confusion matrix.
- `requirements.txt` - Python dependencies.

## Setup

1. Create a virtual environment (recommended) and activate it.

```bash
python -m venv .venv
source .venv/bin/activate # on Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```
