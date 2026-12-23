"""Small helpers shared by several steps."""
import ast
import json

import numpy as np
import pandas as pd


def parse_raw_list(value):
    """Turn a stringified list, bare value or missing value into a list."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            items = parser(text)
            break
        except Exception:
            continue
    else:
        items = text.strip("[]").split(",")
    return list(items) if isinstance(items, (list, tuple)) else [items]


def normalize_ids(series):
    """'12.0' -> '12', and strip stray spaces."""
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def unit_vector(v):
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer

    from . import config

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(config.MODEL_NAME, device=device)
