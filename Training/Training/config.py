"""Paths and settings. Set DATA_DIR to the folder that contains Dataset/."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "data")) / "Dataset"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "results"))


def split_dir(split):
    return DATA_DIR / split.title()


def ids_path(split):
    return split_dir(split) / f"{split.title()} Index" / f"{split}_ids.csv"


def emb_path(split, name):
    return split_dir(split) / f"{split.title()} Vector Embeddings" / f"{split}_{name}.npy"
