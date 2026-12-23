"""Load one split. Every array follows the order of <split>_ids.csv."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from . import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def load_split(split):
    ids = norm(pd.read_csv(config.ids_path(split), dtype=str)["incident_id"]).tolist()
    lab = pd.read_csv(config.split_dir(split) / f"{split}_label.csv", dtype=str)
    lab["incident_id"] = norm(lab["incident_id"])
    lab = lab.set_index("incident_id").loc[ids]

    def load(name):
        arr = np.load(config.emb_path(split, name))
        assert len(arr) == len(ids), f"{split}_{name}: {len(arr)} rows, expected {len(ids)}"
        return arr

    d = SimpleNamespace(ids=ids, y=lab["label_id"].astype(int).to_numpy())
    d.class_of = dict(zip(d.y, lab["Risk Domain"]))
    d.X, d.M = load("report_tensor"), load("report_mask")
    d.title, d.desc = load("title_emb"), load("description_emb")
    d.entities = [load(f"{n}_emb") for n in ("deployer", "developer", "victims")]
    d.extra = np.hstack([d.title, d.desc] + d.entities).astype(np.float32)
    return d


def mean_reports(d):
    """Mean of each incident's report vectors, unit length. Uses no labels."""
    rep = (d.X * d.M[..., None]).sum(1) / np.maximum(d.M.sum(1, keepdims=True), 1)
    return rep / (np.linalg.norm(rep, axis=1, keepdims=True) + 1e-9)


def tensor(a):
    return torch.from_numpy(np.asarray(a)).to(DEVICE)
