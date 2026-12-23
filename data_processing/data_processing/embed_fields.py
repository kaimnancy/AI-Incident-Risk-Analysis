"""Step 4: embed title, description, deployer, developer and victims."""
import numpy as np
import pandas as pd

from . import config
from .utils import load_model, normalize_ids, parse_raw_list, unit_vector


def load_aligned(split):
    """Rows of <split>.csv in the order of <split>_ids.csv."""
    df = pd.read_csv(config.split_dir(split) / f"{split}.csv", dtype={"incident_id": str})
    df["incident_id"] = normalize_ids(df["incident_id"])
    ids = pd.read_csv(config.index_dir(split) / f"{split}_ids.csv", dtype=str)["incident_id"]
    return df.set_index("incident_id").loc[ids].reset_index()


def embed_text(texts, model):
    return model.encode(texts, batch_size=64, normalize_embeddings=True,
                        show_progress_bar=True)


def embed_lists(lists, model):
    """Embed each unique name once, mean-pool per row; empty -> zeros."""
    unique = sorted({v for items in lists for v in items})
    table = dict(zip(unique, embed_text(unique, model)))
    dim = model.get_sentence_embedding_dimension()
    out = np.zeros((len(lists), dim), dtype=np.float32)
    for i, items in enumerate(lists):
        if len(items) == 1:
            out[i] = table[items[0]]
        elif items:
            out[i] = unit_vector(np.stack([table[v] for v in items]).mean(0))
    return out


def main():
    model = load_model()
    for split in config.SPLITS:
        df = load_aligned(split)
        folder = config.emb_dir(split)
        for col, name in (("title", "title"), ("description", "description")):
            np.save(folder / f"{split}_{name}_emb.npy",
                    embed_text(df[col].fillna("").tolist(), model))
        for col in config.ENTITY_COLS:
            lists = [parse_raw_list(v) for v in df[col]]
            np.save(folder / f"{split}_{col}_emb.npy", embed_lists(lists, model))
