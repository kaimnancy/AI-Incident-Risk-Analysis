"""Step 3: embed each report, and record which incidents are kept."""
import numpy as np
import pandas as pd

from . import config
from .utils import load_model, normalize_ids, unit_vector


def embed_texts(texts, model):
    """Chunk long texts, embed the chunks, average them per text."""
    tok = model.tokenizer
    chunks, owner = [], []
    for i, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=False)
        for start in range(0, max(len(ids), 1), config.CHUNK_TOKENS)[:config.MAX_CHUNKS]:
            chunks.append(tok.decode(ids[start:start + config.CHUNK_TOKENS]))
            owner.append(i)
    vecs = model.encode(chunks, batch_size=32, normalize_embeddings=True,
                        show_progress_bar=True)
    owner = np.array(owner)
    return np.stack([unit_vector(vecs[owner == i].mean(0)) for i in range(len(texts))])


def main():
    reports = pd.read_csv(config.REPORTS_CSV, dtype=str)[["incident_id", "report_number", "text"]]
    reports["incident_id"] = normalize_ids(reports["incident_id"])
    reports["report_number"] = normalize_ids(reports["report_number"])

    unique = reports.drop_duplicates("report_number").reset_index(drop=True)
    vectors = embed_texts(unique["text"].fillna("").tolist(), load_model())
    row_of = {number: i for i, number in enumerate(unique["report_number"])}

    used = {}
    for split in config.SPLITS:
        ids = pd.read_csv(config.split_dir(split) / f"{split}.csv", dtype=str)["incident_id"]
        ids = normalize_ids(ids)
        index = reports[reports["incident_id"].isin(ids)].reset_index(drop=True)

        kept = ids[ids.isin(index["incident_id"])]
        print(f"{split}: dropped incidents with no reports: {sorted(set(ids) - set(kept))}")

        config.index_dir(split).mkdir(parents=True, exist_ok=True)
        config.emb_dir(split).mkdir(parents=True, exist_ok=True)
        kept.to_csv(config.index_dir(split) / f"{split}_ids.csv", index=False)
        index[["incident_id", "report_number"]].to_csv(
            config.index_dir(split) / f"{split}_report_index.csv", index=False)
        np.save(config.emb_dir(split) / f"{split}_report_emb.npy",
                vectors[[row_of[n] for n in index["report_number"]]])
        used[split] = set(index["report_number"])

    shared = used["train"] & used["test"]
    if shared:
        print(f"WARNING: {len(shared)} reports appear in both train and test (leakage)")
