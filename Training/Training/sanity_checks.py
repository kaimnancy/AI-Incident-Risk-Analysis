"""Check that report tensors match the report vectors and index."""
import numpy as np
import pandas as pd

from . import config
from .data import load_split, norm


def main():
    for split in ("train", "test"):
        d = load_split(split)
        index = pd.read_csv(config.ids_path(split).parent / f"{split}_report_index.csv", dtype=str)
        index_ids = norm(index["incident_id"]).to_numpy()
        E = np.load(config.emb_path(split, "report_emb"))
        for i, incident in enumerate(d.ids):
            rows = np.where(index_ids == incident)[0][: d.X.shape[1]]
            assert d.M[i].sum() == len(rows), f"mask mismatch for incident {incident}"
            assert np.allclose(d.X[i, : len(rows)], E[rows]), f"tensor mismatch for {incident}"
        print(split, "report tensor OK:", d.X.shape)


if __name__ == "__main__":
    main()
