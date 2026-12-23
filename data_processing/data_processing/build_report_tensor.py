"""Step 5: group report vectors by incident into a padded tensor and mask."""
import numpy as np
import pandas as pd

from . import config


def main():
    for split in config.SPLITS:
        ids = pd.read_csv(config.index_dir(split) / f"{split}_ids.csv", dtype=str)["incident_id"]
        index = pd.read_csv(config.index_dir(split) / f"{split}_report_index.csv", dtype=str)
        vectors = np.load(config.emb_dir(split) / f"{split}_report_emb.npy")
        assert len(vectors) == len(index), "vectors and index differ in length"

        rows_of = index.groupby("incident_id").indices
        tensor = np.zeros((len(ids), config.MAX_REPORTS, vectors.shape[1]), dtype=np.float32)
        mask = np.zeros((len(ids), config.MAX_REPORTS), dtype=bool)
        cut = 0
        for i, incident in enumerate(ids):
            rows = rows_of[incident]
            cut += len(rows) > config.MAX_REPORTS
            rows = rows[:config.MAX_REPORTS]
            tensor[i, :len(rows)] = vectors[rows]
            mask[i, :len(rows)] = True

        np.save(config.emb_dir(split) / f"{split}_report_tensor.npy", tensor)
        np.save(config.emb_dir(split) / f"{split}_report_mask.npy", mask)
        print(f"{split}: tensor {tensor.shape}, incidents cut by the cap: {cut}")
