"""Step 7: check that every output has one row per incident."""
import numpy as np
import pandas as pd

from . import config

ARRAYS = ["report_tensor", "report_mask", "title_emb", "description_emb"] + [
    f"{c}_emb" for c in config.ENTITY_COLS]


def main():
    for split in config.SPLITS:
        n = len(pd.read_csv(config.index_dir(split) / f"{split}_ids.csv"))
        for name in ARRAYS:
            arr = np.load(config.emb_dir(split) / f"{split}_{name}.npy", mmap_mode="r")
            assert len(arr) == n, f"{split}_{name}: {len(arr)} rows, expected {n}"
            print(f"{split:5s} {name:16s} {arr.shape}")
        assert len(pd.read_csv(config.split_dir(split) / f"{split}_label.csv")) == n
    print("All outputs are aligned.")
