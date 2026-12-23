"""Step 2: attach labels and make a stratified train/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def main():
    data = pd.read_csv(config.CLEAN_CSV)
    labels = pd.read_csv(config.LABELS_CSV)[["Incident ID", config.LABEL]]
    merged = data.merge(labels, left_on="incident_id", right_on="Incident ID",
                        how="inner", validate="many_to_one").drop(columns="Incident ID")
    print(f"labelled incidents: {len(merged)} of {len(data)}")

    parts = train_test_split(merged, test_size=config.TEST_SIZE,
                             stratify=merged[config.LABEL], random_state=config.SEED)
    for split, part in zip(config.SPLITS, parts):
        config.split_dir(split).mkdir(parents=True, exist_ok=True)
        part.to_csv(config.split_dir(split) / f"{split}.csv", index=False)
        print(split, part.shape)
