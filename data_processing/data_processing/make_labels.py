"""Step 6: write labels (0-6) in the same order as the arrays."""
from . import config
from .embed_fields import load_aligned


def main():
    for split in config.SPLITS:
        df = load_aligned(split)
        code = df[config.LABEL].str.strip().str.extract(r"^(\d+)\.")[0]
        assert not code.isna().any(), "some labels do not start with a number"
        out = df[["incident_id", config.LABEL]].assign(label_id=code.astype(int) - 1)
        out.to_csv(config.split_dir(split) / f"{split}_label.csv", index=False)
        print(split, "labels:", len(out))
