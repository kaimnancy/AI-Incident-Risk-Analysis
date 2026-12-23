"""Confusion matrices from the saved predictions (seed 0), no retraining."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

from . import config


def main():
    r = np.load(config.RESULTS_DIR / "test_predictions.npz")
    for name in ("LR", "C", "D", "E"):
        pred = r[name][0]
        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay.from_predictions(
            r["y_true"], pred, labels=range(len(r["names"])), display_labels=r["names"],
            normalize="true", cmap="Blues", values_format=".2f",
            xticks_rotation="vertical", ax=ax)
        score = f1_score(r["y_true"], pred, average="macro")
        ax.set_title(f"Config {name}, seed 0 (macro-F1 {score:.3f})")
        fig.savefig(config.RESULTS_DIR / f"cm_{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
