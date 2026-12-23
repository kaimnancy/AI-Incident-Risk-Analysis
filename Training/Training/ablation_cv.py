"""Experiment 3: neural configs A-D, 5-fold macro-F1 on the training set."""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from .data import load_split
from .engine import fit, predict

CONFIGS = {  # name: (use_extra, contrastive weight)
    "A reports only": (False, 0.0),
    "B reports only + contrastive": (False, 0.05),
    "C everything": (True, 0.0),
    "D everything + contrastive": (True, 0.05),
}


def main():
    d = load_split("train")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(d.ids, d.y))
    for name, (use_extra, lam) in CONFIGS.items():
        s = [f1_score(d.y[te], predict(fit(d, tr, use_extra, lam), d, te, use_extra),
                      average="macro") for tr, te in folds]
        print(f"{name:32s} macro-F1 {np.mean(s):.3f} ± {np.std(s):.3f}")


if __name__ == "__main__":
    main()
