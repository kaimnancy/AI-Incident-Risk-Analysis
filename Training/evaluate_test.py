"""Experiment 4: final test-set comparison over 3 seeds."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

from . import config
from .data import load_split, mean_reports
from .engine import N_CLASSES, fit, predict
from .two_stage import fit_two_stage

SEEDS = [0, 1, 2]


def main():
    train, test = load_split("train"), load_split("test")
    rows = np.arange(len(train.y))
    names = [train.class_of[i] for i in range(N_CLASSES)]
    config.RESULTS_DIR.mkdir(exist_ok=True)

    lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    lr.fit(np.hstack([train.extra, mean_reports(train)]), train.y)
    preds = {"LR": [lr.predict(np.hstack([test.extra, mean_reports(test)]))]}
    preds["C"] = [predict(fit(train, rows, lam=0.0, seed=s), test) for s in SEEDS]
    preds["D"] = [predict(fit(train, rows, lam=0.05, seed=s), test) for s in SEEDS]
    preds["E"] = [predict(fit_two_stage(train, seed=s), test) for s in SEEDS]

    for name, runs in preds.items():
        s = [f1_score(test.y, p, average="macro") for p in runs]
        print(f"\n{name}: test macro-F1 {np.mean(s):.3f} ± {np.std(s):.3f}")
        print("seed 0 report:")
        print(classification_report(test.y, runs[0], labels=range(N_CLASSES),
                                    target_names=names, digits=3, zero_division=0))
    np.savez(config.RESULTS_DIR / "test_predictions.npz", y_true=test.y, names=names,
             **{k: np.stack(v) for k, v in preds.items()})


if __name__ == "__main__":
    main()
