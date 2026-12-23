"""Experiment 2: baseline ladder, 5-fold macro-F1 on the training set."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from . import config
from .data import load_split, mean_reports, norm


def logreg():
    return LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)


def main():
    d = load_split("train")
    clean = pd.read_csv(config.DATA_DIR / "clean_incidents.csv", dtype=str)
    clean["incident_id"] = norm(clean["incident_id"])
    clean = clean.set_index("incident_id").loc[d.ids]
    text = (clean["title"].fillna("") + ". " + clean["description"].fillna("")).tolist()
    ent, rep = np.hstack(d.entities), mean_reports(d)

    ladder = {
        "0  majority class": (DummyClassifier(strategy="most_frequent"), np.zeros((len(d.y), 1))),
        "1  TF-IDF title+description": (make_pipeline(
            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2), logreg()), text),
        "2a description embedding": (logreg(), d.desc),
        "2b title + description": (logreg(), np.hstack([d.title, d.desc])),
        "3  + deployer, developer, victims": (logreg(), d.extra),
        "3b entities only": (logreg(), ent),
        "4  + mean-pooled reports": (logreg(), np.hstack([d.extra, rep])),
        "4b reports only": (logreg(), rep),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    for name, (model, X) in ladder.items():
        s = cross_val_score(model, X, d.y, cv=cv, scoring="f1_macro", n_jobs=-1)
        rows.append((name, s.mean(), s.std()))
        print(f"{name:40s} macro-F1 {s.mean():.3f} ± {s.std():.3f}")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["model", "macro_F1", "std"]).to_csv(
        config.RESULTS_DIR / "baseline_ladder.csv", index=False)


if __name__ == "__main__":
    main()
