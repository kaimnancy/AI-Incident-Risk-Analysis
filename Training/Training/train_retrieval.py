"""Experiment 1: align pooled reports with description and title (5-fold)."""
import copy

import numpy as np
import torch
from sklearn.model_selection import KFold

from .data import DEVICE, load_split, tensor
from .models import Aggregator, info_nce


@torch.no_grad()
def mrr(model, X, M, target):
    model.eval()
    S = model(X, M)[0] @ target.T
    rank = (S > S.diag().unsqueeze(1)).sum(1) + 1
    return (1 / rank.float()).mean().item()


def main():
    d = load_split("train")
    X, M, De, Ti = (tensor(a) for a in (d.X, d.M, d.desc, d.title))
    scores = []
    folds = KFold(n_splits=5, shuffle=True, random_state=42).split(d.X)
    for fold, (tr, va) in enumerate(folds, 1):
        model = Aggregator().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        tr, va = tensor(tr), tensor(va)
        best, bad, state = 0, 0, None
        for _ in range(100):
            model.train()
            for ix in tr[torch.randperm(len(tr), device=DEVICE)].split(128):
                r, _ = model(X[ix], M[ix])
                loss = info_nce(r, De[ix], 0.05) + 0.5 * info_nce(r, Ti[ix], 0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
            score = mrr(model, X[va], M[va], De[va])
            if score > best:
                best, bad, state = score, 0, copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if bad >= 15:
                break
        model.load_state_dict(state)
        scores.append((best, mrr(model, X[va], M[va], Ti[va])))
        print(f"fold {fold}: desc MRR {scores[-1][0]:.3f} | title MRR {scores[-1][1]:.3f}")
    print("mean desc, title:", np.mean(scores, 0).round(3), "std:", np.std(scores, 0).round(3))


if __name__ == "__main__":
    main()
