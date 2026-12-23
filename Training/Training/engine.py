"""Shared training and prediction code for the classifier."""
import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .data import DEVICE, tensor
from .models import Net, info_nce

N_CLASSES = 7


def class_weights(y):
    counts = np.bincount(y, minlength=N_CLASSES)
    return tensor(((len(y) / (N_CLASSES * np.maximum(counts, 1))) ** 0.5).astype(np.float32))


def batches(idx, size=64):
    idx = tensor(idx)
    return idx[torch.randperm(len(idx), device=DEVICE)].split(size)


@torch.no_grad()
def predict(model, d, idx=None, use_extra=True):
    model.eval()
    idx = np.arange(len(d.y)) if idx is None else idx
    extra = tensor(d.extra[idx]) if use_extra else None
    logits, _ = model(tensor(d.X[idx]), tensor(d.M[idx]), extra)
    return logits.argmax(1).cpu().numpy()


def fit(d, idx, use_extra=True, lam=0.0, tau=0.2, epochs=60, patience=10, seed=0):
    """Train on rows idx. patience=None trains every epoch with no validation split."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if patience is None:
        tr, val = idx, None
    else:
        tr, val = train_test_split(idx, test_size=0.1, stratify=d.y[idx], random_state=seed)

    X, M, E = tensor(d.X), tensor(d.M), tensor(d.extra)
    title, desc, y = tensor(d.title), tensor(d.desc), tensor(d.y)
    weights = class_weights(d.y[tr])
    model = Net(E.shape[1] if use_extra else 0, N_CLASSES).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    best, bad, state = -1, 0, None
    for _ in range(epochs):
        model.train()
        for ix in batches(tr):
            logits, r = model(X[ix], M[ix], E[ix] if use_extra else None)
            loss = F.cross_entropy(logits, y[ix], weight=weights)
            if lam > 0:
                loss = loss + lam * (info_nce(r, desc[ix], tau) + 0.5 * info_nce(r, title[ix], tau))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is None:
            continue
        score = f1_score(d.y[val], predict(model, d, val, use_extra), average="macro")
        if score > best:
            best, bad, state = score, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= patience:
            break
    if state is not None:
        model.load_state_dict(state)
    return model
