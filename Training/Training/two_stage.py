"""Config E: contrastive pre-training, then train only the classifier head."""
import numpy as np
import torch
import torch.nn.functional as F

from .data import DEVICE, tensor
from .engine import N_CLASSES, batches, class_weights
from .models import Net, info_nce


def fit_two_stage(d, seed=0, tau=0.2, phase1_epochs=20, phase2_epochs=35):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, M, E = tensor(d.X), tensor(d.M), tensor(d.extra)
    title, desc, y = tensor(d.title), tensor(d.desc), tensor(d.y)
    rows = np.arange(len(d.y))
    model = Net(E.shape[1], N_CLASSES).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(phase1_epochs):
        model.train()
        for ix in batches(rows):
            _, r = model(X[ix], M[ix], E[ix])
            loss = info_nce(r, desc[ix], tau) + 0.5 * info_nce(r, title[ix], tau)
            opt.zero_grad()
            loss.backward()
            opt.step()

    for p in [*model.score.parameters(), *model.delta.parameters()]:
        p.requires_grad = False
    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-2)
    weights = class_weights(d.y)
    for _ in range(phase2_epochs):
        model.train()
        for ix in batches(rows):
            logits, _ = model(X[ix], M[ix], E[ix])
            loss = F.cross_entropy(logits, y[ix], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model
