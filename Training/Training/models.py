"""Attention pooling over reports, with an optional classification head."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Aggregator(nn.Module):
    def __init__(self, d=768, h=256, p=0.2):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, 1))
        self.delta = nn.Sequential(nn.Dropout(p), nn.Linear(d, d))
        for m in (self.score[-1], self.delta[-1]):  # starts as plain mean pooling
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, X, M):
        a = self.score(X).squeeze(-1).masked_fill(~M, -1e9).softmax(1)
        pooled = (a.unsqueeze(-1) * X).sum(1)
        return F.normalize(pooled + self.delta(pooled), dim=-1), a


class Net(Aggregator):
    def __init__(self, n_extra, n_classes, d=768, h=256, p=0.3):
        super().__init__(d, h, 0.2)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d + n_extra, h), nn.GELU(),
                                  nn.Dropout(p), nn.Linear(h, n_classes))

    def forward(self, X, M, extra=None):
        r, _ = super().forward(X, M)
        z = r if extra is None else torch.cat([r, extra], 1)
        return self.head(z), r


def info_nce(r, t, tau):
    logits = r @ t.T / tau
    target = torch.arange(len(r), device=r.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
