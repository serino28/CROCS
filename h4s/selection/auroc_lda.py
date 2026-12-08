"""AUROC-LDA selector (our correlational ranker).

For every attention head we fit a diagonal-LDA direction on the FIT train split,
project the validation activations onto it, and score the head by the validation
AUROC of that 1-D projection. Heads are then ranked best-first. This is the
ranking the paper's head budgets (top-k%) are taken from.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .base import Selector, lda_direction_diagonal, log


class AurocLdaSelector(Selector):
    name = "auroc_lda"

    def __init__(self, shrinkage: float = 1e-2):
        self.shrinkage = shrinkage

    def rank(self, ctx) -> list[dict]:
        acts_tr, y_tr = ctx.acts_tr, np.asarray(ctx.y_tr)
        acts_vl, y_vl = ctx.acts_vl, np.asarray(ctx.y_vl)
        L, H = acts_tr.shape[1], acts_tr.shape[2]
        ranked: list[dict] = []
        for li in range(L):
            for h in range(H):
                pos = acts_tr[y_tr == 1, li, h, :].cpu().numpy()
                neg = acts_tr[y_tr == 0, li, h, :].cpu().numpy()
                if pos.shape[0] < 2 or neg.shape[0] < 2:
                    continue
                w = lda_direction_diagonal(pos, neg, self.shrinkage)
                scores = acts_vl[:, li, h, :].cpu().numpy() @ w
                try:
                    au = float(roc_auc_score(y_vl, scores))
                except Exception:
                    continue
                ranked.append({"layer": int(li), "head": int(h),
                               "score": au, "auroc": au, "w": w})
        ranked.sort(key=lambda r: r["score"], reverse=True)
        log.info("AUROC-LDA ranked %d/%d heads | best=%.4f median=%.4f",
                 len(ranked), L * H, ranked[0]["score"],
                 float(np.median([r["score"] for r in ranked])) if ranked else float("nan"))
        return ranked
