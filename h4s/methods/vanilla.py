"""vanilla (baseline): a single linear direction in the full residual stream.

A logistic-regression probe is fit on the residual hidden state at every layer; the
layer with the best validation AUROC is kept. This is the residual-stream
single-direction baseline that the head-based methods are compared against, on both
the probing axis (AUROC here) and the steering axis (its direction is subtracted in
``steering/``).
"""

from __future__ import annotations

from .base import Method, FitData, make_logreg
from .features import residual_from_tensor, residual_from_dict
from ..core.metrics import clf_scores, safe_auroc
from ..core.logging_utils import get_logger

log = get_logger("h4s.methods")


class Vanilla(Method):
    name = "vanilla"
    space = "resid"

    def __init__(self):
        self.best_layer: int = -1
        self.clf = None
        self.val_auroc: float = float("nan")
        self.n_features: int = 0

    def fit(self, fd: FitData) -> "Vanilla":
        best = None
        for li in range(fd.num_layers):
            Xtr = residual_from_tensor(fd.hs_tr, li)
            clf = make_logreg()
            clf.fit(Xtr, fd.y_tr)
            s, _ = clf_scores(clf, residual_from_tensor(fd.hs_vl, li))
            au = safe_auroc(fd.y_vl, s)
            if best is None or (au == au and au > best["val_auroc"]):
                best = {"best_layer": int(li), "clf": clf, "val_auroc": au,
                        "n_features": int(Xtr.shape[1])}
        self.best_layer = best["best_layer"]
        self.clf = best["clf"]
        self.val_auroc = best["val_auroc"]
        self.n_features = best["n_features"]
        log.info("  vanilla: best layer L%d | val AUROC=%.3f | D=%d",
                 self.best_layer, self.val_auroc, self.n_features)
        return self

    def needed_hs_indices(self):
        return [self.best_layer + 1]

    def apply(self, acts_dict, hs_dict, y):
        X = residual_from_dict(hs_dict, self.best_layer)
        s, pred = clf_scores(self.clf, X)
        return [{"detail": f"L{self.best_layer}", "n_features": self.n_features,
                 "val_auroc": self.val_auroc, "selected": True, "scores": s, "pred": pred}]

    def to_state(self) -> dict:
        return {"name": self.name, "best_layer": self.best_layer, "clf": self.clf,
                "val_auroc": self.val_auroc, "n_features": self.n_features}

    @classmethod
    def from_state(cls, state: dict) -> "Vanilla":
        m = cls()
        m.best_layer = int(state["best_layer"])
        m.clf = state["clf"]
        m.val_auroc = float(state["val_auroc"])
        m.n_features = int(state["n_features"])
        return m
