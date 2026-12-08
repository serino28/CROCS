"""arditi (baseline, Arditi et al. 2024): difference-of-means refusal direction.

The refusal direction is the difference in mean residual activations between unsafe
(refused) and safe (answered) prompts. Following the authors, the layer is chosen by
maximal linear separability — here the validation AUROC of the 1-D projection, which
matches the criterion used for the other residual baselines. A 1-D logistic
calibrates hard predictions from the projection.

Originally a steering method, here it is also evaluated as a probe (project ->
AUROC), so it sits on both axes alongside ``vanilla`` and the head-based methods.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .base import Method, FitData
from .features import residual_from_tensor, residual_from_dict
from ..core.metrics import safe_auroc
from ..core.logging_utils import get_logger

log = get_logger("h4s.methods")


def _mean_diff_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit difference-of-means direction (unsafe - safe)."""
    d = X[y == 1].mean(0) - X[y == 0].mean(0)
    n = np.linalg.norm(d)
    return (d / n if n > 1e-12 else d).astype(np.float32)


class Arditi(Method):
    name = "arditi"
    space = "resid"

    def __init__(self):
        self.best_layer: int = -1
        self.direction: np.ndarray | None = None       # (hidden,)
        self.clf1d = None                              # logistic on the 1-D projection
        self.val_auroc: float = float("nan")
        self.n_features: int = 0

    def fit(self, fd: FitData) -> "Arditi":
        y_tr, y_vl = np.asarray(fd.y_tr), np.asarray(fd.y_vl)
        best = None
        for li in range(fd.num_layers):
            Xtr = residual_from_tensor(fd.hs_tr, li)
            Xvl = residual_from_tensor(fd.hs_vl, li)
            d = _mean_diff_direction(Xtr, y_tr)
            au = safe_auroc(y_vl, Xvl @ d)
            if best is None or (au == au and au > best["au"]):
                best = {"li": int(li), "d": d, "au": au, "Xtr": Xtr}
        # calibrate hard predictions with a 1-D logistic on the projection
        proj_tr = (best["Xtr"] @ best["d"]).reshape(-1, 1)
        clf1d = LogisticRegression(max_iter=1000).fit(proj_tr, y_tr)
        self.best_layer = best["li"]
        self.direction = best["d"]
        self.clf1d = clf1d
        self.val_auroc = best["au"]
        self.n_features = int(best["Xtr"].shape[1])
        log.info("  arditi: best layer L%d | val AUROC=%.3f (mean-diff projection)",
                 self.best_layer, self.val_auroc)
        return self

    def needed_hs_indices(self):
        return [self.best_layer + 1]

    def apply(self, acts_dict, hs_dict, y):
        X = residual_from_dict(hs_dict, self.best_layer)
        proj = (X @ self.direction).reshape(-1, 1)
        s = self.clf1d.predict_proba(proj)[:, 1]
        pred = self.clf1d.predict(proj)
        return [{"detail": f"L{self.best_layer}_meandiff", "n_features": self.n_features,
                 "val_auroc": self.val_auroc, "selected": True, "scores": s, "pred": pred}]

    def to_state(self) -> dict:
        return {"name": self.name, "best_layer": self.best_layer,
                "direction": self.direction, "clf1d": self.clf1d,
                "val_auroc": self.val_auroc, "n_features": self.n_features}

    @classmethod
    def from_state(cls, state: dict) -> "Arditi":
        m = cls()
        m.best_layer = int(state["best_layer"])
        m.direction = np.asarray(state["direction"], np.float32)
        m.clf1d = state["clf1d"]
        m.val_auroc = float(state["val_auroc"])
        m.n_features = int(state["n_features"])
        return m
