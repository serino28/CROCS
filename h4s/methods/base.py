"""Method interface = the safety-representation hypotheses.

Each *method* is one hypothesis about how safety is encoded, implemented as a class
with a shared interface:

    concat     -> H1 "specialised heads": safety lives in the raw d-dim pattern of
                  a few heads (K*d features).
    signature  -> H2 "linear feature": one linear direction per head suffices
                  (K scalar features).
    circuit    -> H3 "interacting circuit": the interaction between heads along a
                  DAG carries safety (a graph probe).
    vanilla    -> baseline: a single linear direction in the full residual stream
                  at the best layer.
    arditi     -> baseline (Arditi et al., 2024): a single difference-of-means
                  refusal direction in the residual stream.

A method exposes:
  * ``fit(fd)``                      — fit on FIT activations,
  * ``needed_head_layers()`` / ``needed_hs_indices()`` — for the encode-once union,
  * ``apply(acts_dict, hs_dict, y)`` — predictions for OOD AUROC,
  * ``to_state()`` / ``from_state()``— (de)serialisation for the per-fit bundle and
    the (decoupled) steering stage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..core.metrics import clf_scores, safe_auroc
from ..core.logging_utils import get_logger

log = get_logger("h4s.methods")

try:
    from xgboost import XGBClassifier
except Exception:                       # pragma: no cover
    XGBClassifier = None


# ---------------------------------------------------------------------------
# Shared classifier suite
# ---------------------------------------------------------------------------

def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def make_classifiers(extra: bool = False) -> dict:
    """Probe family. By default a SINGLE linear probe (logistic regression) is used,
    so any difference between methods comes from the *representation*, not the
    classifier, and the linear-feature hypotheses stay testable. ``extra=True`` adds
    a non-linear XGBoost probe as a clearly-separated secondary ablation
    ("is there non-linear signal in the heads?")."""
    clfs = {"LogReg": make_logreg()}
    if extra and XGBClassifier is not None:
        clfs["XGBoost"] = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=5,
                                        n_jobs=4, eval_metric="logloss", verbosity=0)
    return clfs


def fit_suite(Xtr, ytr, Xvl, yvl, extra: bool = False) -> dict:
    """Fit the probe(s); pick the best by validation AUROC (a no-op with one probe)."""
    out = {"classifiers": {}, "val_auroc": {}, "n_features": int(Xtr.shape[1])}
    for name, clf in make_classifiers(extra).items():
        clf.fit(Xtr, ytr)
        s, _ = clf_scores(clf, Xvl)
        out["val_auroc"][name] = safe_auroc(yvl, s)
        out["classifiers"][name] = clf
    out["best"] = max(out["val_auroc"], key=lambda k: (out["val_auroc"][k]
                      if out["val_auroc"][k] == out["val_auroc"][k] else -1))
    return out


# ---------------------------------------------------------------------------
# FIT context shared by selectors and methods
# ---------------------------------------------------------------------------

@dataclass
class FitData:
    """Everything a selector or a method needs for one (model, seed, budget) fit.

    Activation tensors are produced once by the FIT encoder; ``heads`` is the
    selected head set for the current budget (each dict has ``layer, head, w`` and,
    for the AUROC ranker, ``auroc``). The model handles are only set when a causal
    selector (Ships) is in use.
    """
    acts_tr: Any                        # torch (N, L, H, d)
    y_tr: np.ndarray
    acts_vl: Any
    y_vl: np.ndarray
    hs_tr: Any                          # torch (N, L+1, hidden)
    hs_vl: Any
    num_layers: int
    head_dim: int
    heads: list[dict] = field(default_factory=list)
    circuit_cfg: Any = None
    extra_classifiers: bool = False     # add XGBoost ablation probe (off by default)
    # causal-selector handles (optional)
    model: Optional[Any] = None
    tok: Optional[Any] = None
    device: str = "cuda"
    harmful_texts: Optional[list] = None
    chat: bool = False
    encode_batch_size: int = 16
    # RAP's backward pass holds a full computation graph through every layer
    # simultaneously (unlike Ships/auroc_lda, which are forward-only) -- large
    # dense models (e.g. qwen72b) can OOM at the same batch size that's fine
    # for encoding/Ships. None = fall back to encode_batch_size (no behavior
    # change for 1B/3B/8B/gpt-oss, which never needed a smaller RAP batch).
    rap_batch_size: Optional[int] = None
    # Ships is forward-only, so it can safely use a MUCH larger batch than
    # encode_batch_size (unlike RAP's backward pass, above) -- material at
    # O(L*H) scale (gpt-oss-120b: 2304 heads), see h4s/selection/ships.py.
    # None = fall back to encode_batch_size (no change for smaller models).
    ships_batch_size: Optional[int] = None


# ---------------------------------------------------------------------------
# Method base class
# ---------------------------------------------------------------------------

class Method(ABC):
    name: str = "method"
    # "head" methods consume acts_dict; "resid" methods consume hs_dict
    space: str = "head"

    @abstractmethod
    def fit(self, fd: FitData) -> "Method":
        raise NotImplementedError

    def needed_head_layers(self) -> list[int]:
        return []

    def needed_hs_indices(self) -> list[int]:
        return []

    @abstractmethod
    def apply(self, acts_dict, hs_dict, y) -> list[dict]:
        """Return a list of prediction dicts (one per classifier variant):
        ``{detail, n_features, val_auroc, selected, scores, pred}``."""
        raise NotImplementedError

    @abstractmethod
    def to_state(self) -> dict:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_state(cls, state: dict) -> "Method":
        raise NotImplementedError

    # convenience: predictions list from a fitted classifier suite
    @staticmethod
    def _suite_predictions(suite: dict, X, detail_of=None) -> list[dict]:
        out = []
        for cname, clf in suite["classifiers"].items():
            s, pred = clf_scores(clf, X)
            out.append({"detail": detail_of(cname) if detail_of else cname,
                        "n_features": suite["n_features"],
                        "val_auroc": suite["val_auroc"][cname],
                        "selected": cname == suite["best"],
                        "scores": s, "pred": pred})
        return out
