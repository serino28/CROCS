"""signature (H2): one linear LDA direction per head -> K scalar features.

This is the central method: it tests whether a single linear direction per head
suffices. The per-head directions ``w`` (from the AUROC-LDA selector) are also the
primitive reused by the circuit's source-and-propagate steering.
"""

from __future__ import annotations

import numpy as np

from .base import Method, FitData, fit_suite
from .features import signature_from_tensor, signature_from_dict


class Signature(Method):
    name = "signature"
    space = "head"

    def __init__(self):
        self.heads: list[tuple[int, int]] = []
        self.ws: list[np.ndarray] = []
        self.suite: dict | None = None

    def fit(self, fd: FitData) -> "Signature":
        self.heads = [(h["layer"], h["head"]) for h in fd.heads]
        self.ws = [np.asarray(h["w"], np.float32).squeeze() for h in fd.heads]
        Xtr = signature_from_tensor(fd.acts_tr, fd.heads)
        Xvl = signature_from_tensor(fd.acts_vl, fd.heads)
        self.suite = fit_suite(Xtr, fd.y_tr, Xvl, fd.y_vl, extra=fd.extra_classifiers)
        return self

    def needed_head_layers(self):
        return [l for (l, _) in self.heads]

    def apply(self, acts_dict, hs_dict, y):
        X = signature_from_dict(acts_dict, self.heads, self.ws)
        return self._suite_predictions(self.suite, X)

    def to_state(self) -> dict:
        return {"name": self.name, "heads": self.heads, "ws": self.ws, "suite": self.suite}

    @classmethod
    def from_state(cls, state: dict) -> "Signature":
        m = cls()
        m.heads = [tuple(t) for t in state["heads"]]
        m.ws = [np.asarray(w, np.float32) for w in state["ws"]]
        m.suite = state["suite"]
        return m
