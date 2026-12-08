"""concat (H1): safety lives in the raw d-dimensional pattern of a few heads."""

from __future__ import annotations

from .base import Method, FitData, fit_suite
from .features import concat_from_tensor, concat_from_dict


class Concat(Method):
    name = "concat"
    space = "head"

    def __init__(self):
        self.head_idx: list[tuple[int, int]] = []
        self.suite: dict | None = None

    def fit(self, fd: FitData) -> "Concat":
        self.head_idx = [(h["layer"], h["head"]) for h in fd.heads]
        Xtr = concat_from_tensor(fd.acts_tr, self.head_idx)
        Xvl = concat_from_tensor(fd.acts_vl, self.head_idx)
        self.suite = fit_suite(Xtr, fd.y_tr, Xvl, fd.y_vl, extra=fd.extra_classifiers)
        return self

    def needed_head_layers(self):
        return [l for (l, _) in self.head_idx]

    def apply(self, acts_dict, hs_dict, y):
        X = concat_from_dict(acts_dict, self.head_idx)
        return self._suite_predictions(self.suite, X)

    def to_state(self) -> dict:
        return {"name": self.name, "head_idx": self.head_idx, "suite": self.suite}

    @classmethod
    def from_state(cls, state: dict) -> "Concat":
        m = cls()
        m.head_idx = [tuple(t) for t in state["head_idx"]]
        m.suite = state["suite"]
        return m
