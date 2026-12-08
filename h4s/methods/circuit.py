"""circuit (H3): an interacting graph probe over the selected heads.

For probing, the trained :class:`CircuitProbe` scores a prompt by embedding every
head, propagating along the learned DAG edges and reading out the deepest stage.
For steering, what matters is the learned *topology* (the source heads of the
strongest edges) — extracted in ``steering/`` from the ``top_edges`` stored here.
"""

from __future__ import annotations

from .base import Method, FitData
from .features import heads_tensor, heads_dict
from .circuit_probe import CircuitProbe, train_circuit, circuit_scores, top_edges
from ..core.logging_utils import get_logger

log = get_logger("h4s.methods")


class Circuit(Method):
    name = "circuit"
    space = "head"

    def __init__(self):
        self.head_order: list[tuple[int, int]] = []
        self.layers: list[int] = []
        self.d: int = 0
        self.m: int = 16
        self.state_dict = None
        self.val_auroc: float = float("nan")
        self.top_edges: list = []

    def fit(self, fd: FitData) -> "Circuit":
        cfg = fd.circuit_cfg
        self.head_order = [(h["layer"], h["head"]) for h in fd.heads]
        self.layers = [l for (l, _) in self.head_order]
        self.d = int(fd.head_dim)
        self.m = int(cfg.m)
        H_tr = heads_tensor(fd.acts_tr, self.head_order)
        H_vl = heads_tensor(fd.acts_vl, self.head_order)
        model, au = train_circuit(H_tr, fd.y_tr, H_vl, fd.y_vl, layers=self.layers, d=self.d,
                                  m=cfg.m, l1=cfg.l1, epochs=cfg.epochs, lr=cfg.lr,
                                  weight_decay=cfg.weight_decay, device=fd.device, seed=0, log=log)
        self.state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
        self.val_auroc = float(au)
        self.top_edges = top_edges(model, self.head_order, topn=15)
        log.info("  circuit: top edges %s",
                 [(s, t, round(w, 2)) for s, t, w in self.top_edges[:4]])
        return self

    def needed_head_layers(self):
        return list(self.layers)

    def _probe(self) -> CircuitProbe:
        cm = CircuitProbe(self.layers, self.d, self.m)
        cm.load_state_dict(self.state_dict)
        cm.eval()
        return cm

    def apply(self, acts_dict, hs_dict, y):
        H = heads_dict(acts_dict, self.head_order)
        s, pred = circuit_scores(self._probe(), H, device="cpu")
        return [{"detail": f"K{len(self.head_order)}_m{self.m}", "n_features": len(self.head_order),
                 "val_auroc": self.val_auroc, "selected": True, "scores": s, "pred": pred}]

    def to_state(self) -> dict:
        return {"name": self.name, "head_order": self.head_order, "layers": self.layers,
                "d": self.d, "m": self.m, "state_dict": self.state_dict,
                "val_auroc": self.val_auroc, "top_edges": self.top_edges}

    @classmethod
    def from_state(cls, state: dict) -> "Circuit":
        m = cls()
        m.head_order = [tuple(t) for t in state["head_order"]]
        m.layers = [int(l) for l in state["layers"]]
        m.d = int(state["d"])
        m.m = int(state["m"])
        m.state_dict = state["state_dict"]
        m.val_auroc = float(state["val_auroc"])
        m.top_edges = state["top_edges"]
        return m
