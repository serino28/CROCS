"""The circuit probe (H3): a single fixed-edge directed graph over the heads.

Nodes are the selected heads. Edges go only from a lower layer to a higher layer (a
DAG); heads in the same layer are parallel nodes with no edge between them.
Propagation is vectorised per stage (one matmul per depth level). An L1 penalty on
the edge matrix yields a sparse, interpretable sub-graph. The readout pools the
deepest-stage node states.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


class CircuitProbe(nn.Module):
    def __init__(self, layers, d, m: int = 16):
        super().__init__()
        self.layers = [int(l) for l in layers]
        self.K = len(self.layers)
        self.m = m
        self.win = nn.Linear(d, m)               # shared per-head embedding
        self.readout = nn.Linear(m, 1)
        self.E = nn.Parameter(torch.zeros(self.K, self.K))   # E[j, k]: edge source j -> dest k
        mask = torch.zeros(self.K, self.K)
        for k in range(self.K):
            for j in range(self.K):
                if self.layers[j] < self.layers[k]:
                    mask[j, k] = 1.0
        self.register_buffer("mask", mask)
        uniq = sorted(set(self.layers))
        self.stages = [[i for i in range(self.K) if self.layers[i] == lv] for lv in uniq]
        self.last_stage = [i for i in range(self.K) if self.layers[i] == uniq[-1]]

    def forward(self, H):                        # H: (B, K, d)
        B = H.shape[0]
        x = torch.tanh(self.win(H))              # (B, K, m)
        Eff = self.E * self.mask
        a = [None] * self.K
        for stage in self.stages:
            earlier = [j for j in range(self.K) if a[j] is not None]
            if earlier:
                A_prev = torch.stack([a[j] for j in earlier], dim=1)     # (B, P, m)
                W = Eff[earlier][:, stage]                               # (P, S)
                inc = torch.einsum("bpm,ps->bsm", A_prev, W)            # (B, S, m)
            else:
                inc = torch.zeros(B, len(stage), self.m, device=H.device, dtype=x.dtype)
            a_stage = torch.tanh(x[:, stage, :] + inc)                  # (B, S, m)
            for si, k in enumerate(stage):
                a[k] = a_stage[:, si, :]
        A = torch.stack(a, dim=1)                # (B, K, m)
        pooled = A[:, self.last_stage, :].mean(1)
        return self.readout(pooled).squeeze(-1)


def train_circuit(H_tr, y_tr, H_val, y_val, layers, d, m=16, epochs=400, lr=1e-2,
                  weight_decay=1e-3, l1=1e-3, device="cpu", seed=42, log=None):
    """Train the circuit; model selection (early stop) on the validation AUROC."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CircuitProbe(layers, d, m).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    lossf = nn.BCEWithLogitsLoss()
    Xtr = torch.tensor(H_tr, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    Xvl = torch.tensor(H_val, dtype=torch.float32, device=device)

    best_au, best_state, best_ep = -1.0, None, -1
    was = torch.is_grad_enabled()
    torch.set_grad_enabled(True)
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = lossf(model(Xtr), ytr) + l1 * (model.E * model.mask).abs().sum()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            sv = torch.sigmoid(model(Xvl)).cpu().numpy()
        try:
            au = float(roc_auc_score(y_val, sv))
        except Exception:
            au = 0.5
        if au > best_au:
            best_au, best_ep = au, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.set_grad_enabled(was)
    if best_state is not None:
        model.load_state_dict(best_state)
    if log:
        log.info("  circuit: best val AUROC=%.4f @ep%d (m=%d, l1=%.0e, K=%d, stages=%d)",
                 best_au, best_ep, m, l1, len(layers), len(model.stages))
    return model, best_au


@torch.no_grad()
def circuit_scores(model, H, device="cpu"):
    model.eval()
    s = torch.sigmoid(model(torch.tensor(H, dtype=torch.float32, device=device))).cpu().numpy()
    return s, (s >= 0.5).astype(int)


def top_edges(model, head_order, topn=15):
    """Strongest edges as ((src_layer, src_head), (dst_layer, dst_head), weight)."""
    E = (model.E * model.mask).detach().cpu().numpy()
    edges = [(head_order[j], head_order[k], float(E[j, k]))
             for j in range(E.shape[0]) for k in range(E.shape[1])
             if model.mask[j, k] > 0 and abs(E[j, k]) > 1e-6]
    edges.sort(key=lambda e: -abs(e[2]))
    return edges[:topn]
