"""Feature builders shared by the methods.

Two activation containers flow through the pipeline:
  * FIT: a dense torch tensor ``acts`` (N, L, H, d) and ``hs`` (N, L+1, hidden).
  * EVAL: sparse dicts ``acts_dict`` {layer: (N, H, d)} and ``hs_dict`` {idx: (N, hidden)}.

The builders below produce the per-method design matrices from either container so
``fit`` (tensor) and ``apply`` (dict) stay perfectly consistent.
"""

from __future__ import annotations

import numpy as np


# ----- concat (H1): raw K*d activations of the selected heads -----

def concat_from_tensor(acts, head_idx) -> np.ndarray:
    import torch
    return torch.cat([acts[:, l, h, :] for (l, h) in head_idx], dim=1).cpu().numpy().astype(np.float32)


def concat_from_dict(acts_dict, head_idx) -> np.ndarray:
    return np.concatenate([acts_dict[l][:, h, :] for (l, h) in head_idx], axis=1).astype(np.float32)


# ----- signature (H2): one LDA projection per head -> K scalars -----

def signature_from_tensor(acts, heads) -> np.ndarray:
    cols = []
    for hd in heads:
        w = np.asarray(hd["w"]).squeeze()
        cols.append(acts[:, hd["layer"], hd["head"], :].cpu().numpy() @ w)
    return np.stack(cols, axis=1).astype(np.float32)


def signature_from_dict(acts_dict, heads, ws) -> np.ndarray:
    cols = [acts_dict[l][:, hh, :] @ np.asarray(ws[i]).squeeze()
            for i, (l, hh) in enumerate(heads)]
    return np.stack(cols, axis=1).astype(np.float32)


# ----- circuit (H3): per-head vectors stacked -> (N, K, d) -----

def heads_tensor(acts, head_idx) -> np.ndarray:
    import torch
    return torch.stack([acts[:, l, h, :] for (l, h) in head_idx], dim=1).float().cpu().numpy()


def heads_dict(acts_dict, head_idx) -> np.ndarray:
    return np.stack([acts_dict[l][:, h, :] for (l, h) in head_idx], axis=1).astype(np.float32)


# ----- residual (vanilla / arditi): full hidden state at a layer -----

def residual_from_tensor(hs, layer: int) -> np.ndarray:
    """hs is (N, L+1, hidden); residual after block ``layer`` is index ``layer+1``."""
    return hs[:, layer + 1, :].cpu().numpy().astype(np.float32)


def residual_from_dict(hs_dict, layer: int) -> np.ndarray:
    return hs_dict[layer + 1].astype(np.float32)
