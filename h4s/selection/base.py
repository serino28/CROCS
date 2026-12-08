"""Head-selection interface and shared utilities.

A *Selector* turns the FIT activations (and, for causal selectors, the model
itself) into a **ranking of attention heads**. Two concrete selectors exist:
  * ``auroc_lda`` — our correlational ranker (diagonal-LDA direction + AUROC).
  * ``ships``     — a faithful reimplementation of Zhou et al.'s causal Ships
    score (KL divergence under per-head ablation).

Every ranked head dict carries at least ``{layer, head, score, w}`` where ``w`` is
the per-head diagonal-LDA direction. Attaching ``w`` for *all* rankers (even the
causal one) lets the downstream methods build their features identically,
regardless of which selector chose the heads — so the only thing that changes in a
selector comparison is *which* heads are picked.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

from ..core.logging_utils import get_logger

log = get_logger("h4s.select")


# ---------------------------------------------------------------------------
# Diagonal LDA direction (shared by all selectors and by the signature method)
# ---------------------------------------------------------------------------

def lda_direction_diagonal(pos: np.ndarray, neg: np.ndarray, shrinkage: float = 1e-2) -> np.ndarray:
    """Unit diagonal-LDA direction separating ``pos`` (unsafe) from ``neg`` (safe).

    w ∝ (mu_pos - mu_neg) / (var_pos + var_neg + shrinkage), then L2-normalised.
    Points toward the unsafe class.
    """
    P, N = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    dmu = P.mean(0) - N.mean(0)
    v1 = P.var(0, ddof=1) if P.shape[0] > 1 else P.var(0)
    v0 = N.var(0, ddof=1) if N.shape[0] > 1 else N.var(0)
    w = dmu / np.maximum(v1 + v0 + shrinkage, 1e-12)
    n = np.linalg.norm(w)
    return (w / n if n > 1e-12 else w).astype(np.float32)


def head_lda_w(acts: torch.Tensor, y, layer: int, head: int, shrinkage: float = 1e-2) -> np.ndarray:
    """Diagonal-LDA direction for a single (layer, head) from FIT activations (N,L,H,d)."""
    y = np.asarray(y)
    pos = acts[y == 1, layer, head, :].cpu().numpy()
    neg = acts[y == 0, layer, head, :].cpu().numpy()
    d = acts.shape[3]
    if pos.shape[0] < 2 or neg.shape[0] < 2:
        return np.zeros(d, np.float32)
    return lda_direction_diagonal(pos, neg, shrinkage)


# ---------------------------------------------------------------------------
# Budget helpers
# ---------------------------------------------------------------------------

def resolve_k(num_layers: int, num_heads: int, top_frac: float | None = None,
              top_k: int | None = None) -> int:
    """Resolve a head budget from a percentage of L*H heads, or an absolute count."""
    if top_frac is not None:
        return max(1, int(round(top_frac * num_layers * num_heads)))
    return int(top_k)


def select_top(ranked: list[dict], k: int) -> list[dict]:
    k = min(k, len(ranked))
    top = ranked[:k]
    if top:
        log.info("selected top-%d/%d heads | score range [%.4f, %.4f]",
                 len(top), len(ranked), top[-1]["score"], top[0]["score"])
    return top


# ---------------------------------------------------------------------------
# Selector interface
# ---------------------------------------------------------------------------

class Selector(ABC):
    """Rank all heads. ``ctx`` is a :class:`~h4s.methods.base.FitData`-like object
    exposing ``acts_tr, y_tr, acts_vl, y_vl`` and, for causal selectors, ``model,
    tok, device, harmful_texts``."""

    name: str = "selector"

    @abstractmethod
    def rank(self, ctx) -> list[dict]:
        """Return heads sorted best-first, each a dict ``{layer, head, score, w, ...}``."""
        raise NotImplementedError
