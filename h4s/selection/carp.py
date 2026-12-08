"""CARP selector — Correlation-gated Attribution-Reranked Probe.

A hybrid of auroc_lda (H2) and RAP (H3): auroc_lda's per-head AUROC and RAP's
per-head causal attribution live on incommensurable scales (a bounded [0.5,1]
statistic vs. an unnormalised real-valued gradient attribution), so CARP does
not combine them into a single score. Instead it uses a candidate-pool-then-
rerank scheme:

    1. Rank ALL heads by auroc_lda (correlational signal).
    2. Take the top ``pool_size`` candidates (a generous multiple of the
       largest head-budget this run will ever slice at -- see below).
    3. Re-sort *only that pool* by RAP's causal attribution score.
    4. Heads outside the pool keep their original auroc_lda order, appended
       after the reranked pool.

This produces ONE full ranking, consistent for every budget the pipeline will
ever slice from it (:func:`~h4s.selection.base.select_top` just takes a
prefix): as long as ``pool_size`` is computed from the LARGEST top_frac in use
this run, top-K for any smaller frac is automatically a prefix of the
RAP-reranked pool, so nothing needs to be recomputed per budget -- same
"rank once per seed, slice per frac" contract every other selector satisfies.

The caller (``h4s.eval.fit``) is responsible for sizing ``pool_size`` as
``carp_pool_mult * K_max`` where ``K_max`` is resolved from
``max(cfg.selection.top_fracs)``, since only it knows the full budget sweep.

When auroc_lda and/or RAP are *also* being fit as standalone rankers in the
same run (our usual scope: comparing auroc_lda, ships, rap, carp together),
the caller should pass their already-computed full rankings in via
``auroc_ranked=``/``rap_ranked=`` to avoid recomputing RAP's forward+backward
pass a second time -- ``rank()`` only falls back to computing them itself
when used standalone (e.g. in tests).
"""

from __future__ import annotations

from .auroc_lda import AurocLdaSelector
from .base import Selector, head_lda_w, log
from .rap import RapSelector


class CarpSelector(Selector):
    """auroc_lda ranks all heads; RAP reranks the top ``pool_size`` candidates
    by causal attribution; heads outside the pool keep their auroc_lda order."""

    name = "carp"

    def __init__(self, pool_size: int, shrinkage: float = 1e-2):
        self.pool_size = pool_size
        self.shrinkage = shrinkage

    def rank(self, ctx, auroc_ranked=None, rap_ranked=None) -> list[dict]:
        auroc_ranked = auroc_ranked or AurocLdaSelector(shrinkage=self.shrinkage).rank(ctx)
        rap_ranked = rap_ranked or RapSelector(shrinkage=self.shrinkage).rank(ctx)
        rap_score = {(r["layer"], r["head"]): r["score"] for r in rap_ranked}

        pool_size = min(self.pool_size, len(auroc_ranked))
        pool, tail = auroc_ranked[:pool_size], auroc_ranked[pool_size:]

        reranked_pool = sorted(pool, key=lambda r: rap_score[(r["layer"], r["head"])], reverse=True)
        ranked = reranked_pool + tail

        # synthetic monotonically-decreasing score matching final position --
        # select_top() only slices, it does not re-sort, so this is for
        # logging/introspection, not correctness.
        n = len(ranked)
        out = []
        for i, r in enumerate(ranked):
            out.append({"layer": r["layer"], "head": r["head"], "score": float(n - i),
                       "w": head_lda_w(ctx.acts_tr, ctx.y_tr, r["layer"], r["head"], self.shrinkage)})
        log.info("CARP: auroc_lda pool=%d/%d reranked by RAP attribution, %d tail heads kept in "
                 "auroc_lda order", pool_size, len(auroc_ranked), len(tail))
        return out
