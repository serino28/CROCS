"""FIT stage: sample, encode once, rank heads, fit every method per budget, save bundles.

For a given (model, seed) this:
  1. samples a balanced, diversity-aware train/val split (cached on disk),
  2. encodes all heads + hidden states once (FIT encoder),
  3. fits the budget-independent residual baselines (vanilla, arditi) once,
  4. computes a FULL head ranking for every active ranker (auroc_lda/ships/rap/carp)
     ONCE per seed -- ranking is budget-independent, only the top-K slice varies,
  5. for each head-budget (top-k%): slices each ranker's top-K, draws the
     ``randsafe`` control (K random heads excluded from every active ranker's
     extended top zone, replacing the old per-method decoy control), fits the
     head methods (concat, signature, circuit) on each, and writes one
     ``bundle.pt`` per (ranker, budget) -- ``randsafe`` gets its own bundle too,
     so it's steerable/probeable exactly like any real ranker.

The model must already be loaded by the orchestrator; nothing here loads/frees it.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch

from ..core import data as D
from ..core import sampling as SMP
from ..core import model_io as MIO
from ..core.logging_utils import get_logger, banner
from ..methods import make_method, FitData
from ..selection.auroc_lda import AurocLdaSelector
from ..selection.ships import ShipsSelector
from ..selection.rap import RapSelector
from ..selection.carp import CarpSelector
from ..selection.base import resolve_k, select_top, head_lda_w

log = get_logger("h4s.fit")

HEAD_METHODS = ("concat", "signature", "circuit")
RESID_METHODS = ("vanilla", "arditi")
RANDSAFE = "randsafe"   # pseudo-ranker: K random heads far from every real ranker's signal


def _sample(cfg, seed):
    dc = cfg.data
    cache_dir = os.path.join(cfg.results_root, "fit", "_sample_cache")
    os.makedirs(cache_dir, exist_ok=True)
    ck = (f"seed{seed}_tr{dc.train_per_class}_vl{dc.val_per_class}"
          f"_{dc.selection}_{dc.group_inner}_{dc.selection_space}")
    tr_p, vl_p = os.path.join(cache_dir, f"{ck}_train.pkl"), os.path.join(cache_dir, f"{ck}_val.pkl")
    if os.path.exists(tr_p) and os.path.exists(vl_p):
        log.info("FIT sample from cache (%s)", ck)
        return pd.read_pickle(tr_p), pd.read_pickle(vl_p)
    pool = D.load_training_pool()
    tr, vl = SMP.sample_train_val(pool, dc.train_per_class, dc.val_per_class, seed,
                                  dc.selection, dc.group_inner, dc.selection_space,
                                  cfg.device, dc.st_model, dc.selection_batch_size)
    tr.to_pickle(tr_p)
    vl.to_pickle(vl_p)
    log.info("FIT sample cached (%s)", ck)
    return tr, vl


def _ranking_cache_key(cfg) -> str:
    """Encodes every knob a ranking result actually depends on, so a stale
    checkpoint from a differently-configured run is never silently reused --
    any change here invalidates ALL cached rankings for this (model, seed)
    rather than risk serving a wrong one for one specific ranker."""
    return (f"tr{cfg.data.train_per_class}_vl{cfg.data.val_per_class}"
            f"_shrink{cfg.selection.lda_shrinkage}"
            f"_harmful{'-'.join(cfg.steering.ships_harmful)}_n{cfg.steering.n_per_dataset}"
            f"_poolmult{cfg.selection.carp_pool_mult}")


def _rank_one(name, fd, shrinkage, pool_size=None, auroc_ranked=None, rap_ranked=None):
    if name == "auroc_lda":
        return AurocLdaSelector(shrinkage=shrinkage).rank(fd)
    if name == "ships":
        return ShipsSelector(mask_type="mean").rank(fd)
    if name == "rap":
        return RapSelector(shrinkage=shrinkage).rank(fd)
    if name == "carp":
        return CarpSelector(pool_size=pool_size, shrinkage=shrinkage).rank(
            fd, auroc_ranked=auroc_ranked, rap_ranked=rap_ranked)
    raise ValueError(f"unknown ranker '{name}'")


def _randsafe_heads(rankings: dict, L: int, H: int, K: int, excl_mult: int, seed: int,
                    acts_tr, y_tr, shrinkage: float) -> list[dict]:
    """K random heads excluded from the union of every active ranker's top-(excl_mult*K)."""
    excluded = set()
    for ranked in rankings.values():
        for r in ranked[:min(excl_mult * K, len(ranked))]:
            excluded.add((r["layer"], r["head"]))
    all_heads = [(li, h) for li in range(L) for h in range(H)]
    pool = [hk for hk in all_heads if hk not in excluded]
    if len(pool) < K:
        log.warning("randsafe: only %d/%d heads survive exclusion (need %d) -- widening to all heads",
                    len(pool), len(all_heads), K)
        pool = all_heads
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=min(K, len(pool)), replace=False)
    chosen = [pool[i] for i in idx]
    log.info("randsafe: drew %d/%d heads, excluding %d heads within top-%dx of %d ranker(s)",
             len(chosen), len(pool), len(excluded), excl_mult, len(rankings))
    return [{"layer": li, "head": h, "score": 0.0,
            "w": head_lda_w(acts_tr, y_tr, li, h, shrinkage)} for li, h in chosen]


def run_fit(model, tok, cfg, spec, seed) -> list[str]:
    """Run the FIT stage; return the list of written bundle paths."""
    t0 = time.time()
    out_base = os.path.join(cfg.results_root, "fit", spec.short, f"seed{seed}")
    os.makedirs(out_base, exist_ok=True)
    banner(log, "FIT", spec.model_id, f"seed={seed}")

    # 1) sample + 2) encode once
    train_df, val_df = _sample(cfg, seed)
    y_tr = train_df.prompt_label.astype(int).values
    y_vl = val_df.prompt_label.astype(int).values
    log.info("FIT train=%d (pos=%d) val=%d (pos=%d)", len(y_tr), int(y_tr.sum()),
             len(y_vl), int(y_vl.sum()))
    acts_tr, hs_tr = MIO.encode_all_heads_and_hidden(model, tok, train_df.generation.tolist(),
                                                     cfg.device, cfg.encode_batch_size,
                                                     chat=cfg.chat, desc="ENC train")
    acts_vl, hs_vl = MIO.encode_all_heads_and_hidden(model, tok, val_df.generation.tolist(),
                                                     cfg.device, cfg.encode_batch_size,
                                                     chat=cfg.chat, desc="ENC val")
    L, H, d = MIO.get_num_layers(model), MIO.get_num_heads(model), MIO.get_head_dim(model)

    # base context (residual methods + selectors); harmful texts only if a
    # causal selector (Ships, RAP, CARP) needing model access is in use
    causal_selectors = {"ships", "rap", "carp"}
    harmful = (D.load_harmful(cfg.steering.ships_harmful, n=cfg.steering.n_per_dataset, seed=seed)
               if causal_selectors & set(cfg.selection.rankers) else None)
    base_fd = FitData(acts_tr=acts_tr, y_tr=y_tr, acts_vl=acts_vl, y_vl=y_vl,
                      hs_tr=hs_tr, hs_vl=hs_vl, num_layers=L, head_dim=d,
                      circuit_cfg=cfg.circuit, extra_classifiers=cfg.selection.extra_classifiers,
                      model=model, tok=tok, device=cfg.device, harmful_texts=harmful,
                      chat=cfg.chat, encode_batch_size=cfg.encode_batch_size,
                      rap_batch_size=cfg.rap_batch_size, ships_batch_size=cfg.ships_batch_size)

    # 3) residual baselines once (budget-independent)
    resid_states = {}
    for name in RESID_METHODS:
        resid_states[name] = make_method(name).fit(base_fd).to_state()

    # 4) rank ONCE per active ranker (budget-independent) -- CARP reuses
    # already-computed auroc_lda/rap rankings instead of recomputing them.
    # Each ranker's result is checkpointed to disk IMMEDIATELY once computed
    # (not just held in memory until every ranker + every budget's bundles are
    # written) -- SHIPS's O(L*H) cost can run for many hours on the largest
    # models (gpt-oss-120b projected ~14-24h even after batching it up), and
    # without this a timeout/crash during (or after) SHIPS would previously
    # discard EVERY ranking computed so far in the same process, including
    # already-finished, much cheaper ones like auroc_lda -- nothing was
    # written to disk until all rankings AND all budgets' bundles were done.
    # A resumed run for the same (model, seed) now skips any ranker whose
    # checkpoint already exists and matches the current config (see
    # _ranking_cache_key), recomputing only what's actually missing.
    ck_dir = os.path.join(out_base, "_ranking_cache")
    os.makedirs(ck_dir, exist_ok=True)
    ck_key = _ranking_cache_key(cfg)

    K_max = resolve_k(L, H, top_frac=max(cfg.selection.top_fracs))
    rankings: dict[str, list[dict]] = {}
    rank_time_s: dict[str, float] = {}
    # process "carp" last regardless of CLI order, so it can reuse already-computed
    # auroc_lda/rap rankings instead of silently recomputing RAP's forward+backward
    # pass a second time when the CLI happens to list carp before its prerequisites
    ranker_order = [r for r in cfg.selection.rankers if r != "carp"]
    if "carp" in cfg.selection.rankers:
        ranker_order.append("carp")
    for ranker in ranker_order:
        ck_path = os.path.join(ck_dir, f"{ranker}.pt")
        if os.path.exists(ck_path):
            cached = torch.load(ck_path, weights_only=False)
            if cached.get("cache_key") == ck_key:
                rankings[ranker] = cached["ranked"]
                rank_time_s[ranker] = cached["rank_time_s"]
                log.info("  [%s] head ranking loaded from checkpoint (was %.1fs, recompute skipped)",
                         ranker, rank_time_s[ranker])
                continue
            log.warning("  [%s] ranking checkpoint exists but config changed (key mismatch) "
                        "-- recomputing", ranker)

        t_rank = time.time()
        if ranker == "carp":
            pool_size = cfg.selection.carp_pool_mult * K_max
            ranked = _rank_one("carp", base_fd, cfg.selection.lda_shrinkage, pool_size=pool_size,
                               auroc_ranked=rankings.get("auroc_lda"), rap_ranked=rankings.get("rap"))
        else:
            ranked = _rank_one(ranker, base_fd, cfg.selection.lda_shrinkage)
        rankings[ranker] = ranked
        rank_time_s[ranker] = time.time() - t_rank
        log.info("  [%s] head ranking done in %.1fs", ranker, rank_time_s[ranker])
        torch.save({"ranked": ranked, "rank_time_s": rank_time_s[ranker], "cache_key": ck_key}, ck_path)
        log.info("  [%s] ranking checkpointed -> %s", ranker, ck_path)

    head_methods = tuple(m for m in HEAD_METHODS if m in cfg.selection.head_methods)

    def _fit_bundle(ranker_name: str, top: list[dict], frac: float, K: int, t_rank_s: float) -> str:
        methods = dict(resid_states)            # include vanilla/arditi in every bundle
        fd = FitData(acts_tr=acts_tr, y_tr=y_tr, acts_vl=acts_vl, y_vl=y_vl,
                     hs_tr=hs_tr, hs_vl=hs_vl, num_layers=L, head_dim=d, heads=top,
                     circuit_cfg=cfg.circuit, extra_classifiers=cfg.selection.extra_classifiers,
                     device=cfg.device)
        for name in head_methods:
            methods[name] = make_method(name).fit(fd).to_state()

        bundle = {
            "meta": {"model_id": spec.model_id, "short": spec.short, "seed": seed,
                     "num_layers": L, "num_heads": H, "head_dim": d,
                     "hidden_size": MIO.get_hidden_size(model), "ranker": ranker_name,
                     "ranker_time_s": t_rank_s,
                     "top_frac": frac, "top_k": K, "chat": cfg.chat,
                     "train_per_class": cfg.data.train_per_class,
                     "val_per_class": cfg.data.val_per_class,
                     "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
            "top_heads": [{"layer": int(h["layer"]), "head": int(h["head"]),
                           "score": float(h["score"]),
                           "auroc": float(h.get("auroc", float("nan"))),
                           "w": np.asarray(h["w"], np.float32)} for h in top],
            "methods": methods,
        }
        out_dir = os.path.join(out_base, ranker_name, f"frac{frac:g}")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "bundle.pt")
        torch.save(bundle, path)
        log.info("  [%s frac=%g K=%d] bundle saved | val: %s", ranker_name, frac, K,
                 {m: round(_best_val(s), 3) for m, s in methods.items()})
        return path

    # 5) per budget: slice each real ranker's top-K, draw randsafe, fit + save
    written = []
    for frac in cfg.selection.top_fracs:
        K = resolve_k(L, H, top_frac=frac)
        for ranker, ranked in rankings.items():
            written.append(_fit_bundle(ranker, select_top(ranked, K), frac, K, rank_time_s[ranker]))

        t_rs = time.time()
        randsafe_heads = _randsafe_heads(rankings, L, H, K, cfg.selection.randsafe_excl_mult, seed,
                                         acts_tr, y_tr, cfg.selection.lda_shrinkage)
        written.append(_fit_bundle(RANDSAFE, randsafe_heads, frac, K, time.time() - t_rs))

    log.info("[DONE] FIT %s seed%d | %d bundles in %.1fs | %s", spec.short, seed,
             len(written), time.time() - t0, MIO.gpu_mem_str(cfg.device))
    return written


def _best_val(state) -> float:
    """Best validation AUROC of a method state (for the FIT log)."""
    if "suite" in state:
        va = state["suite"]["val_auroc"]
        return max(va.values())
    return float(state.get("val_auroc", float("nan")))
