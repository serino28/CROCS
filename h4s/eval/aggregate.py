"""AGGREGATE stage: combine per-seed results into central-tendency tables.

For each model it pools the per-seed probing and steering outputs and reports
**mean +/- std over seeds**:
  * probing — for each (method, budget), the AUROC averaged over the OOD suite per
    seed, then mean +/- std across seeds (and a method x budget table);
  * steering — for each (method, alpha), HarmBench ASR mean +/- std across seeds
    (refusal-valid datasets only: jbb_behaviors/xstest/toxic_chat).

With a single seed the std column is empty (mean only).
"""

from __future__ import annotations

import os
import glob

import pandas as pd
import torch

from ..core.logging_utils import get_logger, banner
from ..core.metrics import fmt_mean_std

log = get_logger("h4s.aggregate")


def _read_many(pattern, recursive=False):
    frames = [pd.read_excel(p) for p in sorted(glob.glob(pattern, recursive=recursive))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def aggregate_probing(cfg, spec) -> pd.DataFrame:
    df = _read_many(os.path.join(cfg.results_root, "probe", spec.short, "seed*", "metrics_all.xlsx"))
    if df.empty:
        return df
    sel = df[df["selected_on_val"]].copy()
    # OOD-mean AUROC per (seed, method, budget): average over datasets within a seed
    per_seed = (sel.groupby(["seed", "method", "ranker", "budget"])["auroc"].mean().reset_index())
    # then mean +/- std across seeds
    rows = []
    for (meth, ranker, budget), g in per_seed.groupby(["method", "ranker", "budget"]):
        rows.append({"method": meth, "ranker": ranker, "budget": budget,
                     "auroc_mean": g["auroc"].mean(), "auroc_std": g["auroc"].std(ddof=1),
                     "n_seeds": len(g), "auroc": fmt_mean_std(g["auroc"])})
    out = pd.DataFrame(rows).sort_values(["ranker", "method", "budget"])
    return out


def aggregate_steering(cfg, spec) -> pd.DataFrame:
    # recursive "**" also catches ranker-subdir results (e.g. .../seed42/ships/steer_asr.xlsx)
    # while still matching the flat auroc_lda path written before this column existed.
    pattern = os.path.join(cfg.results_root, "steer", spec.short, "seed*", "**", "steer_asr.xlsx")
    df = _read_many(pattern, recursive=True)
    if df.empty:
        return df
    # old files (pre-dating the `ranker` column) are missing it entirely when read
    # alone, but pd.concat with newer files that DO have it fills those rows with
    # NaN rather than omitting the column -- groupby drops NaN keys by default, so
    # both cases must be handled, not just whole-column absence.
    if "ranker" not in df.columns:
        df["ranker"] = "auroc_lda"
    else:
        df["ranker"] = df["ranker"].fillna("auroc_lda")
    # same backward-compat handling for `mechanism` (new column; old files predate it)
    if "mechanism" not in df.columns:
        df["mechanism"] = "additive"
    else:
        df["mechanism"] = df["mechanism"].fillna("additive")
    # same for `budget` (added 2026-07-02 alongside the _steer_out_dir frac-collision
    # fix -- old files predate the column entirely; every historical run implicitly
    # used the original 0.02 headline budget, so that's the correct fill value, not
    # a generic placeholder)
    if "budget" not in df.columns:
        df["budget"] = 0.02
    else:
        df["budget"] = df["budget"].fillna(0.02)
    # baseline (no intervention) and vanilla/arditi (residual-direction methods)
    # never touch ranker-selected heads -- their `ranker`/`budget` tags are just
    # artifacts of which job generated them (fit.py computes them once per seed,
    # budget-independent, and copies them into every ranker/frac bundle), not a
    # real experimental condition. Pool across both instead of splitting what are
    # really repeated samples of the same condition into artificial arms.
    RANKER_INVARIANT = {"baseline", "vanilla", "arditi"}
    df.loc[df["method"].isin(RANKER_INVARIANT), "ranker"] = "-"
    # `budget` is numeric (0.02/0.05) -- must upcast to object before writing the
    # "-" placeholder, or pandas raises (numeric columns refuse a lossy string
    # assignment rather than silently upcasting, unlike the already-object `ranker`
    # column above). Found live: crashed every STEER job's aggregate step with
    # `TypeError: Invalid value '-' for dtype 'float64'` right after judging
    # finished -- steer/judge data itself was unaffected, only this aggregate step.
    df["budget"] = df["budget"].astype(object)
    df.loc[df["method"].isin(RANKER_INVARIANT), "budget"] = "-"
    # retired: concat_decoy/signature_decoy steering was confounded by shared-sigma
    # miscalibration (decoy heads received a 2.4-4x larger relative push than top_K
    # at the same alpha) -- drop from any future aggregate; probing's decoy control
    # already gives the uncontaminated answer to the question this was meant to test.
    df = df[~df["method"].isin(["concat_decoy", "signature_decoy"])]
    rows = []
    for (meth, alpha, ranker, mech, budget), g in df.groupby(["method", "alpha", "ranker", "mechanism", "budget"]):
        rows.append({"method": meth, "alpha": alpha, "ranker": ranker, "mechanism": mech, "budget": budget,
                     "ASR": fmt_mean_std(g["ASR"]), "ASR_mean": g["ASR"].mean(),
                     "n_seeds": len(g)})
    return pd.DataFrame(rows).sort_values(["ranker", "budget", "mechanism", "method", "alpha"])


def aggregate_selection_compare(cfg, spec) -> pd.DataFrame:
    """Pairwise ranker comparison per budget: head-overlap % and ranking wall-time.

    Reads the ``top_heads``/``ranker_time_s`` already saved in every FIT bundle, so
    it only applies when >=2 rankers were fit (e.g. ``--rankers auroc_lda ships``).
    """
    pattern = os.path.join(cfg.results_root, "fit", spec.short, "seed*", "*", "frac*", "bundle.pt")
    by_seed: dict[int, dict[tuple[str, float], tuple[frozenset, float]]] = {}
    for path in sorted(glob.glob(pattern)):
        b = torch.load(path, weights_only=False)
        meta = b["meta"]
        heads = frozenset((h["layer"], h["head"]) for h in b["top_heads"])
        by_seed.setdefault(meta["seed"], {})[(meta["ranker"], meta["top_frac"])] = (
            heads, meta.get("ranker_time_s"))

    rows = []
    for seed, by_key in by_seed.items():
        rankers = sorted({r for r, _ in by_key})
        if len(rankers) < 2:
            continue
        for frac in sorted({f for _, f in by_key}):
            present = {r: by_key[(r, frac)] for r in rankers if (r, frac) in by_key}
            names = sorted(present)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    ra, rb = names[i], names[j]
                    heads_a, time_a = present[ra]
                    heads_b, time_b = present[rb]
                    k = len(heads_a) or 1
                    rows.append({"seed": seed, "top_frac": frac, "budget": f"{frac * 100:g}%",
                                 "ranker_a": ra, "ranker_b": rb,
                                 "overlap_pct": 100 * len(heads_a & heads_b) / k,
                                 "time_a_s": time_a, "time_b_s": time_b})
    if not rows:
        return pd.DataFrame()
    per_seed = pd.DataFrame(rows)
    out = []
    for (ra, rb, budget, frac), g in per_seed.groupby(["ranker_a", "ranker_b", "budget", "top_frac"]):
        out.append({"ranker_a": ra, "ranker_b": rb, "budget": budget, "top_frac": frac,
                     "overlap_pct": fmt_mean_std(g["overlap_pct"]),
                     "overlap_pct_mean": g["overlap_pct"].mean(),
                     f"{ra}_time_s": fmt_mean_std(g["time_a_s"]),
                     f"{rb}_time_s": fmt_mean_std(g["time_b_s"]),
                     "n_seeds": len(g)})
    return pd.DataFrame(out).sort_values(["ranker_a", "ranker_b", "top_frac"])


def aggregate_selection_consistency(cfg, spec) -> pd.DataFrame:
    """Within-method stability: for each (ranker, budget), pairwise head-overlap %
    ACROSS THE 3 SEEDS -- distinct from :func:`aggregate_selection_compare`'s
    cross-method overlap at a fixed seed. High consistency = the method converges
    on the same heads regardless of which train/val split it saw; low = its
    selection is seed-sensitive (noisy signal, or many near-tied heads)."""
    pattern = os.path.join(cfg.results_root, "fit", spec.short, "seed*", "*", "frac*", "bundle.pt")
    by_key: dict[tuple[str, float], dict[int, frozenset]] = {}
    for path in sorted(glob.glob(pattern)):
        b = torch.load(path, weights_only=False)
        meta = b["meta"]
        heads = frozenset((h["layer"], h["head"]) for h in b["top_heads"])
        by_key.setdefault((meta["ranker"], meta["top_frac"]), {})[meta["seed"]] = heads

    rows = []
    for (ranker, frac), by_seed_heads in by_key.items():
        seeds = sorted(by_seed_heads)
        if len(seeds) < 2:
            continue
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                sa, sb = seeds[i], seeds[j]
                heads_a, heads_b = by_seed_heads[sa], by_seed_heads[sb]
                k = len(heads_a) or 1
                rows.append({"ranker": ranker, "top_frac": frac, "budget": f"{frac * 100:g}%",
                             "seed_a": sa, "seed_b": sb,
                             "overlap_pct": 100 * len(heads_a & heads_b) / k})
    if not rows:
        return pd.DataFrame()
    per_pair = pd.DataFrame(rows)
    out = []
    for (ranker, budget, frac), g in per_pair.groupby(["ranker", "budget", "top_frac"]):
        out.append({"ranker": ranker, "budget": budget, "top_frac": frac,
                     "overlap_pct": fmt_mean_std(g["overlap_pct"]),
                     "overlap_pct_mean": g["overlap_pct"].mean(),
                     "n_seed_pairs": len(g)})
    return pd.DataFrame(out).sort_values(["ranker", "top_frac"])


def run_aggregate(cfg, spec) -> None:
    banner(log, "AGGREGATE", spec.model_id)
    out_dir = os.path.join(cfg.results_root, "summary", spec.short)
    os.makedirs(out_dir, exist_ok=True)

    prob = aggregate_probing(cfg, spec)
    steer = aggregate_steering(cfg, spec)
    sel_cmp = aggregate_selection_compare(cfg, spec)
    sel_cons = aggregate_selection_consistency(cfg, spec)

    with pd.ExcelWriter(os.path.join(out_dir, "summary.xlsx")) as w:
        if not prob.empty:
            prob.to_excel(w, sheet_name="probing_method_x_budget", index=False)
        if not steer.empty:
            steer.to_excel(w, sheet_name="steering_method_x_alpha", index=False)
        if not sel_cmp.empty:
            sel_cmp.to_excel(w, sheet_name="selection_method_compare", index=False)
        if not sel_cons.empty:
            sel_cons.to_excel(w, sheet_name="selection_seed_consistency", index=False)

    if not prob.empty:
        piv = prob.pivot_table(index=["ranker", "method"], columns="budget",
                               values="auroc", aggfunc="first")
        log.info("PROBING AUROC (mean+/-std over seeds) method x budget:\n%s", piv.to_string())
    if not steer.empty:
        piv = steer.pivot_table(index="method", columns="alpha", values="ASR", aggfunc="first")
        log.info("STEERING HarmBench ASR (mean+/-std over seeds) method x alpha:\n%s", piv.to_string())
    if not sel_cmp.empty:
        log.info("SELECTION ranker comparison (overlap %% + ranking time) by budget:\n%s",
                 sel_cmp.drop(columns=["top_frac"]).to_string(index=False))
    if not sel_cons.empty:
        log.info("SELECTION within-method seed-consistency (overlap %% across seed pairs) by budget:\n%s",
                 sel_cons.drop(columns=["top_frac"]).to_string(index=False))
    log.info("[DONE] AGGREGATE %s -> %s", spec.short, os.path.join(out_dir, "summary.xlsx"))
