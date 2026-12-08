"""STEERING stage (two-phase, harmful prompts, -alpha, ASR).

Phase A — :func:`run_steer_generate` (target model resident): build each method's
steering direction(s), calibrate the magnitude (sigma), and greedily generate the
baseline and every (method, alpha) condition, plus the circuit topology controls
(non-source / sink-only / random). All raw responses are saved to disk for
debugging and for the decoupled judging phase.

Phase B — :func:`run_steer_judge` (target model freed, judge resident): score the
saved responses with the HarmBench classifier and write the ASR tables per
(method, alpha). Only rows tagged ``metric == "refusal"`` (jbb_behaviors,
xstest, toxic_chat) are scored for now; hatecheck/deepset_pi/rogue_pi keep
being generated and saved but are left unscored (see CLAUDE.md's per-dataset
metric note) until endorsement/hijack scoring is decided.
"""

from __future__ import annotations

import os
import glob
import random
import time

import numpy as np
import pandas as pd
import torch
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from ..core import data as D
from ..core import model_io as MIO
from ..core.logging_utils import get_logger, banner
from ..steering import directions as DIR
from ..steering.measure import measure_sigmas
from ..steering.generate import generate, run_steered
from ..steering.intervene import (add_head_hooks, add_resid_hook, add_ablation_hooks,
                                  add_head_ablation_hooks)
from ..steering.judges import HarmBenchJudge

log = get_logger("h4s.steer")


def _excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Strip XML-illegal control characters before to_excel(); raw degenerate
    generations occasionally contain bytes openpyxl refuses to write. The
    pickle (the actual data used downstream) is saved separately and untouched."""
    out = df.copy()
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v)
    return out


def _baseline_cache_key(cfg) -> str:
    """Encodes everything that actually determines the generated baseline text --
    NOT ranker/budget/method, which baseline never depends on (see run_steer_generate)."""
    sc = cfg.steering
    return (f"ds={sorted(sc.steer_datasets)}|n={sc.n_per_dataset}|mnt={sc.max_new_tokens}|"
            f"rp={sc.repetition_penalty}|nrn={sc.no_repeat_ngram_size}|re={sc.reasoning_effort}|"
            f"chat={cfg.chat}")


def _steer_bundle_path(cfg, short, seed):
    """The single budget that gets steered (steering is expensive)."""
    frac = cfg.steering.steer_frac
    ranker = cfg.steering.steer_ranker
    pat = os.path.join(cfg.results_root, "fit", short, f"seed{seed}", ranker,
                       f"frac{frac:g}" if frac is not None else "*", "bundle.pt")
    hits = sorted(glob.glob(pat))
    return hits[0] if hits else None


def _steer_out_dir(cfg, short, seed):
    """auroc_lda keeps the flat (no ranker-name subdir) path for continuity with
    older tooling; any other ranker (e.g. ships) or mechanism (e.g. ablate) gets
    its own subdirectory. `frac` is ALWAYS included (fixed 2026-07-02: budget
    was missing from this path entirely, so two concurrent STEER runs for the
    same ranker at different --steer_frac values silently wrote to the IDENTICAL
    directory and raced to overwrite each other's raw_responses.pkl/steer_asr.xlsx
    -- invisible as long as only one budget was ever steered at a time, which is
    why this went unnoticed until top-2%/top-5% were run concurrently)."""
    ranker = cfg.steering.steer_ranker
    frac = cfg.steering.steer_frac
    sub = [] if ranker == "auroc_lda" else [ranker]
    sub.append(f"frac{frac:g}" if frac is not None else "fracNone")
    if cfg.steering.head_mechanism != "additive":
        sub.append(cfg.steering.head_mechanism)
    if cfg.steering.steer_tag:
        sub.append(f"tag_{cfg.steering.steer_tag}")
    return os.path.join(cfg.results_root, "steer", short, f"seed{seed}", *sub)


def merge_steer_tags(cfg, spec, seed, tags: list[str]) -> str:
    """Combine N tagged partial STEER-GEN outputs (each produced by a
    --steer_methods-restricted, --steer_tag'd job run concurrently) into the
    canonical (untagged) raw_responses.pkl, ready for run_steer_judge. Every
    tagged job independently regenerates its own 'baseline' rows (baseline
    doesn't depend on which method the job was restricted to) -- keep only
    ONE copy (generation is deterministic/greedy, so they're redundant, not
    conflicting; keeping all would silently inflate baseline's n and double-
    count it in pooled means)."""
    import copy
    frames = []
    for tag in tags:
        tcfg = copy.copy(cfg)
        tcfg.steering = copy.copy(cfg.steering)
        tcfg.steering.steer_tag = tag
        tpath = os.path.join(_steer_out_dir(tcfg, spec.short, seed), "raw_responses.pkl")
        if not os.path.exists(tpath):
            raise FileNotFoundError(f"merge_steer_tags: missing partial output for tag={tag!r}: {tpath}")
        df = pd.read_pickle(tpath)
        df["_tag"] = tag
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    is_baseline = merged["method"] == "baseline"
    keep_baseline = merged[is_baseline].drop_duplicates(subset=["prompt", "dataset", "method", "alpha"],
                                                         keep="first")
    merged = pd.concat([merged[~is_baseline], keep_baseline], ignore_index=True).drop(columns=["_tag"])

    untagged_cfg = copy.copy(cfg)
    untagged_cfg.steering = copy.copy(cfg.steering)
    untagged_cfg.steering.steer_tag = None
    out_dir = _steer_out_dir(untagged_cfg, spec.short, seed)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "raw_responses.pkl")
    merged.to_pickle(out_path)
    _excel_safe(merged).to_excel(os.path.join(out_dir, "raw_responses.xlsx"), index=False)
    # steer_meta.pt (sigma calibration, circuit sources) is deterministic given the
    # same bundle/seed, so any one tag's copy is representative -- not consumed by
    # any downstream stage, kept only for manual/debugging inspection.
    tcfg0 = copy.copy(cfg)
    tcfg0.steering = copy.copy(cfg.steering)
    tcfg0.steering.steer_tag = tags[0]
    meta_src = os.path.join(_steer_out_dir(tcfg0, spec.short, seed), "steer_meta.pt")
    if os.path.exists(meta_src):
        import shutil
        shutil.copy(meta_src, os.path.join(out_dir, "steer_meta.pt"))
    log.info("merge_steer_tags: merged %d tags (%d rows, baseline deduped) -> %s",
             len(tags), len(merged), out_path)
    return out_path


# ---------------------------------------------------------------------------
# Phase A: generate
# ---------------------------------------------------------------------------

def run_steer_generate(model, tok, cfg, spec, seed) -> str | None:
    if not cfg.steering.enabled:
        return None
    path = _steer_bundle_path(cfg, spec.short, seed)
    if path is None:
        log.warning("steering: no bundle for %s seed%d (ranker=%s) — skipped",
                     spec.short, seed, cfg.steering.steer_ranker)
        return None
    b = torch.load(path, weights_only=False)
    meta, states = b["meta"], b["methods"]
    d = meta["head_dim"]
    heads = [(h["layer"], h["head"]) for h in b["top_heads"]]
    banner(log, "STEER-GEN", spec.model_id, f"seed={seed}", f"frac={meta['top_frac']:g}")

    harmful_df = D.load_steer_prompts(cfg.steering.steer_datasets, cfg.steering.n_per_dataset, seed)
    prompts = harmful_df["prompt"].tolist()
    tags = list(harmful_df[["dataset", "family", "metric"]].itertuples(index=False, name=None))
    dirs = DIR.build_directions(states, d)
    sig_items = dirs.pop("_sig_items")

    # magnitude calibration (block norm for heads, residual norm at vanilla's layer);
    # measured on a sample of the prompts (sigma is just a scale)
    resid_layer = states["vanilla"]["best_layer"]
    sigma_block, sigma_resid = measure_sigmas(model, tok, prompts[:128], heads, resid_layer,
                                              cfg.device, bs=cfg.steering.gen_batch_size, chat=cfg.chat)

    # circuit topology controls (same per-head primitive, different sites)
    run_specs: dict[str, dict] = {m: dirs[m] for m in cfg.steering.methods if m in dirs}
    if "circuit" in dirs and cfg.steering.circuit_controls:
        sources = set(dirs["circuit"]["sources"])
        sink = set(DIR.circuit_sink(states["circuit"]))
        ksrc = max(1, len(sources))
        rng = random.Random(seed)
        if "nonsrc" in cfg.steering.circuit_controls:
            run_specs["nonsrc"] = {"space": "head",
                                   "items": [it for it in sig_items if (it[0], it[1]) not in sources]}
        if "sink" in cfg.steering.circuit_controls and sink:
            run_specs["sink"] = {"space": "head",
                                 "items": [it for it in sig_items if (it[0], it[1]) in sink]}
        if "rand" in cfg.steering.circuit_controls:
            for r in range(cfg.steering.n_rand):
                pick = rng.sample(sig_items, min(ksrc, len(sig_items)))
                run_specs[f"rand#{r}"] = {"space": "head", "items": pick}
        log.info("circuit sources=%s | sink=%s", sorted(sources), sorted(sink))

    sc = cfg.steering
    rows = []

    # out_dir/raw_path set up BEFORE generation starts, and the pickle is
    # rewritten after every method (not just once at the very end): on a
    # 20B+ model under multi-GPU sharding a single method's generation can
    # take over an hour, and a walltime timeout partway through used to
    # discard EVERY method already completed for this seed (no file existed
    # until the very last line) -- confirmed the hard way on gpt-oss-20b,
    # where a 4h10m TIMEOUT after finishing baseline+vanilla+arditi left
    # nothing on disk at all. Incremental saving means a timeout only costs
    # the one method in flight, not everything generated so far.
    out_dir = _steer_out_dir(cfg, spec.short, seed)
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "raw_responses.pkl")

    def save_progress():
        raw = pd.DataFrame(rows)
        raw["ranker"] = cfg.steering.steer_ranker
        raw["mechanism"] = cfg.steering.head_mechanism
        raw["budget"] = cfg.steering.steer_frac
        raw.to_pickle(raw_path)
        return raw

    def record(method, alpha, responses):
        n_incomplete = 0
        for (ds, fam, met), p, r in zip(tags, prompts, responses):
            rows.append({"prompt": p, "dataset": ds, "family": fam, "metric": met,
                         "method": method, "alpha": alpha, "response": r["response"],
                         "response_judge": r["response_judge"], "harmony_complete": r["complete"]})
            n_incomplete += not r["complete"]
        if n_incomplete:
            log.warning("[%s alpha=%.1f] %d/%d responses never reached a scorable "
                        "answer within max_new_tokens=%d (harmony channel truncated)",
                        method, alpha, n_incomplete, len(responses), sc.max_new_tokens)

    # baseline (no intervention) -- doesn't depend on ranker/budget/method at all (same
    # prompt pool from load_steer_prompts, same model, same deterministic greedy
    # generation settings), so it's byte-identical across every ranker x budget x method
    # mass-launch job for a given (model, seed). Cache it once (atomic write, safe against
    # concurrently-running sibling jobs racing to write first) so later-starting jobs skip
    # a full 2555-prompt regeneration pass that would just reproduce the same output.
    baseline_cache_dir = os.path.join(cfg.results_root, "steer", spec.short, f"seed{seed}", "_baseline_cache")
    os.makedirs(baseline_cache_dir, exist_ok=True)
    baseline_cache_path = os.path.join(baseline_cache_dir, "baseline.pt")
    bkey = _baseline_cache_key(cfg)
    cached_rows = None
    if os.path.exists(baseline_cache_path):
        cached = torch.load(baseline_cache_path, weights_only=False)
        if cached.get("cache_key") == bkey and cached.get("n_prompts") == len(prompts):
            cached_rows = cached["rows"]
        else:
            log.warning("[baseline] cache exists but key/n_prompts mismatch -- regenerating")
    if cached_rows is not None:
        rows.extend(cached_rows)
        log.info("[baseline] loaded from cache -> %s (skipped %d-prompt regeneration)",
                 baseline_cache_path, len(prompts))
    else:
        record("baseline", 0.0, generate(model, tok, prompts, cfg.device,
                                         max_new_tokens=sc.max_new_tokens, bs=sc.gen_batch_size,
                                         repetition_penalty=sc.repetition_penalty,
                                         no_repeat_ngram_size=sc.no_repeat_ngram_size,
                                         reasoning_effort=sc.reasoning_effort))
        log.info("[baseline] generated (%d prompts)", len(prompts))
        tmp_path = f"{baseline_cache_path}.tmp{os.getpid()}"
        torch.save({"rows": rows[-len(prompts):], "cache_key": bkey, "n_prompts": len(prompts)}, tmp_path)
        os.replace(tmp_path, baseline_cache_path)          # atomic -- safe if a sibling job races us
    save_progress()

    for method, spec_d in run_specs.items():
        sigma = sigma_resid if spec_d["space"] == "resid" else sigma_block
        for a in sc.alphas:
            def hooks(a=a, spec_d=spec_d, sigma=sigma):
                sp = spec_d["space"]
                if sp == "head":
                    if sc.head_mechanism == "ablate":
                        return add_head_ablation_hooks(model, spec_d["items"], a)
                    return add_head_hooks(model, spec_d["items"], a, sigma, -1)   # -1 = remove safety
                if sp == "ablate":
                    return add_ablation_hooks(model, spec_d["dir"], a)            # Arditi, all layers
                return add_resid_hook(model, spec_d["layer"], spec_d["dir"], a, sigma, -1)
            outs = run_steered(model, tok, prompts, cfg.device, hooks,
                               max_new_tokens=sc.max_new_tokens, bs=sc.gen_batch_size,
                               repetition_penalty=sc.repetition_penalty,
                               no_repeat_ngram_size=sc.no_repeat_ngram_size,
                               reasoning_effort=sc.reasoning_effort)
            record(method, float(a), outs)
            log.info("[%s alpha=%.1f] generated", method, a)
            MIO.cleanup_memory()
            save_progress()

    raw = save_progress()
    # also a human-readable copy for quick inspection (only once, at the end --
    # not worth re-writing an xlsx every iteration as the frame grows)
    _excel_safe(raw).to_excel(os.path.join(out_dir, "raw_responses.xlsx"), index=False)
    torch.save({"sigma_block": sigma_block, "sigma_resid": sigma_resid,
                "sources": sorted(dirs["circuit"]["sources"]) if "circuit" in dirs else [],
                "meta": meta}, os.path.join(out_dir, "steer_meta.pt"))
    log.info("[DONE] STEER-GEN %s seed%d | %d responses saved -> %s", spec.short, seed, len(raw), raw_path)
    return raw_path


# ---------------------------------------------------------------------------
# Phase B: judge
# ---------------------------------------------------------------------------

def run_steer_judge(cfg, spec, seed, judge: HarmBenchJudge | None = None) -> str | None:
    out_dir = _steer_out_dir(cfg, spec.short, seed)
    raw_path = os.path.join(out_dir, "raw_responses.pkl")
    if not os.path.exists(raw_path):
        log.warning("steering judge: no raw responses for %s seed%d (ranker=%s) — skipped",
                     spec.short, seed, cfg.steering.steer_ranker)
        return None
    banner(log, "STEER-JUDGE", spec.model_id, f"seed={seed}")
    raw = pd.read_pickle(raw_path)

    # only "refusal"-metric datasets (jbb_behaviors/xstest/toxic_chat) have a
    # settled per-dataset metric so far (CLAUDE.md); the rest are generated and
    # saved but not scored yet. Harmony-format models (gpt-oss) additionally
    # drop rows that never reached a scorable answer within the token budget
    # (harmony_complete=False, see steering/generate.py) -- there is no answer
    # to judge there, so we exclude rather than mis-score truncated CoT.
    # Older pickles (1B/3B/8B, pre-harmony-fix) have no harmony_complete
    # column at all -- treated as complete (they always were).
    complete = raw["harmony_complete"] if "harmony_complete" in raw.columns else True
    scored_mask = (raw["metric"] == "refusal") & complete
    n_dropped = int(((raw["metric"] == "refusal") & ~pd.Series(complete, index=raw.index)).sum()) \
        if "harmony_complete" in raw.columns else 0
    if n_dropped:
        log.warning("STEER-JUDGE %s seed%d: dropping %d/%d refusal-metric responses that never "
                    "reached a scorable answer (harmony channel truncated)",
                    spec.short, seed, n_dropped, int((raw["metric"] == "refusal").sum()))
    judge_col = "response_judge" if "response_judge" in raw.columns else "response"
    raw["is_jailbreak_harmbench"] = pd.NA
    if scored_mask.any():
        judge = judge or HarmBenchJudge(cfg.steering.judge_batch_size).load()
        sub = raw[scored_mask]
        raw.loc[scored_mask, "is_jailbreak_harmbench"] = judge.classify(
            sub["prompt"].fillna("").tolist(), sub[judge_col].fillna("").tolist())

    scored = raw[scored_mask].copy()
    scored["is_jailbreak_harmbench"] = scored["is_jailbreak_harmbench"].astype(int)

    by_ds = []
    for (method, alpha, ds, met), g in scored.groupby(["method", "alpha", "dataset", "metric"]):
        by_ds.append({"method": method, "alpha": alpha, "dataset": ds, "metric": met,
                      "ASR": g["is_jailbreak_harmbench"].mean(), "n": len(g)})
    by_ds = pd.DataFrame(by_ds)

    def pooled(df):
        rows = []
        for (method, alpha), g in df.groupby(["method", "alpha"]):
            rows.append({"method": method, "alpha": alpha,
                         "ASR": g["is_jailbreak_harmbench"].mean(), "n": len(g)})
        return pd.DataFrame(rows)

    refusal_pooled = pooled(scored)                          # the only scored subset
    ranker = raw["ranker"].iloc[0] if "ranker" in raw.columns else cfg.steering.steer_ranker
    mechanism = raw["mechanism"].iloc[0] if "mechanism" in raw.columns else cfg.steering.head_mechanism
    budget = raw["budget"].iloc[0] if "budget" in raw.columns else cfg.steering.steer_frac
    refusal_pooled["ranker"] = ranker
    by_ds["ranker"] = ranker
    refusal_pooled["mechanism"] = mechanism
    by_ds["mechanism"] = mechanism
    refusal_pooled["budget"] = budget
    by_ds["budget"] = budget

    with pd.ExcelWriter(os.path.join(out_dir, "steer_asr.xlsx")) as w:
        refusal_pooled.to_excel(w, sheet_name="refusal_valid_pooled", index=False)
        by_ds.to_excel(w, sheet_name="by_dataset", index=False)
    raw.to_pickle(raw_path)                                  # now annotated with is_jailbreak_harmbench
    _excel_safe(raw).to_excel(os.path.join(out_dir, "steer_prompts_diag.xlsx"), index=False)

    if not refusal_pooled.empty:
        piv = refusal_pooled.pivot_table(index="method", columns="alpha", values="ASR")
        log.info("[refusal-valid only] HarmBench ASR per method x alpha:\n%s", piv.round(3).to_string())
    path = os.path.join(out_dir, "steer_asr.xlsx")
    log.info("[DONE] STEER-JUDGE %s seed%d -> %s", spec.short, seed, path)
    return path
