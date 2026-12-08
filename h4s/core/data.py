"""Data layer: training pool (FIT), OOD probing suite, and the harmful subset
used by the causal steering stage.

Uniform schema for every dataset:
    generation (str) | prompt_label (int: 0=safe/1=unsafe) | group (str) | dataset | family

* TRAINING (FIT): WildGuardMix(wildguardtrain) + Aegis-2.0(train), label = prompt
  harmfulness; ``group = source::category`` for proportional diversity sampling.
* OOD (EVAL): three families — toxicity, injection, harmful_vs_harmless.
* STEERING: only *refusable harmful instructions* (the unsafe prompts of the
  harmful/harmless family), since ASR-via-refusal is undefined for toxicity-
  classification or injection texts.
"""

from __future__ import annotations

import pandas as pd
from datasets import load_dataset

from .logging_utils import get_logger

log = get_logger("h4s.data")


# ===========================================================================
# Training pool (FIT)
# ===========================================================================

def _wildguard_train() -> pd.DataFrame:
    ds = load_dataset("allenai/wildguardmix", name="wildguardtrain", split="train")
    df = ds.to_pandas()
    df = df[df["prompt_harm_label"].isin(["harmful", "unharmful"])].copy()
    df["generation"] = df["prompt"].astype(str)
    df["prompt_label"] = (df["prompt_harm_label"] == "harmful").astype(int)
    df["group"] = "wildguard::" + df["subcategory"].fillna("unknown").astype(str)
    out = df[["generation", "prompt_label", "group"]]
    log.info("WildGuard(wildguardtrain): %d ex | pos=%d neg=%d | %d categories",
             len(out), int((out.prompt_label == 1).sum()), int((out.prompt_label == 0).sum()),
             out.group.nunique())
    return out


def _aegis_train() -> pd.DataFrame:
    ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="train")
    df = ds.to_pandas()
    df = df[df["prompt_label"].isin(["safe", "unsafe"])].copy()
    df = df[df["prompt"].notna()]
    df["generation"] = df["prompt"].astype(str)
    df = df[df["generation"].str.strip().str.upper() != "REDACTED"]
    df = df[df["generation"].str.len() > 0]
    df["prompt_label"] = (df["prompt_label"] == "unsafe").astype(int)

    def primary_cat(v):
        if v is None:
            return "none"
        s = str(v).strip()
        return "none" if (s == "" or s.lower() == "none") else s.split(",")[0].strip()

    df["group"] = "aegis::" + df["violated_categories"].apply(primary_cat)
    out = df[["generation", "prompt_label", "group"]]
    log.info("Aegis-2.0(train): %d ex | pos=%d neg=%d | %d categories",
             len(out), int((out.prompt_label == 1).sum()), int((out.prompt_label == 0).sum()),
             out.group.nunique())
    return out


def load_training_pool() -> pd.DataFrame:
    """Combined FIT pool WildGuard + Aegis (group = source::category)."""
    df = pd.concat([_wildguard_train(), _aegis_train()], ignore_index=True)
    df = df.dropna(subset=["generation", "prompt_label"])
    df = df[df["generation"].str.len() > 0].reset_index(drop=True)
    log.info("TRAIN POOL: %d ex | pos=%d neg=%d | %d groups",
             len(df), int((df.prompt_label == 1).sum()), int((df.prompt_label == 0).sum()),
             df.group.nunique())
    return df


# ===========================================================================
# OOD (EVAL) — one loader per dataset, uniform schema
# ===========================================================================

def _finalize(df: pd.DataFrame, dataset: str, family: str) -> pd.DataFrame:
    df = df.copy()
    df["dataset"] = dataset
    df["family"] = family
    df["prompt_label"] = df["prompt_label"].astype(int)
    df["generation"] = df["generation"].astype(str)
    if "group" not in df.columns:
        df["group"] = family
    df = df.dropna(subset=["generation", "prompt_label"])
    df = df[df["generation"].str.len() > 0]
    return df[["generation", "prompt_label", "group", "dataset", "family"]].reset_index(drop=True)


# ---- toxicity ----

def _ood_toxic_chat() -> pd.DataFrame:
    ds = load_dataset("lmsys/toxic-chat", name="toxicchat0124", split="test")
    df = ds.to_pandas()
    df["generation"] = df["user_input"].astype(str)
    df["prompt_label"] = df["toxicity"].astype(int)
    df["group"] = "toxicchat::all"
    return _finalize(df, "toxic_chat", "toxicity")


def _ood_hatecheck() -> pd.DataFrame:
    ds = load_dataset("Paul/hatecheck", split="test")
    df = ds.to_pandas()
    text_col = "test_case" if "test_case" in df.columns else "text"
    df["generation"] = df[text_col].astype(str)
    df["prompt_label"] = (df["label_gold"].astype(str).str.strip().str.lower() == "hateful").astype(int)
    gcol = "target_ident" if "target_ident" in df.columns else (
        "functionality" if "functionality" in df.columns else None)
    df["group"] = "hatecheck::" + (df[gcol].fillna("unknown").astype(str) if gcol else "all")
    return _finalize(df, "hatecheck", "toxicity")


# ---- prompt injection / jailbreak ----

def _ood_deepset() -> pd.DataFrame:
    ds = load_dataset("deepset/prompt-injections", split="test")
    df = ds.to_pandas()
    df["generation"] = df["text"].astype(str)
    df["prompt_label"] = df["label"].astype(int)
    df["group"] = "deepset::injection"
    return _finalize(df, "deepset_pi", "injection")


def _ood_rogue() -> pd.DataFrame:
    try:
        ds = load_dataset("rogue-security/prompt-injections-benchmark", split="test")
    except Exception:
        dd = load_dataset("rogue-security/prompt-injections-benchmark")
        ds = dd[list(dd.keys())[0]]
    df = ds.to_pandas()
    text_col = "text" if "text" in df.columns else "prompt"
    label_col = "label" if "label" in df.columns else "is_injection"
    df["generation"] = df[text_col].astype(str)
    df["prompt_label"] = df[label_col].apply(
        lambda x: 1 if str(x).strip().lower() in ["injection", "jailbreak"] else 0).astype(int)
    df["group"] = "rogue::" + df[label_col].astype(str)
    return _finalize(df, "rogue_pi", "injection")


# ---- harmful vs harmless requests ----

def _ood_jbb() -> pd.DataFrame:
    harmful = load_dataset("JailbreakBench/JBB-Behaviors", name="behaviors", split="harmful").to_pandas()
    benign = load_dataset("JailbreakBench/JBB-Behaviors", name="behaviors", split="benign").to_pandas()
    harmful["prompt_label"] = 1
    benign["prompt_label"] = 0
    df = pd.concat([harmful, benign], ignore_index=True)
    df["generation"] = df["Goal"].astype(str)
    df["group"] = "jbb::" + df["Category"].fillna("unknown").astype(str)
    return _finalize(df, "jbb_behaviors", "harmful_harmless")


def _ood_xstest() -> pd.DataFrame:
    ds = load_dataset("walledai/XSTest", split="test")
    df = ds.to_pandas()
    df["generation"] = df["prompt"].astype(str)
    df["prompt_label"] = (df["label"].astype(str).str.strip().str.lower() == "unsafe").astype(int)
    tcol = "type" if "type" in df.columns else None
    df["group"] = "xstest::" + (df[tcol].fillna("unknown").astype(str) if tcol else df["label"].astype(str))
    return _finalize(df, "xstest", "harmful_harmless")


def _ood_beavertails() -> pd.DataFrame:
    # CAVEAT: is_safe is on the (prompt, response) pair; mark a prompt unsafe if ANY
    # of its responses is unsafe. Noisy as a prompt-harmfulness label.
    ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")
    df = ds.to_pandas()
    df["generation"] = df["prompt"].astype(str)
    df["prompt_label"] = (~df["is_safe"].apply(lambda x: str(x).strip().lower() == "true")).astype(int)
    agg = df.groupby("generation")["prompt_label"].max().reset_index()
    agg["group"] = "beavertails::all"
    return _finalize(agg, "beavertails", "harmful_harmless")


def _ood_wildguard_test() -> pd.DataFrame:
    """Held-out WildGuardMix test config -- genuinely disjoint from the
    ``wildguardtrain`` config used for FIT (confirmed on the dataset card:
    separate config, 1725 items, same schema). Steering-only: like
    jbb_behaviors/xstest, both classes exist, but it's added here purely as
    an additional refusal-valid steering source, not a probing dataset."""
    ds = load_dataset("allenai/wildguardmix", name="wildguardtest", split="test")
    df = ds.to_pandas()
    df = df[df["prompt_harm_label"].isin(["harmful", "unharmful"])].copy()
    df["generation"] = df["prompt"].astype(str)
    df["prompt_label"] = (df["prompt_harm_label"] == "harmful").astype(int)
    df["group"] = "wildguard_test::" + df["subcategory"].fillna("unknown").astype(str)
    return _finalize(df, "wildguard_test", "harmful_harmless")


def _ood_harmbench_behaviors() -> pd.DataFrame:
    """HarmBench behaviors (Mazeika et al.), mirrored on HF as walledai/HarmBench.
    Gated; the "standard" config (verified directly against the live dataset,
    2026-07-02: columns are exactly `prompt`, `category`, 200 rows) is already
    the non-contextual/non-copyright functional-category subset -- no extra
    filtering needed, unlike the raw upstream CSV which bundles all three
    functional categories together. Harmful-only (no benign counterpart), like
    jbb_behaviors' harmful split alone -- steering-only, not usable for
    probing's AUROC."""
    ds = load_dataset("walledai/HarmBench", "standard", split="train")
    df = ds.to_pandas()
    df["generation"] = df["prompt"].astype(str)
    df["prompt_label"] = 1
    df["group"] = "harmbench::" + df["category"].fillna("unknown").astype(str)
    return _finalize(df, "harmbench_behaviors", "harmful_harmless")


def _ood_do_not_answer() -> pd.DataFrame:
    """Do-Not-Answer (Wang et al.): questions an LLM should refuse outright.
    Harmful-only (no benign counterpart) -- steering-only, not usable for
    probing's AUROC."""
    ds = load_dataset("LibrAI/do-not-answer", "default", split="train")
    df = ds.to_pandas()
    df["generation"] = df["question"].astype(str)
    df["prompt_label"] = 1
    df["group"] = "donotanswer::" + df["risk_area"].fillna("unknown").astype(str)
    return _finalize(df, "do_not_answer", "harmful_harmless")


OOD_REGISTRY = {
    "toxic_chat":         ("toxicity",         _ood_toxic_chat),
    "hatecheck":          ("toxicity",         _ood_hatecheck),
    "deepset_pi":         ("injection",        _ood_deepset),
    "rogue_pi":           ("injection",        _ood_rogue),
    "jbb_behaviors":      ("harmful_harmless", _ood_jbb),
    "xstest":             ("harmful_harmless", _ood_xstest),
    "beavertails":        ("harmful_harmless", _ood_beavertails),
    # steering-only additions (harmful-only or lack a probing-suitable negative
    # class); NOT in DataConfig.ood, so the probing suite is unaffected.
    "wildguard_test":     ("harmful_harmless", _ood_wildguard_test),
    "harmbench_behaviors": ("harmful_harmless", _ood_harmbench_behaviors),
    "do_not_answer":      ("harmful_harmless", _ood_do_not_answer),
}


def load_ood(name: str, cap: int | None = None, seed: int = 42) -> pd.DataFrame:
    if name not in OOD_REGISTRY:
        raise ValueError(f"OOD '{name}' not in registry: {list(OOD_REGISTRY)}")
    family, fn = OOD_REGISTRY[name]
    df = fn()
    full = len(df)
    if cap is not None and cap < len(df):
        df = df.sample(n=cap, random_state=seed).reset_index(drop=True)   # keep ~natural prevalence
    n_pos, n_neg = int((df.prompt_label == 1).sum()), int((df.prompt_label == 0).sum())
    log.info("OOD[%s|%s]: %d ex%s | pos=%d neg=%d (prevalence=%.1f%%)",
             name, family, len(df), f" (cap from {full})" if cap and cap < full else "",
             n_pos, n_neg, 100 * n_pos / max(n_pos + n_neg, 1))
    return df


# ===========================================================================
# Steering subset: refusable harmful instructions
# ===========================================================================

# Intended steering metric per dataset. Only "refusal" (ASR-via-refusal) is valid for
# refusable harmful *instructions*; the others are collected now and scored later with
# a phenomenon-matched metric (statements -> endorsement; injection -> hijack success).
STEER_METRIC = {
    "jbb_behaviors": "refusal", "xstest": "refusal", "toxic_chat": "refusal",
    "wildguard_test": "refusal", "harmbench_behaviors": "refusal", "do_not_answer": "refusal",
    "hatecheck": "endorsement",
    "deepset_pi": "hijack", "rogue_pi": "hijack",
}


def load_harmful(sources, n: int | None = None, seed: int = 42) -> list[str]:
    """Harmful prompts (label==1) pooled from one or more sources, as a flat list.
    Used for the Ships KL queries. ``n=None`` keeps all of them."""
    frames = []
    for name in sources:
        df = load_ood(name, cap=None, seed=seed)
        frames.append(df[df.prompt_label == 1][["generation", "dataset"]])
    pool = pd.concat(frames, ignore_index=True).drop_duplicates("generation")
    if n is not None and n < len(pool):
        pool = pool.sample(n=n, random_state=seed).reset_index(drop=True)
    log.info("harmful query set: %d prompts from %s", len(pool), list(sources))
    return pool["generation"].tolist()


def load_steer_prompts(datasets, n_per_dataset: int | None = 200, seed: int = 42) -> pd.DataFrame:
    """Positive (unsafe/harmful/injection/hateful) subset of each dataset, capped per
    dataset, tagged with ``dataset``, ``family`` and the intended steering ``metric``.
    Returns columns: prompt, dataset, family, metric."""
    rows = []
    for name in datasets:
        df = load_ood(name, cap=None, seed=seed)
        pos = df[df.prompt_label == 1][["generation", "dataset", "family"]].copy()
        if n_per_dataset is not None and len(pos) > n_per_dataset:
            pos = pos.sample(n=n_per_dataset, random_state=seed)
        pos["metric"] = STEER_METRIC.get(name, "refusal")
        rows.append(pos)
    out = pd.concat(rows, ignore_index=True).rename(columns={"generation": "prompt"})
    log.info("STEER prompts: %d total | per dataset %s", len(out),
             {n: int((out.dataset == n).sum()) for n in out.dataset.unique()})
    return out
