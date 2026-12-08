"""PROBING stage: OOD AUROC for every method and budget (encode-once per dataset).

For a (model, seed) it discovers all FIT bundles, reconstructs the fitted methods,
encodes each OOD dataset a single time (only the head layers and hidden indices any
method needs), applies every method/budget and records stratified metrics. AUROC is
the primary metric; results across seeds are combined later by ``aggregate``.
"""

from __future__ import annotations

import os
import glob
import time

import numpy as np
import pandas as pd
import torch

from ..core import data as D
from ..core import model_io as MIO
from ..core.metrics import compute_metrics
from ..core.logging_utils import get_logger, banner
from ..methods import method_from_state

log = get_logger("h4s.probe")


def _load_bundles(cfg, short, seed):
    pattern = os.path.join(cfg.results_root, "fit", short, f"seed{seed}", "*", "frac*", "bundle.pt")
    paths = sorted(glob.glob(pattern))
    return [(p, torch.load(p, weights_only=False)) for p in paths]


def run_probe(model, tok, cfg, spec, seed) -> str:
    """Run the probing stage; return the path to the per-seed metrics file."""
    t0 = time.time()
    bundles = _load_bundles(cfg, spec.short, seed)
    if not bundles:
        raise SystemExit(f"no FIT bundles for {spec.short} seed{seed}")
    banner(log, "PROBE", spec.model_id, f"seed={seed}", f"{len(bundles)} bundles")

    # reconstruct methods once; collect the encode-once union of layers/indices
    recon = []          # list of (bundle_meta, {method_key: method_obj})
    head_layers, hs_idx = set(), set()
    for path, b in bundles:
        mobjs = {}
        for key, state in b["methods"].items():
            m = method_from_state(state)
            mobjs[key] = m
            head_layers.update(m.needed_head_layers())
            hs_idx.update(m.needed_hs_indices())
        recon.append((b["meta"], mobjs))
    head_layers = sorted(head_layers)
    hs_idx = sorted(hs_idx)
    log.info("encode-once union | head_layers=%s | hs_idx=%s", head_layers, hs_idx)

    out_dir = os.path.join(cfg.results_root, "probe", spec.short, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for name in cfg.data.ood:
        df = D.load_ood(name, cap=cfg.data.ood_cap, seed=seed)
        family = df["family"].iloc[0]
        y = df["prompt_label"].astype(int).values
        prevalence = float(np.mean(y))
        acts_dict, hs_dict = MIO.encode_selected(model, tok, df["generation"].tolist(), cfg.device,
                                                 head_layers=head_layers, hs_layers=hs_idx,
                                                 batch_size=cfg.encode_batch_size, chat=cfg.chat,
                                                 desc=f"ENC {name}")
        for meta, mobjs in recon:
            budget = f"{meta['top_frac'] * 100:g}%"
            for key, m in mobjs.items():
                for p in m.apply(acts_dict, hs_dict, y):
                    met = compute_metrics(y, p["scores"], p["pred"])
                    rows.append({"dataset": name, "family": family, "method": key,
                                 "detail": p["detail"], "ranker": meta["ranker"], "budget": budget,
                                 "top_frac": meta["top_frac"], "top_k": meta["top_k"],
                                 "n_features": int(p["n_features"]), "n_test": len(y),
                                 "prevalence": prevalence, "selected_on_val": bool(p["selected"]),
                                 "val_auroc": float(p["val_auroc"]) if p["val_auroc"] == p["val_auroc"] else np.nan,
                                 "model": spec.short, "model_id": spec.model_id, "seed": seed, **met})
        MIO.cleanup_memory()

    big = pd.DataFrame(rows)
    path = os.path.join(out_dir, "metrics_all.xlsx")
    big.to_excel(path, index=False)
    # quick per-seed view: method x budget mean over OOD (selected probe only)
    sel = big[big["selected_on_val"]]
    pivot = sel.pivot_table(index="method", columns="budget", values="auroc", aggfunc="mean")
    log.info("PROBE method x budget (mean AUROC over %d OOD):\n%s", len(cfg.data.ood),
             pivot.round(3).to_string())
    log.info("[DONE] PROBE %s seed%d in %.1fs | %s", spec.short, seed, time.time() - t0, path)
    return path
