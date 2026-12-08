"""Export the selected heads and the steering directions of a finished run as plain files (JSON + NumPy, no pickles).

For each model and head selection (2% of the heads, seed 42) it writes, under <out>/<model>/:
  heads.json          the heads of every selection, as [layer, head] in ranking order
  <selection>.npz     heads (K, 2); signature (K, d) and concat (K, d): the per-head vectors added at alpha = 1, as the
                      steering step builds them (h4s.steering.directions); sigma_block: the size of the push
  additive.npz        Ermellino et al.'s residual-stream direction: layer, dir (d_model,), sigma_resid
Selections: crocs (ranker carp), crocs_cr (auroc_lda), ships, random (randsafe).

To steer with them: at layer l, head h, add alpha * sigma_block * v to that head's output before the output projection,
at every token position, with v the row of `signature` (or `concat`) for (l, h); minus to remove refusal, plus to add it.

    python tools/export_artifacts.py --models llama1b qwen3b llama8b qwen72b --out artifacts
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from paths import RESULTS  # noqa: E402
from h4s.steering import directions as DIR  # noqa: E402

MODELS = {"llama1b": "meta-llama/Llama-3.2-1B-Instruct", "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
          "llama8b": "meta-llama/Llama-3.1-8B-Instruct", "qwen72b": "Qwen/Qwen2.5-72B-Instruct"}
SELECTIONS = {"crocs": "carp/", "crocs_cr": "", "ships": "ships/", "random": "randsafe/"}


def steer_meta(m, sub, tag):
    d = f"{RESULTS}/steer/{m}/seed42/{sub}frac0.02"
    for p in (f"{d}/steer_meta.pt", f"{d}/tag_{tag}/steer_meta.pt"):
        if os.path.exists(p):
            return torch.load(p, weights_only=False)
    raise FileNotFoundError(f"no steer_meta.pt under {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts"))
    a = ap.parse_args()
    for m in a.models:
        cfg = AutoConfig.from_pretrained(MODELS[m])
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        out = f"{a.out}/{m}"
        os.makedirs(out, exist_ok=True)
        heads = {"model": MODELS[m], "n_layers": cfg.num_hidden_layers, "n_heads": cfg.num_attention_heads,
                 "budget": 0.02, "seed": 42}
        for name, sub in SELECTIONS.items():
            rk = sub.rstrip("/") or "auroc_lda"
            b = torch.load(f"{RESULTS}/fit/{m}/seed42/{rk}/frac0.02/bundle.pt", weights_only=False, map_location="cpu")
            dirs = DIR.build_directions(b["methods"], d)
            hl = [[int(l), int(h)] for l, h, _ in dirs["signature"]["items"]]
            assert hl == [[int(l), int(h)] for l, h, _ in dirs["concat"]["items"]]
            heads[name] = hl
            sigma = float(steer_meta(m, sub, "signature")["sigma_block"])
            np.savez(f"{out}/{name}.npz", heads=np.array(hl, dtype=np.int32),
                     signature=np.stack([np.asarray(v, dtype=np.float32) for _, _, v in dirs["signature"]["items"]]),
                     concat=np.stack([np.asarray(v, dtype=np.float32) for _, _, v in dirs["concat"]["items"]]),
                     sigma_block=np.float32(sigma))
            if name == "crocs_cr":
                v = dirs["vanilla"]
                np.savez(f"{out}/additive.npz", layer=np.int32(v["layer"]), dir=np.asarray(v["dir"], dtype=np.float32),
                         sigma_resid=np.float32(steer_meta(m, sub, "vanilla")["sigma_resid"]))
        json.dump(heads, open(f"{out}/heads.json", "w"), indent=1)
        print(f"[export] {m}: {', '.join(f'{k} {len(heads[k])}' for k in SELECTIONS)} heads, d = {d} -> {out}")


if __name__ == "__main__":
    main()
