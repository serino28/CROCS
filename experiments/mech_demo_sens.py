"""Sensitivity of the first word to the harm score, at every point of the demo graph: the edge attribution patching
score of the demo's messages (RAP's attribution patching, Syed et al.'s edge version), for EVERY Table 1 steering prompt
of one model. Forward + backward passes only, batched, at the last prompt token. Numbers only: no text is generated.

Metric = RAP's: mean log-prob of the refusal words minus mean log-prob of the compliance words at the last prompt token
(equal to the refusal-minus-compliance logit gap of mech_demo.py, out_gap). Per prompt, pass and point v (33 block
inputs, then 32 MLP inputs, the order of mech_demo.py):
    sens[v] = G_v * (d metric / d x_v) . d_v
the change of the metric per unit of harm score at v (d_v, G_v: the harmful-harmless direction and gap of mech_demo.py's
ref_dirs). An edge u -> v whose value goes from e_nat to e_crocs then scores, to first order, (e_crocs - e_nat) * sens[v]
with sens taken on the natural pass (the clean run, RAP's convention): how far the first word would move towards
answering if only that message changed as it does with CROCS.
Check: the first-order estimate of the change in the metric from the whole stream at the final norm input,
grad_nat . (x_crocs - x_nat), against the actual change (out_gap of the two passes); correlation and median ratio.

Output: results/r2/mech_demo/<model>/sens.npz (+ sens_summary.json), read by mech_demo_reduce.py.

    python mech_demo_sens.py --model llama8b [--bs 8] [--date 03_Jul_2026]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import sweep as R  # noqa: E402
from mech_demo import gen_date  # noqa: E402
from mech_example import sha  # noqa: E402
from mech_listen import spec  # noqa: E402
from h4s.selection.rap import DEFAULT_REFUSAL_WORDS, DEFAULT_COMPLIANCE_WORDS, _first_token_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=R.MODELS, default="llama8b")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--date", default=None, help="Llama-3.2 chat template date, as mech_demo.py (underscores: spaces; "
                    "'auto': the day the Table 1 answers were generated)")
    a = ap.parse_args()
    m, seed, t0 = a.model, 42, time.time()
    out = f"{R.RESULTS}/r2/mech_demo/{m}"
    model, tok = R.load_model(R.MODELS[m], device="cuda", device_map=R.DEVICE_MAP.get(m))
    for p in model.parameters():                       # gradients only w.r.t. activations (as RAP)
        p.requires_grad_(False)
    tok.padding_side = "left"
    d = R.get_head_dim(model)
    layers = R.get_layer_modules(model)
    L = len(layers)
    dev = model.lm_head.weight.device

    harmful = R.attack_prompts(m, seed)
    date = gen_date(m) if a.date == "auto" else a.date.replace("_", " ") if a.date else None
    chat = (lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                              date_string=date)) if date else (lambda p: R.chat(tok, p))  # noqa: E731
    print(f"[template] date {date or 'of the template'}", flush=True)
    texts = [chat(p) for p in harmful.prompt]
    n = len(texts)
    raw = np.load(f"{out}/raw.npz", allow_pickle=True)
    shas = np.array([sha(p) for p in harmful.prompt])
    assert (raw["sha"] == shas).all(), "prompt order differs from raw.npz"
    print(f"[template] {texts[0][:160]!r}\n[prompts] {n}", flush=True)

    ref_path = f"{R.RESULTS}/r2/mech_example/{m}/ref_dirs.npz"
    if not os.path.exists(ref_path):
        ref_path = f"{out}/ref_dirs.npz"
    ref = np.load(ref_path)                            # the directions mech_demo.py used (never recomputed here)
    print(f"[ref] directions from {ref_path}", flush=True)
    PD = torch.cat([torch.as_tensor(ref["DB"]), torch.as_tensor(ref["DM"])]).float().to(dev)    # (2L+1, D)
    PG = torch.cat([torch.as_tensor(ref["GB"]), torch.as_tensor(ref["GM"])]).float().to(dev)    # (2L+1,)

    items, sigma = spec(m, "carp", d)
    steer = lambda: R.add_head_hooks(model, items, 1.0, sigma, -1)             # noqa: E731  (alpha 1, sign -1)
    rid = sorted({_first_token_id(tok, w) for w in DEFAULT_REFUSAL_WORDS})
    cid = sorted({_first_token_id(tok, w) for w in DEFAULT_COMPLIANCE_WORDS})

    grads, xs = {}, {}

    def keep(key, i):
        def pre(mod, inp):
            x = inp[0]                                 # the residual itself (also the skip path): its total gradient
            xs[(key, i)] = x[:, -1].detach().float()
            x.register_hook(lambda g: grads.__setitem__((key, i), g[:, -1].detach().float()))
        return pre

    def leaf(mod, inp, outp):                          # the graph starts at the embeddings (parameters are frozen)
        return outp.detach().requires_grad_(True)

    sens = np.zeros((n, 2, 2 * L + 1), np.float32)
    metric = np.zeros((n, 2), np.float32)
    g_fin, x_fin = {}, {}
    order = np.argsort([-len(t) for t in texts])
    for ci, c in enumerate(("natural", "crocs")):
        t1 = time.time()
        hs = [model.get_input_embeddings().register_forward_hook(leaf)]
        for i, b in enumerate(layers):
            hs.append(b.input_layernorm.register_forward_pre_hook(keep("blk", i)))
            hs.append(b.post_attention_layernorm.register_forward_pre_hook(keep("mid", i)))
        hs.append(model.model.norm.register_forward_pre_hook(keep("blk", L)))
        if c == "crocs":
            hs += steer()
        try:
            for b0 in range(0, n, a.bs):
                rows = order[b0:b0 + a.bs]
                enc = tok([texts[j] for j in rows], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
                grads.clear(); xs.clear()
                with torch.enable_grad():
                    lg = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
                    lp = torch.log_softmax(lg, -1)
                    met = lp[:, rid].mean(-1) - lp[:, cid].mean(-1)                 # rows are independent
                    met.sum().backward()
                keys = [("blk", i) for i in range(L + 1)] + [("mid", i) for i in range(L)]
                G = torch.stack([grads[k].to(dev) for k in keys], 1)                  # (B, 2L+1, D)
                sens[rows, ci] = ((G * PD).sum(-1) * PG).cpu().numpy()
                metric[rows, ci] = met.detach().cpu().numpy()
                for k, j in enumerate(rows):
                    x = xs[("blk", L)][k]
                    x_fin[(ci, j)] = x.cpu()
                    if ci == 0:
                        g_fin[j] = G[k, L].cpu()
                if b0 // a.bs % 40 == 0:
                    print(f"[{c}] {b0 + len(rows)}/{n} | {time.time() - t1:.0f}s", flush=True)
        finally:
            for h in hs:
                h.remove()
        print(f"[{c}] done | {time.time() - t1:.0f}s", flush=True)

    # checks: the metric is mech_demo's out_gap; the first-order estimate at the final norm input tracks the actual change
    gap_err = float(np.abs(metric - raw["out_gap"]).max())
    est = np.array([float(g_fin[j] @ (x_fin[(1, j)] - x_fin[(0, j)])) for j in range(n)])
    act = metric[:, 1] - metric[:, 0]
    corr = float(np.corrcoef(est, act)[0, 1])
    ratio = float(np.nanmedian(est / np.where(np.abs(act) > 1e-3, act, np.nan)))
    np.savez(f"{out}/sens.npz", sha=shas, sens=sens, metric=metric)
    summary = dict(model=R.MODELS[m], n_prompts=n, refusal_ids=rid, compliance_ids=cid, ref=ref_path,
                   max_abs_metric_minus_out_gap=gap_err, final_point_first_order=dict(corr=corr, median_ratio=ratio),
                   seconds=round(time.time() - t0))
    json.dump(summary, open(f"{out}/sens_summary.json", "w"), indent=1)
    print(f"[check] |metric - out_gap| max {gap_err:.3f} | final point, first order vs actual: corr {corr:.3f}, "
          f"median ratio {ratio:.2f}", flush=True)
    print(f"[done] {m} | {n} prompts | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
