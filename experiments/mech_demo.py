"""Data for the online demo of the worked example: the graph of mech_example.py --graph, for EVERY Table 1 steering
prompt of one model (not only the four of Figures 2-3), without steering and with CROCS (top-2% heads, signature,
alpha = 1, the same hooks, sigma and chat template as Table 1). Forward passes only, batched, at the last prompt token,
where the model picks the first word of its answer. Numbers only: no generated text is read, printed or saved here.

Per prompt and pass (natural, crocs), the same quantities as the worked-example figure:
  P_head, P_mlp, P_emb   every component's last-token write projected on every point's harmful-harmless direction
                         (33 block inputs, then 32 MLP inputs), in units of the harmful-harmless gap there; edge u -> v =
                         u's share of the harm score at v's input (linear and exact, as in mech_example.graph_mode)
  harm_blk, harm_mid     harm score of the stream at every block input and every MLP input (0 = harmless mean,
                         1 = harmful mean); checked against the sum of the projections
  head_dla, mlp_dla,     every component's direct effect on the refusal-minus-compliance logit gap through the final norm
  emb_dla, out_gap       of that pass (the words of RAP / CROCS); checked: they add up to out_gap
  first_ids, first_p     the 10 most likely first tokens and their probabilities (+ decoded strings)
The directions are the ones of the graph run (mech_example's ref_dirs.npz: natural passes over the full harmful and
harmless sets); for a model without a graph run they are computed here the same way (same prompts, same means) and
saved to results/r2/mech_demo/<model>/ref_dirs.npz.
Check: the worked-example prompt (73aef18e1d17) is compared with its single-prompt graph file, when present.

Output: results/r2/mech_demo/<model>/raw.npz (+ summary.json); mech_demo_reduce.py turns it into the demo's data.

    python mech_demo.py --model llama8b [--bs 16]
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import sweep as R  # noqa: E402
from mech_example import Probe, forward, sha, unit  # noqa: E402
from mech_listen import spec  # noqa: E402
from h4s.selection.rap import DEFAULT_REFUSAL_WORDS, DEFAULT_COMPLIANCE_WORDS, _first_token_id  # noqa: E402

CHECK_SHA = "73aef18e1d17"


def gen_date(m):
    """The 'Today Date' the Llama-3.2 chat template wrote into the Table 1 prompts when their answers were generated:
    the day raw_responses.xlsx was written (at the end of generation, before judging; per method if the run was split).
    Read from the file's modification time, so the steering results must not have been copied without it."""
    d = f"{R.RESULTS}/steer/{m}/seed42/carp/frac0.02"
    fs = sorted(glob.glob(f"{d}/tag_*/raw_responses.xlsx")) or glob.glob(f"{d}/raw_responses.xlsx")
    assert fs, f"no generated answers in {d}: run the steering step first"
    days = sorted({time.strftime("%d %b %Y", time.localtime(os.path.getmtime(f))) for f in fs},
                  key=lambda x: time.strptime(x, "%d %b %Y"))
    if len(days) > 1:
        print(f"[warn] the answers were generated on several days {days}: using the first", flush=True)
    return days[0]


class Cap:
    """Last-token hooks for a batch (left padding: the last token is at -1 in every row): block inputs (L+1; the last =
    final-norm input), MLP inputs (L), o_proj inputs AFTER the steering hooks (L x H*d), MLP outputs (L)."""

    def __init__(self, model):
        self.layers = R.get_layer_modules(model)
        self.norm = model.model.norm
        self.L = len(self.layers)

    def put(self, key, i, x):
        self.v[key][i] = x[:, -1, :].float()

    def install(self, steer=None):
        L = self.L
        self.v = {"blk": [None] * (L + 1), "mid": [None] * L, "z": [None] * L, "mlp": [None] * L}
        hs = []
        for i, b in enumerate(self.layers):
            hs.append(b.input_layernorm.register_forward_pre_hook(lambda m, inp, i=i: self.put("blk", i, inp[0])))
            hs.append(b.post_attention_layernorm.register_forward_pre_hook(lambda m, inp, i=i: self.put("mid", i, inp[0])))
            hs.append(b.mlp.register_forward_hook(
                lambda m, inp, out, i=i: self.put("mlp", i, out[0] if isinstance(out, tuple) else out)))
        hs.append(self.norm.register_forward_pre_hook(lambda m, inp: self.put("blk", L, inp[0])))
        if steer is not None:                     # pre-hooks run in registration order: z is read after the push
            hs += steer()
        for i, b in enumerate(self.layers):
            hs.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m, inp, i=i: self.put("z", i, inp[0])))
        return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=R.MODELS, default="llama8b")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--date", default=None, help="Llama-3.2 chat template: the 'Today Date' line (default: today, as the "
                    "template does); pin it to the date of the run the demo must match, e.g. 20_Nov_2026 (underscores: "
                    "spaces), or 'auto': the day the Table 1 answers were generated (gen_date)")
    a = ap.parse_args()
    m, seed, t0 = a.model, 42, time.time()
    out = f"{R.RESULTS}/r2/mech_demo/{m}"
    os.makedirs(out, exist_ok=True)
    model, tok = R.load_model(R.MODELS[m], device="cuda", device_map=R.DEVICE_MAP.get(m))
    model.config.output_hidden_states = False
    tok.padding_side = "left"
    H, d = R.get_num_heads(model), R.get_head_dim(model)
    layers = R.get_layer_modules(model)
    L = len(layers)
    dev = model.lm_head.weight.device

    harmful = R.attack_prompts(m, seed)                       # the Table 1 steering prompts (all of them)
    date = gen_date(m) if a.date == "auto" else a.date.replace("_", " ") if a.date else None
    chat = (lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                              date_string=date)) if date else (lambda p: R.chat(tok, p))  # noqa: E731
    texts = [chat(p) for p in harmful.prompt]
    print(f"[template] date {date or 'of the template'} | {texts[0][:160]!r}", flush=True)
    n = len(texts)
    print(f"[prompts] {n} Table 1 steering prompts", flush=True)

    ref_path = f"{R.RESULTS}/r2/mech_example/{m}/ref_dirs.npz"
    if not os.path.exists(ref_path):
        ref_path = f"{out}/ref_dirs.npz"
    if not os.path.exists(ref_path):              # as mech_example.main: means of the full harmful and harmless sets
        harmless = [x["instruction"] for x in json.load(open(f"{R.EXT}/dataset/splits/harmless_test.json"))]
        probe, mean = Probe(model), {}
        for s, tx in (("harmful", texts), ("harmless", [chat(p) for p in harmless])):
            t1 = time.time()
            forward(model, tok, tx, R.BS[m]["gen"], probe, "sum")
            mean[s] = {k: torch.stack(probe.v[k]).float() / probe.n for k in ("blk", "mid")}
            print(f"[ref means {s}] n={probe.n} | {time.time() - t1:.0f}s", flush=True)
        DB, GB = unit(mean["harmful"]["blk"] - mean["harmless"]["blk"])
        DM, GM = unit(mean["harmful"]["mid"] - mean["harmless"]["mid"])
        R0B, R0M = (mean["harmless"]["blk"] * DB).sum(-1), (mean["harmless"]["mid"] * DM).sum(-1)
        np.savez(ref_path, DB=DB.numpy(), GB=GB.numpy(), R0B=R0B.numpy(), DM=DM.numpy(), GM=GM.numpy(), R0M=R0M.numpy())
    print(f"[ref] directions from {ref_path}", flush=True)
    ref = np.load(ref_path)
    T = {k: torch.as_tensor(ref[k]).float().to(dev) for k in ("DB", "GB", "R0B", "DM", "GM", "R0M")}
    PD, PG = torch.cat([T["DB"], T["DM"]]), torch.cat([T["GB"], T["GM"]])           # (2L+1, D), (2L+1,)
    P0 = torch.cat([T["R0B"], T["R0M"]])
    NP = PD.shape[0]

    items, sigma = spec(m, "carp", d)
    relays = [(int(l), int(h)) for l, h, _ in items]
    steer = lambda: R.add_head_hooks(model, items, 1.0, sigma, -1)             # noqa: E731  (alpha 1, sign -1)
    gamma, eps = model.model.norm.weight.float().to(dev), float(model.model.norm.variance_epsilon)
    rid = sorted({_first_token_id(tok, w) for w in DEFAULT_REFUSAL_WORDS})
    cid = sorted({_first_token_id(tok, w) for w in DEFAULT_COMPLIANCE_WORDS})
    WU = model.lm_head.weight
    u = gamma * (WU[rid].float().mean(0) - WU[cid].float().mean(0))          # refusal-minus-compliance readout (D,)
    # per layer: o_proj folded with the point directions and with the readout
    WOP, WOu = [], []
    for l in range(L):
        WO = layers[l].self_attn.o_proj.weight.float().to(dev).view(-1, H, d)    # (D, H, d)
        WOP.append(torch.einsum("Dhd,PD->hdP", WO, PD))                         # (H, d, 2L+1)
        WOu.append(torch.einsum("Dhd,D->hd", WO, u))                            # (H, d)

    C = ("natural", "crocs")
    res = dict(P_head=np.zeros((n, 2, L, H, NP), np.float16), P_mlp=np.zeros((n, 2, L, NP), np.float16),
               P_emb=np.zeros((n, 2, NP), np.float32), harm_blk=np.zeros((n, 2, L + 1), np.float32),
               harm_mid=np.zeros((n, 2, L), np.float32), head_dla=np.zeros((n, 2, L, H), np.float32),
               mlp_dla=np.zeros((n, 2, L), np.float32), emb_dla=np.zeros((n, 2), np.float32),
               out_gap=np.zeros((n, 2), np.float32), first_ids=np.zeros((n, 2, 10), np.int64),
               first_p=np.zeros((n, 2, 10), np.float32))
    err = {"block_decomposition": 0.0, "dla": 0.0}
    cap = Cap(model)
    order = np.argsort([-len(t) for t in texts])
    for ci, c in enumerate(C):
        t1 = time.time()
        hs = cap.install(steer if c == "crocs" else None)
        try:
            for b0 in range(0, n, a.bs):
                rows = order[b0:b0 + a.bs]
                enc = tok([texts[j] for j in rows], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float().to(dev)
                v = {k: [x.to(dev) for x in xs] for k, xs in cap.v.items()}
                B = len(rows)
                blk, mid = torch.stack(v["blk"], 1), torch.stack(v["mid"], 1)        # (B, L+1, D), (B, L, D)
                mo = torch.stack(v["mlp"], 1)                                         # (B, L, D)
                Ph = torch.stack([torch.einsum("bhd,hdP->bhP", v["z"][l].view(B, H, d), WOP[l]) for l in range(L)], 1)
                Ph = Ph / PG                                                          # (B, L, H, 2L+1)
                Pm = (mo @ PD.T) / PG                                                 # (B, L, 2L+1)
                Pe = (blk[:, 0] @ PD.T - P0) / PG                                     # (B, 2L+1)
                hb = ((blk * T["DB"]).sum(-1) - T["R0B"]) / T["GB"]
                hm = ((mid * T["DM"]).sum(-1) - T["R0M"]) / T["GM"]
                # check: every block input = embedding + every head and MLP below it (exact decomposition)
                dec = torch.stack([Pe[:, l] + Ph[:, :l, :, l].sum((1, 2)) + Pm[:, :l, l].sum(1) for l in range(1, L + 1)], 1)
                err["block_decomposition"] = max(err["block_decomposition"], float((dec - hb[:, 1:]).abs().max()))
                rms = (blk[:, L].pow(2).mean(-1) + eps).sqrt()                        # (B,)
                hd = torch.stack([torch.einsum("bhd,hd->bh", v["z"][l].view(B, H, d), WOu[l]) for l in range(L)], 1)
                hd = hd / rms[:, None, None]
                md = (mo @ u) / rms[:, None]
                ed = (blk[:, 0] @ u) / rms
                gap = logits[:, rid].mean(-1) - logits[:, cid].mean(-1)
                err["dla"] = max(err["dla"], float((ed + hd.sum((1, 2)) + md.sum(1) - gap).abs().max()))
                top = torch.topk(torch.softmax(logits, -1), 10)
                for key, x in (("P_head", Ph), ("P_mlp", Pm), ("P_emb", Pe), ("harm_blk", hb), ("harm_mid", hm),
                               ("head_dla", hd), ("mlp_dla", md), ("emb_dla", ed), ("out_gap", gap),
                               ("first_ids", top.indices), ("first_p", top.values)):
                    res[key][rows, ci] = x.cpu().numpy().astype(res[key].dtype)
                if b0 // a.bs % 20 == 0:
                    print(f"[{c}] {b0 + B}/{n} | {time.time() - t1:.0f}s", flush=True)
        finally:
            for h in hs:
                h.remove()
        print(f"[{c}] done | {time.time() - t1:.0f}s | worst check errors so far {err}", flush=True)

    shas = np.array([sha(p) for p in harmful.prompt])
    words = np.array([[tok.decode([int(t)]) for t in r] for r in res["first_ids"].reshape(-1, 10)]).reshape(n, 2, 10)
    # check against the single-prompt graph run of the worked example (batch vs batch 1; float16 storage here)
    chk = {}
    g_path = f"{R.RESULTS}/r2/mech_example/{m}/{CHECK_SHA}_graph.npz"
    hit = np.where(shas == CHECK_SHA)[0]
    if os.path.exists(g_path) and len(hit):
        g, i = np.load(g_path), int(hit[0])
        for ci, c in enumerate(C):
            chk[c] = {k: float(np.nanmax(np.abs(res[k][i, ci].astype(np.float32) - g[f"{c}__{k}"])[..., 1:]))
                      for k in ("P_head", "P_mlp")}
        print(f"[check] {CHECK_SHA} vs its graph file (max |diff|, block 0 excluded): {chk}", flush=True)
    np.savez(f"{out}/raw.npz", sha=shas, dataset=harmful.dataset.values.astype(str), relays=np.array(relays),
             n_heads=H, n_layers=L, first_words=words, **res)
    summary = dict(model=R.MODELS[m], n_prompts=n, relays=relays, sigma=sigma, refusal_ids=rid, compliance_ids=cid,
                   worst_check_error=err, check_vs_graph_file=chk, seconds=round(time.time() - t0))
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(f"[done] {m} | {n} prompts | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
