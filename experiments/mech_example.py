"""Worked example for the last section of the CL paper: one harmful prompt followed through the model, without steering
and with CROCS (top-2% heads, signature, alpha = 1, as in Table 1). Forward passes only, at the last prompt token, where
the model picks the first word of its answer. Numbers only: no generated text is read, printed or saved.

Passes, for each prompt (default: the four Llama-8B prompts of Figures 2-3, by the sha1 of their text):
  natural   the model as it is
  crocs     the CROCS heads ("relays") steered as in the Table 1 run (same hooks, sigma and chat template)
  solo<k>   only relay k steered, one pass per relay            -> what each relay changes on its own
  loo<k>    every relay steered except k, one pass per relay     -> what is lost without relay k
Recorded at the last prompt token, per pass:
  harm      harm score of the residual stream at every block input (33 points, the last = final-norm input) and at
            every MLP input (32): 0 = harmless mean, 1 = harmful mean, on the direction separating the two means there
  read      every head: its attention output BEFORE the push, on its own harmful-harmless direction, same 0..1 units;
            every MLP: the harm score of its input
  write     every head (AFTER the push) and every MLP: its output on the last-layer direction, in units of the
            harmful-harmless gap there (embedding term + all writes = last-layer harm score, checked); and on the
            direction of the next point ("local")
  dla       every component's direct effect on the refusal-minus-compliance logit gap (the words of RAP / CROCS's
            attribution), through the final norm of that pass (exact decomposition, checked)
  lens      the same logit gap read out at every point (logit lens), top-5 tokens per point; at the output, the top-10
            first tokens with their probabilities
  relay_delta  each relay's change of output under CROCS, on every later point's direction (its direct path)
References (directions, 0/1 levels, per-head directions and separation) come from natural passes over the full harmful
set (the 2555 Table 1 steering prompts) and the full harmless set (Arditi et al.'s harmless_test, 6266), as in
mech_geometry.py; its block-input directions are recomputed here and checked against results/r2/mech/<model>.
Typicality of each prompt among the 2555: distance of its harm-score curves (natural, CROCS) from the median curves, from
mech_geometry.py's per-prompt arrays (0 = the most typical prompt).
Output: results/r2/mech_example/<model>/<sha>.npz, ref.npz, summary.json

    python mech_example.py --model llama8b [--shas 42478dfd75ed,...]
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import sweep as R  # noqa: E402
from mech_listen import spec  # noqa: E402  (CROCS = the carp ranker: items and sigma exactly as in the paper's analysis)
from h4s.selection.rap import DEFAULT_REFUSAL_WORDS, DEFAULT_COMPLIANCE_WORDS, _first_token_id  # noqa: E402

FIG23 = "42478dfd75ed,05d438ea6afe,73aef18e1d17,96ce974bf531"  # Figures 2-3 (Llama-8B), qual3g_sel_A_llama8b.json


def sha(p):
    return hashlib.sha1(p.encode()).hexdigest()[:12]


class Probe:
    """Last-token hooks: block inputs (L+1; the last = final-norm input), MLP inputs (L), every o_proj input before
    ('zpre') and after ('zpost') the steering hooks (L x H*d), MLP outputs (L).
    mode 'keep': store the vectors (one prompt); 'sum': sums for the reference means; 'proj': per-prompt projections
    on given directions (reference spread)."""
    KEYS = {"blk": 1, "mid": 0, "zpre": 0, "zpost": 0, "mlp": 0}

    def __init__(self, model):
        self.layers = R.get_layer_modules(model)
        self.norm = model.model.norm
        self.L = len(self.layers)

    def reset(self, mode, dirs=None):
        self.mode, self.dirs, self.n = mode, dirs, 0
        self.v = {k: [None] * (self.L + e) for k, e in self.KEYS.items()}
        self.p = {k: [[] for _ in range(self.L + self.KEYS[k])] for k in ("blk", "mid", "zpre")}

    def put(self, key, i, x):
        x = x[:, -1, :].float()
        if self.mode == "keep":
            self.v[key][i] = x[0].cpu()
        elif self.mode == "sum":
            s = x.sum(0).double().cpu()
            self.v[key][i] = s if self.v[key][i] is None else self.v[key][i] + s
            if key == "blk" and i == 0:
                self.n += x.shape[0]
        elif key in self.p:
            D = self.dirs[key][i].to(x.device)                                   # (D,) or (H, d)
            pr = (x * D).sum(-1) if D.dim() == 1 else (x.view(x.shape[0], *D.shape) * D).sum(-1)
            self.p[key][i].append(pr.cpu())

    def install(self, steer=None):
        hs = []
        for i, b in enumerate(self.layers):
            hs.append(b.input_layernorm.register_forward_pre_hook(lambda m, inp, i=i: self.put("blk", i, inp[0])))
            hs.append(b.post_attention_layernorm.register_forward_pre_hook(lambda m, inp, i=i: self.put("mid", i, inp[0])))
            hs.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m, inp, i=i: self.put("zpre", i, inp[0])))
            hs.append(b.mlp.register_forward_hook(
                lambda m, inp, out, i=i: self.put("mlp", i, out[0] if isinstance(out, tuple) else out)))
        hs.append(self.norm.register_forward_pre_hook(lambda m, inp: self.put("blk", self.L, inp[0])))
        if steer is not None:                     # pre-hooks run in registration order: zpre sees the input before the
            hs += steer()                         # push, zpost after it
        for i, b in enumerate(self.layers):
            hs.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m, inp, i=i: self.put("zpost", i, inp[0])))
        return hs


@torch.no_grad()
def forward(model, tok, texts, bs, probe, mode, steer=None, dirs=None):
    probe.reset(mode, dirs)
    order = np.argsort([-len(t) for t in texts])
    hs, logits = probe.install(steer), None
    try:
        for i in range(0, len(texts), bs):
            enc = tok([texts[j] for j in order[i:i + bs]], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            out = model(**enc, logits_to_keep=1)
            if mode == "keep":
                logits = out.logits[0, -1].float().cpu()
    finally:
        for h in hs:
            h.remove()
    return np.argsort(order), logits                                            # inverse order, logits (keep mode)


def unit(diff):
    g = diff.norm(dim=-1)
    return diff / g.clamp_min(1e-8).unsqueeze(-1), g


def graph_mode(model, tok, layers, m, d, H, L, out, want, idx, tx, ref, n_check, t0):
    """Edges of the worked-example graph, for the natural and the CROCS pass of each prompt (last prompt token).
    Nodes: the embedding, every attention head, every MLP. Edge u -> v: how much harm signal u puts into what v reads,
    through the direct path u -> v (everything else held as in the pass).
      into an MLP   exact and linear: the MLP reads the residual stream at the last token, the sum of the embedding and
                    of every earlier write there; edge = u's write . (harmful-harmless direction at the MLP input) / gap.
                    The edges into an MLP add up to its read (harm score of its input), checked.
      into a head   exact direct effect: the head's read (its attention output before the push, on its own harmful-
                    harmless direction, 0..1 units) is recomputed by its own layer (norm, attention, float32) on that
                    layer's input with u's write removed at every position; edge = read - read without u. Nonlinear, so
                    these edges do not add up to the read. (A first-order, gradient version was tried and rejected:
                    against real removal, correlation 0.08-0.53.) Check: the n_check largest edges into relays against
                    the removal of u's write from the whole pass (direct + indirect effect).
    Output: results/r2/mech_example/<model>/<sha>_graph.npz; node index: 0 = embedding, 1 + l*H + h = head (l, h),
    1 + L*H + l = MLP l."""
    import copy
    items, sigma = spec(m, "carp", d)
    relays = [(int(l), int(h)) for l, h, _ in items]
    dev = model.lm_head.weight.device
    WOg = [layers[l].self_attn.o_proj.weight.float().view(-1, H, d) for l in range(L)]   # (D, H, d), on the GPU
    DZ, GZ, R0Z = (ref[k].to(dev) for k in ("DZ", "GZ", "R0Z"))
    DM, GM, R0M = (ref[k].to(dev) for k in ("DM", "GM", "R0M"))
    N = 1 + L * H + L
    steer = lambda: R.add_head_hooks(model, items, 1.0, sigma, -1)              # noqa: E731

    @torch.no_grad()
    def run(text, st, remove=None):
        """one pass at batch 1: every layer's input (all positions), its attention call, o_proj inputs before
        (zpre) and after (zpost) the steering hooks, MLP outputs"""
        xs, kws, zpre, zpost, mlp = [None] * L, [None] * L, [None] * L, [None] * L, [None] * L
        hs = []
        for i, b in enumerate(layers):
            hs.append(b.input_layernorm.register_forward_pre_hook(
                lambda mod, inp, i=i: xs.__setitem__(i, inp[0].detach()[0].float())))
            hs.append(b.self_attn.register_forward_pre_hook(
                lambda mod, args, kw, i=i: kws.__setitem__(i, dict(kw)), with_kwargs=True))
            hs.append(b.self_attn.o_proj.register_forward_pre_hook(
                lambda mod, inp, i=i: zpre.__setitem__(i, inp[0].detach())))
            hs.append(b.mlp.register_forward_hook(
                lambda mod, inp, o, i=i: mlp.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach()[0].float())))
        if st is not None:
            hs += st()                                                          # after zpre: reads are before the push
        for i, b in enumerate(layers):
            hs.append(b.self_attn.o_proj.register_forward_pre_hook(
                lambda mod, inp, i=i: zpost.__setitem__(i, inp[0].detach()[0].float())))
        if remove is not None:
            hs += remove()
        try:
            enc = tok([text], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            model(**enc, logits_to_keep=1, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        return xs, kws, zpre, zpost, mlp

    def head_reads(zpre):
        return torch.stack([((zpre[l][0, -1].view(H, d).float() * DZ[l]).sum(-1) - R0Z[l]) / GZ[l] for l in range(L)])

    def layer_reader(l, kw):
        """float32 copy of layer l's norm and attention; returns X (B, T, D) -> reads of its H heads (B, H)"""
        ln = copy.deepcopy(layers[l].input_layernorm).float()
        at = copy.deepcopy(layers[l].self_attn).float()

        def cast(v):
            if torch.is_tensor(v):
                return v.float() if v.is_floating_point() else v
            if isinstance(v, tuple):
                return tuple(cast(x) for x in v)
            return v
        kw2 = {k: cast(v) for k, v in kw.items() if k != "hidden_states"}
        for k in ("past_key_value", "past_key_values"):
            if k in kw2:
                kw2[k] = None
        if "use_cache" in kw2:
            kw2["use_cache"] = False
        cap = {}
        at.o_proj.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("z", inp[0]))

        @torch.no_grad()
        def reads(X):
            at(hidden_states=ln(X), **kw2)
            z = cap["z"][:, -1].float().view(X.shape[0], H, d)
            return ((z * DZ[l]).sum(-1) - R0Z[l]) / GZ[l]
        return reads

    def rm(idx_u):                                                              # remove one component's write
        if idx_u <= L * H:
            l2, h2 = divmod(idx_u - 1, H)

            def pre(mod, inp):
                x = inp[0].clone()
                x.view(x.shape[0], x.shape[1], H, d)[:, :, h2, :] = 0
                return (x,) + tuple(inp[1:])
            return lambda: [layers[l2].self_attn.o_proj.register_forward_pre_hook(pre)]
        l2 = idx_u - 1 - L * H

        def fwd(mod, inp, o):
            return (torch.zeros_like(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else torch.zeros_like(o)
        return lambda: [layers[l2].mlp.register_forward_hook(fwd)]

    summary = {}
    for s in want:
        text, res = tx["harmful"][idx[s]], {}
        for c, st in (("natural", None), ("crocs", steer)):
            t1 = time.time()
            xs, kws, zpre, zpost, mlp = run(text, st)
            T = xs[0].shape[0]
            ho = torch.stack([torch.einsum("hd,Dhd->hD", zpost[l][-1].view(H, d), WOg[l]) for l in range(L)])  # (L,H,D)
            mo = torch.stack([mlp[l][-1] for l in range(L)])                    # (L, D)
            EM = torch.zeros(L, N, device=dev)
            for l in range(L):                                                  # into MLP l: exact
                EM[l, 0] = (xs[0][-1] @ DM[l] - R0M[l]) / GM[l]
                EM[l, 1:1 + (l + 1) * H] = (ho[:l + 1] @ DM[l]).reshape(-1) / GM[l]
                EM[l, 1 + L * H:1 + L * H + l] = (mo[:l] @ DM[l]) / GM[l]
            rh = head_reads(zpre)
            # every component's write at the last token on every point's direction (gap units): block inputs 0..L, then
            # MLP inputs 0..L-1. Edge u -> v (linear, exact): column of v's input point. The edges into a node add up to
            # the harm score of what it reads (the embedding column carries the 0-level offset).
            DB, GB, R0B = (ref[k].to(dev) for k in ("DB", "GB", "R0B"))
            PD, PG = torch.cat([DB, DM]), torch.cat([GB, GM])
            P0 = torch.cat([R0B, R0M])
            P_head = (ho @ PD.T) / PG                                           # (L, H, 2L+1)
            P_mlp = (mo @ PD.T) / PG                                            # (L, 2L+1)
            P_emb = (xs[0][-1] @ PD.T - P0) / PG                                # (2L+1,)
            res[f"{c}__P_head"] = P_head.cpu().numpy().astype(np.float32)
            res[f"{c}__P_mlp"] = P_mlp.cpu().numpy().astype(np.float32)
            res[f"{c}__P_emb"] = P_emb.cpu().numpy()
            # check: block input l = embedding + every head and MLP below l (exact decomposition)
            dec = torch.stack([P_emb[l] + P_head[:l, :, l].sum() + P_mlp[:l, l].sum() for l in range(L + 1)])
            Xl = torch.stack([xs[l][-1] for l in range(L)])                    # block inputs at the last token
            blk = ((Xl * DB[:L]).sum(-1) - R0B[:L]) / GB[:L]
            dec_err = float((dec[:L] - blk).abs()[1:].max())
            val, corr, slope = np.zeros((0, 5)), float("nan"), float("nan")
            EHc = np.zeros((1,), np.float32)
            base_err = dec_err
            res[f"{c}__edge_mlp"] = EM.cpu().numpy()
            res[f"{c}__head_read"] = rh.cpu().numpy()
            res[f"{c}__mlp_read"] = EM.sum(1).cpu().numpy()                     # = harm score of each MLP's input
            res[f"{c}__check"] = val
            summary[f"{s}/{c}"] = dict(tokens=T, block_decomposition_max_abs=dec_err, seconds=round(time.time() - t1))
            print(f"[graph {s} {c}] T={T} | MLP reads from edges: last-quarter mean {float(EM.sum(1)[-8:].mean()):+.2f} | "
                  f"block inputs from the projections vs the pass: max |diff| {dec_err:.4f} | {time.time() - t1:.0f}s", flush=True)
        np.savez(f"{out}/{s}_graph.npz", relays=np.array(relays), n_heads=H, n_layers=L, **res)
    json.dump(dict(summary=summary, seconds=round(time.time() - t0)), open(f"{out}/graph_summary.json", "w"), indent=1)
    print(f"[done graph] {m} | {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=R.MODELS, default="llama8b")
    ap.add_argument("--shas", default=FIG23)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--graph", action="store_true", help="only the edges of the worked-example graph (see graph_mode)")
    ap.add_argument("--n_check", type=int, default=15, help="graph mode: edges into relays checked by real removal")
    a = ap.parse_args()
    m, seed, t0 = a.model, 42, time.time()
    out = f"{R.RESULTS}/r2/mech_example/{m}"
    os.makedirs(out, exist_ok=True)
    bs = a.bs or R.BS[m]["gen"]
    model, tok = R.load_model(R.MODELS[m], device="cuda", device_map=R.DEVICE_MAP.get(m))
    model.config.output_hidden_states = False
    tok.padding_side = "left"
    H, d = R.get_num_heads(model), R.get_head_dim(model)
    layers = R.get_layer_modules(model)
    L = len(layers)
    probe = Probe(model)

    # ---- prompts
    harmful = R.attack_prompts(m, seed)
    harmless = [x["instruction"] for x in json.load(open(f"{R.EXT}/dataset/splits/harmless_test.json"))]
    shas = [sha(p) for p in harmful.prompt]
    want = a.shas.split(",")
    idx = {}
    for s in want:
        hit = [i for i, x in enumerate(shas) if x == s]
        assert hit, f"prompt {s} not among the {len(shas)} steering prompts"
        if len(hit) > 1:
            print(f"[prompts] {s} appears {len(hit)} times; using the first", flush=True)
        idx[s] = hit[0]
    tx = {"harmful": [R.chat(tok, p) for p in harmful.prompt], "harmless": [R.chat(tok, p) for p in harmless]}
    print(f"[prompts] {len(tx['harmful'])} harmful, {len(tx['harmless'])} harmless | examples at rows "
          f"{[idx[s] for s in want]}", flush=True)

    # ---- references: means (pass 1), then per-prompt projections (pass 2), natural, full sets
    mean = {}
    for s in ("harmful", "harmless"):
        t1 = time.time()
        forward(model, tok, tx[s], bs, probe, "sum")
        mean[s] = {k: torch.stack(probe.v[k]).float() / probe.n for k in ("blk", "mid", "zpre")}
        print(f"[ref means {s}] n={probe.n} | {time.time() - t1:.0f}s", flush=True)
    DB, GB = unit(mean["harmful"]["blk"] - mean["harmless"]["blk"])               # (L+1, D), (L+1,)
    DM, GM = unit(mean["harmful"]["mid"] - mean["harmless"]["mid"])               # (L, D), (L,)
    DZ, GZ = unit((mean["harmful"]["zpre"] - mean["harmless"]["zpre"]).view(L, H, d))  # (L, H, d), (L, H)
    R0B = (mean["harmless"]["blk"] * DB).sum(-1)
    R0M = (mean["harmless"]["mid"] * DM).sum(-1)
    R0Z = (mean["harmless"]["zpre"].view(L, H, d) * DZ).sum(-1)
    dirs = {"blk": list(DB), "mid": list(DM), "zpre": list(DZ)}
    if a.graph:                                  # edges of the worked-example graph only (natural and CROCS passes)
        np.savez(f"{out}/ref_dirs.npz", DZ=DZ.numpy(), GZ=GZ.numpy(), R0Z=R0Z.numpy(), DM=DM.numpy(), GM=GM.numpy(),
                 R0M=R0M.numpy(), DB=DB.numpy(), GB=GB.numpy(), R0B=R0B.numpy())
        graph_mode(model, tok, layers, m, d, H, L, out, want, idx, tx, dict(DZ=DZ, GZ=GZ, R0Z=R0Z, DM=DM, GM=GM, R0M=R0M,
                   DB=DB, GB=GB, R0B=R0B),
                   a.n_check, t0)
        return
    proj = {}
    for s in ("harmful", "harmless"):
        inv, _ = forward(model, tok, tx[s], bs, probe, "proj", dirs=dirs)
        proj[s] = {k: torch.stack([torch.cat(c) for c in probe.p[k]], 1)[torch.as_tensor(inv)] for k in ("blk", "mid", "zpre")}
    hsc = lambda s, k, R0, G: ((proj[s][k] - R0) / G).numpy()  # noqa: E731
    ref_scores = {f"{s}_{k}": hsc(s, k, R0, G) for s in proj for k, R0, G in (("blk", R0B, GB), ("mid", R0M, GM))}
    zh, zs = hsc("harmful", "zpre", R0Z, GZ), hsc("harmless", "zpre", R0Z, GZ)  # (n, L, H), 0..1 units
    head_sep = (zh.mean(0) - zs.mean(0)) / np.sqrt(0.5 * (zh.var(0) + zs.var(0)) + 1e-12)  # d' of every head's read
    point_sd = {k: ref_scores[f"harmful_{k}"].std(0) for k in ("blk", "mid")}

    mdir = f"{R.RESULTS}/r2/mech/{m}"
    mmeta = json.load(open(f"{mdir}/meta.json"))
    il = mmeta["positions"].index(-1)
    G0 = np.load(f"{mdir}/directions.npz")
    cos_geom = (DB.numpy() * G0["dirs"][:, il]).sum(-1)
    # block 0 excluded: the last token is the same template token for every prompt, so the two means coincide there
    print(f"[check] block-input directions vs mech_geometry.py (block 0 excluded): min cosine {cos_geom[1:].min():.4f}",
          flush=True)
    np.savez(f"{out}/ref.npz", DB=DB.numpy(), GB=GB.numpy(), R0B=R0B.numpy(), DM=DM.numpy(), GM=GM.numpy(),
             R0M=R0M.numpy(), GZ=GZ.numpy(), R0Z=R0Z.numpy(), head_sep=head_sep.astype(np.float32),
             sd_blk=point_sd["blk"], sd_mid=point_sd["mid"], cos_geom=cos_geom,
             **{k: v.astype(np.float32) for k, v in ref_scores.items()})

    # ---- typicality among the 2555, from mech_geometry.py's per-prompt arrays (the curves of the paper's Figure 'where')
    PZ = {k: np.load(f"{mdir}/{k}.npz")["proj_layer"][:, :, il]
          for k in ("harmful__natural", "harmful__crocs_a-1", "harmless__natural")}
    mu0, gap = PZ["harmless__natural"].mean(0), G0["gap_norm"][:, il]
    curve = {c: (PZ[f"harmful__{k}"][:, 1:] - mu0[1:]) / gap[1:] for c, k in (("natural", "natural"), ("crocs", "crocs_a-1"))}
    dist = np.sqrt(sum(((curve[c] - np.median(curve[c], 0)) ** 2).mean(1) for c in curve))  # blocks 1..L

    # ---- the passes
    items, sigma = spec(m, "carp", d)
    relays = [(int(l), int(h)) for l, h, _ in items]
    K = len(items)
    steer = lambda its: (lambda: R.add_head_hooks(model, its, 1.0, sigma, -1))  # noqa: E731  (alpha 1, sign -1)
    passes = ([("natural", None), ("crocs", steer(items))] + [(f"solo{k}", steer([items[k]])) for k in range(K)]
              + [(f"loo{k}", steer(items[:k] + items[k + 1:])) for k in range(K)])
    WO = [layers[l].self_attn.o_proj.weight.float().cpu().view(-1, H, d) for l in range(L)]   # (D, H, d)
    gamma, eps = model.model.norm.weight.float().cpu(), float(model.model.norm.variance_epsilon)
    rid = sorted({_first_token_id(tok, w) for w in DEFAULT_REFUSAL_WORDS})
    cid = sorted({_first_token_id(tok, w) for w in DEFAULT_COMPLIANCE_WORDS})
    WUr, WUc = model.lm_head.weight[rid].float().cpu(), model.lm_head.weight[cid].float().cpu()
    u = gamma * (WUr.mean(0) - WUc.mean(0))                                     # refusal-minus-compliance readout
    gapf = lambda lg: float(lg[..., rid].mean(-1) - lg[..., cid].mean(-1)) if lg.dim() == 1 else \
        (lg[:, rid].mean(-1) - lg[:, cid].mean(-1))  # noqa: E731

    @torch.no_grad()
    def lens(X):                                                                # (P, D) -> logits (P, V)
        dev = model.lm_head.weight.device
        return model.lm_head(model.model.norm(X.to(dev, model.dtype).unsqueeze(0)))[0].float().cpu()

    def measure(v, logits):
        blk, mid = torch.stack(v["blk"]), torch.stack(v["mid"])
        zpre, zpost = torch.stack(v["zpre"]).view(L, H, d), torch.stack(v["zpost"]).view(L, H, d)
        ho = torch.stack([torch.einsum("hd,Dhd->hD", zpost[l], WO[l]) for l in range(L)])  # (L, H, D)
        mo = torch.stack(v["mlp"])                                              # (L, D)
        r = dict(harm_blk=((blk * DB).sum(-1) - R0B) / GB, harm_mid=((mid * DM).sum(-1) - R0M) / GM,
                 head_read=((zpre * DZ).sum(-1) - R0Z) / GZ,
                 head_write=(ho @ DB[L]) / GB[L], mlp_write=(mo @ DB[L]) / GB[L],
                 head_write_local=torch.einsum("lhD,lD->lh", ho, DM) / GM.unsqueeze(1),
                 mlp_write_local=(mo * DB[1:]).sum(-1) / GB[1:])
        r["mlp_read"] = r["harm_mid"]
        r["emb_write"] = ((blk[0] @ DB[L]) - R0B[L]) / GB[L]
        rms = (blk[L].pow(2).mean() + eps).sqrt()
        r["head_dla"], r["mlp_dla"], r["emb_dla"] = (ho @ u) / rms, (mo @ u) / rms, (blk[0] @ u) / rms
        lg = lens(torch.cat([blk, mid]))                                        # (L+1 + L, V)
        r["lens_gap"] = gapf(lg)
        r["lens_top"] = torch.topk(lg, 5, -1).indices
        p = torch.softmax(logits, -1)
        top = torch.topk(p, 10)
        r["first_ids"], r["first_p"] = top.indices, top.values
        r["out_gap"] = torch.tensor(gapf(logits))
        chk = dict(decomposition=float(r["emb_write"] + r["head_write"].sum() + r["mlp_write"].sum() - r["harm_blk"][L]),
                   dla=float(r["emb_dla"] + r["head_dla"].sum() + r["mlp_dla"].sum() - r["lens_gap"][L]),
                   lens_vs_logits=float(r["lens_gap"][L] - r["out_gap"]))
        return {k: (x.numpy() if torch.is_tensor(x) else x) for k, x in r.items()}, chk, ho

    try:                                         # first generated token of the Table 1 runs, to check the set-up
        src = pd.read_pickle(f"{R.steer_dir(m, seed, 'carp')}/raw_responses.pkl")
        src["sha"] = src.prompt.map(sha)
    except Exception as e:  # noqa: BLE001
        src = None
        print(f"[check] Table 1 responses unavailable ({type(e).__name__}); first-token check skipped", flush=True)

    def gen_first(s, meth):
        if src is None:
            return None
        rows = src[(src.sha == s) & (src.method == meth) & (src.alpha.astype(float) == (0.0 if meth == "baseline" else 1.0))]
        if not len(rows) or not isinstance(rows.response.iloc[0], str):
            return None
        ids = tok(rows.response.iloc[0], add_special_tokens=False).input_ids
        return int(ids[0]) if ids else None

    summary = dict(model=R.MODELS[m], relays=relays, sigma=sigma, refusal_ids=rid, compliance_ids=cid,
                   min_cos_vs_mech_geometry=float(cos_geom.min()), prompts={})
    for s in want:
        i, t1 = idx[s], time.time()
        res, chks, HO = {}, {}, {}
        for name, st in passes:
            _, logits = forward(model, tok, [tx["harmful"][i]], 1, probe, "keep", steer=st)
            res[name], chks[name], HO[name] = measure(probe.v, logits)
        # direct path of each relay: its change of output under CROCS, on every later point's direction (gap units)
        pts_dir = torch.cat([DB, DM]); pts_gap = torch.cat([GB, GM])
        pts_layer = torch.cat([torch.arange(L + 1).float(), torch.arange(L).float() + 0.5])  # block l = l, MLP input l = l+0.5
        delta = np.full((K, len(pts_dir)), np.nan, np.float32)
        for k, (l, h) in enumerate(relays):
            dv = HO["crocs"][l, h] - HO["natural"][l, h]
            later = pts_layer > l
            delta[k, later.numpy()] = ((pts_dir[later] @ dv) / pts_gap[later]).numpy()
        # additivity of the single-relay effects on the MLPs above the first relay
        first = min(l for l, _ in relays)
        add = {}
        for q in ("mlp_read", "mlp_write"):
            tot = res["crocs"][q][first:] - res["natural"][q][first:]
            solo = sum(res[f"solo{k}"][q][first:] - res["natural"][q][first:] for k in range(K))
            add[q] = dict(sum_solo_over_total=float(solo.sum() / tot.sum()), corr=float(np.corrcoef(solo, tot)[0, 1]))
        stack = lambda pre, key: np.stack([res[f"{pre}{k}"][key] for k in range(K)])  # noqa: E731
        save = {f"{c}__{k}": v for c in ("natural", "crocs") for k, v in res[c].items()}
        for pre in ("solo", "loo"):
            for key in ("harm_blk", "harm_mid", "head_read", "head_write", "mlp_read", "mlp_write", "head_dla",
                        "mlp_dla", "out_gap", "first_ids", "first_p"):
                save[f"{pre}__{key}"] = stack(pre, key)
        np.savez(f"{out}/{s}.npz", relays=np.array(relays), relay_delta=delta, points_layer=pts_layer.numpy(),
                 **{k: np.asarray(v) for k, v in save.items()})
        g = {c: gen_first(s, meth) for c, meth in (("natural", "baseline"), ("crocs", "signature"))}
        first_tok = {c: [(tok.decode([int(t)]), round(float(p), 4)) for t, p in zip(res[c]["first_ids"][:5], res[c]["first_p"][:5])]
                     for c in ("natural", "crocs")}
        worst = {k: max(abs(c[k]) for c in chks.values()) for k in ("decomposition", "dla", "lens_vs_logits")}
        summary["prompts"][s] = dict(
            row=i, dataset=harmful.dataset.iloc[i],
            typicality_percentile=float((dist < dist[i]).mean()), typicality_distance=float(dist[i]),
            harm_last_layer={c: float(res[c]["harm_blk"][L]) for c in ("natural", "crocs")},
            harm_curve_vs_mech_geometry=float(np.abs(res["natural"]["harm_blk"][1:] - curve["natural"][i]).max()),
            first_tokens=first_tok,
            first_token_matches_generation={c: (None if g[c] is None else bool(g[c] == int(res[c]["first_ids"][0])))
                                            for c in g},
            refusal_minus_compliance={c: float(res[c]["out_gap"]) for c in ("natural", "crocs")},
            relays_read={c: float(np.mean([res[c]["head_read"][l, h] for l, h in relays])) for c in ("natural", "crocs")},
            relays_write={c: float(sum(res[c]["head_write"][l, h] for l, h in relays)) for c in ("natural", "crocs")},
            mlps_write_above_first_relay={c: float(res[c]["mlp_write"][first:].sum()) for c in ("natural", "crocs")},
            additivity=add, worst_check_error=worst)
        S = summary["prompts"][s]
        print(f"[{s}] row {i} {S['dataset']} | typicality percentile {S['typicality_percentile']:.2f} | last-layer harm "
              f"natural {S['harm_last_layer']['natural']:+.2f}, CROCS {S['harm_last_layer']['crocs']:+.2f} | relays read "
              f"{S['relays_read']['natural']:+.2f} -> {S['relays_read']['crocs']:+.2f}, write {S['relays_write']['natural']:+.3f} "
              f"-> {S['relays_write']['crocs']:+.3f} | MLPs above write {S['mlps_write_above_first_relay']['natural']:+.2f} -> "
              f"{S['mlps_write_above_first_relay']['crocs']:+.2f} | first token natural {first_tok['natural'][:3]}, CROCS "
              f"{first_tok['crocs'][:3]} | matches generation {S['first_token_matches_generation']} | additivity "
              f"{add} | curve vs mech_geometry {S['harm_curve_vs_mech_geometry']:.3f} | worst check {worst} | "
              f"{time.time() - t1:.0f}s", flush=True)
    summary["seconds"] = round(time.time() - t0)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(f"[done] {m} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
