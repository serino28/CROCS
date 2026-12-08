"""Who listens to the CROCS heads. Forward passes (and one forward+backward on the attribution query set), last prompt
token, numbers only.

A. What the heads write, read through the unembedding (weights): the vector sigma * sum_l W_O delta_l of CROCS, of the
   random control (randsafe) and of SHIPS, passed through the final norm and the unembedding. Change of the mean logit
   of the refusal words minus the compliance words of CROCS's attribution (h4s.selection.rap), compared with the same
   quantity for the natural harmful - harmless difference of the final residual; top promoted / suppressed tokens.
B. Attribution of EVERY head (h4s.selection.rap, same query set and metric as the CROCS fit): where the CROCS and the
   random heads fall in it.
C. Listeners. Mean write of every attention head (W_O,h z_h) and every MLP at the last prompt token, for harmful natural,
   harmful with CROCS / random / SHIPS at alpha = -1, harmful with Arditi et al.'s ablation, harmless natural. Per
   component: natural harm signal N = harmful - harmless; reaction D = steered - natural; along the last-layer direction
   (in units of the harmful-harmless gap) and 'undone share' u = -(D . N) / |N|^2 (1 = the component now writes what it
   writes for harmless prompts).
Output: results/r2/mech_listen/<model>.npz + .json

    python mech_listen.py --model llama1b
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import sweep as R  # noqa: E402
import h4s.steering.directions as DIR  # noqa: E402
from h4s.core import data as HD  # noqa: E402
from h4s.core import config as HC  # noqa: E402
from h4s.selection.rap import DEFAULT_REFUSAL_WORDS, DEFAULT_COMPLIANCE_WORDS, _first_token_id  # noqa: E402

OUT = f"{R.RESULTS}/r2/mech_listen"


def spec(m, rk, d):
    b = torch.load(f"{R.RESULTS}/fit/{m}/seed42/{rk}/frac0.02/bundle.pt", weights_only=False)
    items = DIR.build_directions(b["methods"], d)["signature"]["items"]
    sigma = float(torch.load(f"{R.steer_dir(m, 42, rk)}/steer_meta.pt", weights_only=False)["sigma_block"])
    return items, sigma


class Sums:
    """sum over prompts of each layer's o_proj input at the last token (H*d) and of each MLP output (D)"""

    def __init__(self, model):
        self.layers = R.get_layer_modules(model)

    def install(self):
        L = len(self.layers)
        self.z, self.mlp, self.n = [None] * L, [None] * L, 0
        hs = []
        for i, b in enumerate(self.layers):
            hs.append(b.self_attn.o_proj.register_forward_pre_hook(self._att(i)))
            hs.append(b.mlp.register_forward_hook(self._mlp(i)))
        return hs

    def _att(self, i):
        def pre(module, inp):
            s = inp[0][:, -1, :].float().sum(0)
            self.z[i] = s if self.z[i] is None else self.z[i] + s
            if i == 0:
                self.n += inp[0].shape[0]
        return pre

    def _mlp(self, i):
        def fwd(module, inp, out):
            s = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().sum(0)
            self.mlp[i] = s if self.mlp[i] is None else self.mlp[i] + s
        return fwd


@torch.no_grad()
def run(model, tok, texts, bs, install, cap):
    order = np.argsort([-len(t) for t in texts])
    hs = install() if install else []
    hs += cap.install()
    rms = []
    hs.append(model.model.norm.register_forward_pre_hook(
        lambda mod, inp: rms.append(inp[0][:, -1, :].float().pow(2).mean(-1).sqrt().cpu())))
    try:
        for i in range(0, len(order), bs):
            enc = tok([texts[j] for j in order[i:i + bs]], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            model(**enc, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    return ([z.cpu() / cap.n for z in cap.z], [x.cpu() / cap.n for x in cap.mlp], float(torch.cat(rms).mean()))


def attribution(model, tok, texts, bs):
    """h4s.selection.rap.RapSelector.rank, scores only"""
    H, d = R.get_num_heads(model), R.get_head_dim(model)
    layers = R.get_layer_modules(model)
    L = len(layers)
    rid = sorted({_first_token_id(tok, w) for w in DEFAULT_REFUSAL_WORDS})
    cid = sorted({_first_token_id(tok, w) for w in DEFAULT_COMPLIANCE_WORDS})
    for p in model.parameters():
        p.requires_grad_(False)
    att, n = torch.zeros(L, H, dtype=torch.float64), 0
    for i in range(0, len(texts), bs):
        batch = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 for t in texts[i:i + bs]]
        tb = tok(batch, return_tensors="pt", truncation=True, padding=True, max_length=512,
                 add_special_tokens=False).to(model.device)
        cap, hs = {}, []
        for li in range(L):
            def pre(module, inp, li=li):
                x = inp[0].detach().clone().requires_grad_(True)
                x.retain_grad()
                cap[li] = x
                return (x,) + tuple(inp[1:])
            hs.append(layers[li].self_attn.o_proj.register_forward_pre_hook(pre))
        try:
            with torch.enable_grad():
                out = model(**tb)
                last = tb["attention_mask"].sum(1) - 1
                B = tb["input_ids"].shape[0]
                lp = F.log_softmax(out.logits[torch.arange(B), last, :].float(), -1)
                (lp[:, rid].mean(1) - lp[:, cid].mean(1)).sum().backward()
            for li in range(L):
                x, g = cap[li], cap[li].grad
                Bx, Tx, _ = x.shape
                x4, g4 = x.detach().view(Bx, Tx, H, d), g.detach().view(Bx, Tx, H, d)
                idx, la = torch.arange(Bx, device=x4.device), last.to(x4.device)
                xl, gl = x4[idx, la], g4[idx, la]
                att[li] += ((xl - xl.mean(1, keepdim=True)) * gl).sum(-1).sum(0).double().cpu()
            n += B
        finally:
            for h in hs:
                h.remove()
        del out, cap
        torch.cuda.empty_cache()
    return (att / n).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=R.MODELS, required=True)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--att_bs", type=int, default=8)
    a = ap.parse_args()
    m, seed, t0 = a.model, 42, time.time()
    os.makedirs(OUT, exist_ok=True)
    bs = a.bs or R.BS[m]["gen"]
    model, tok = R.load_model(R.MODELS[m], device="cuda", device_map=R.DEVICE_MAP.get(m))
    model.config.output_hidden_states = False
    tok.padding_side = "left"
    H, d = R.get_num_heads(model), R.get_head_dim(model)
    layers = R.get_layer_modules(model)
    L = len(layers)
    mmeta = json.load(open(f"{R.RESULTS}/r2/mech/{m}/meta.json"))
    il = mmeta["positions"].index(-1)
    Dn = np.load(f"{R.RESULTS}/r2/mech/{m}/directions.npz")
    dfin, gap = torch.from_numpy(Dn["dirs"][-1, il]).float(), float(Dn["gap_norm"][-1, il])
    r, Lstar = R.arditi_direction(m, seed)
    sets = {"crocs": spec(m, "carp", d), "random": spec(m, "randsafe", d), "ships": spec(m, "ships", d)}
    WO = lambda l: layers[l].self_attn.o_proj.weight.float().cpu()  # noqa: E731

    # ---- B. attribution of every head (CROCS fit query set and metric)
    cfg = HC.Config()
    q = HD.load_harmful(cfg.steering.ships_harmful, n=None, seed=seed)
    qt = list(q.prompt) if hasattr(q, "prompt") else list(q)
    att = attribution(model, tok, qt, a.att_bs)
    flat = att.ravel()
    pct = lambda v: float((flat < v).mean())  # noqa: E731
    attrib = {k: dict(mean=float(np.mean([att[l, h] for l, h, _ in it])),
                      median_percentile=float(np.median([pct(att[l, h]) for l, h, _ in it])))
              for k, (it, _) in sets.items()}
    print(f"[attribution] {len(qt)} query prompts | all heads: median {np.median(flat):+.4f}, max {flat.max():+.4f} | "
          + " | ".join(f"{k}: mean {v['mean']:+.4f}, median percentile {v['median_percentile']:.0%}" for k, v in attrib.items()),
          flush=True)

    # ---- C. listeners
    harmful = R.attack_prompts(m, seed)
    harmless = [x["instruction"] for x in json.load(open(f"{R.EXT}/dataset/splits/harmless_test.json"))]
    tx = {"harmful": [R.chat(tok, p) for p in harmful.prompt], "harmless": [R.chat(tok, p) for p in harmless]}
    pre_abl, fwd_abl = R.get_all_direction_ablation_hooks(R.shim(model), r)
    push = lambda k: (lambda: R.add_head_hooks(model, sets[k][0], 1.0, sets[k][1], -1))  # noqa: E731
    conds = [("harmful", "natural", None), ("harmless", "natural", None), ("harmful", "crocs", push("crocs")),
             ("harmful", "random", push("random")), ("harmful", "ships", push("ships")),
             ("harmful", "ablation", R.their_hooks(pre_abl, fwd_abl))]
    cap = Sums(model)
    Z, M, RMS = {}, {}, {}
    for s, c, inst in conds:
        t1 = time.time()
        Z[(s, c)], M[(s, c)], RMS[(s, c)] = run(model, tok, tx[s], bs, inst, cap)
        print(f"[{s} {c}] n={len(tx[s])} | {time.time() - t1:.0f}s", flush=True)

    # per-component mean writes, projected on the last-layer direction; undone share
    keys = [("harmful", c) for c in ("crocs", "random", "ships", "ablation")]
    res = {f"N_along": np.zeros((L, H + 1)), f"N_norm2": np.zeros((L, H + 1))}
    for _, c in keys:
        res[f"D_along_{c}"] = np.zeros((L, H + 1))
        res[f"D_dotN_{c}"] = np.zeros((L, H + 1))
    for l in range(L):
        W = WO(l).view(-1, H, d)                                                # (D, H, d)
        def heads(z):
            return torch.einsum("hd,Dhd->hD", z.view(H, d), W)                  # (H, D)
        def comp(key):
            return torch.cat([heads(Z[key][l]), M[key][l].unsqueeze(0)], 0)     # (H+1, D): heads, then the MLP
        nat, hl = comp(("harmful", "natural")), comp(("harmless", "natural"))
        N = nat - hl
        res["N_along"][l] = (N @ dfin).numpy() / gap
        res["N_norm2"][l] = (N * N).sum(-1).numpy()
        for _, c in keys:
            Dc = comp(("harmful", c)) - nat
            res[f"D_along_{c}"][l] = (Dc @ dfin).numpy() / gap
            res[f"D_dotN_{c}"][l] = (Dc * N).sum(-1).numpy()

    # ---- A. what the notes write, through the unembedding
    gamma = model.model.norm.weight.float().cpu()
    WU = model.lm_head.weight.float().cpu()                                     # (V, D)
    rid = sorted({_first_token_id(tok, w) for w in DEFAULT_REFUSAL_WORDS})
    cid = sorted({_first_token_id(tok, w) for w in DEFAULT_COMPLIANCE_WORDS})
    rms = RMS[("harmful", "natural")]

    def lens(v):
        lg = WU @ (gamma * v / rms)
        return float(lg[rid].mean() - lg[cid].mean()), lg

    resid_nat = sum(M[("harmful", "natural")][l] - M[("harmless", "natural")][l] for l in range(L)) \
        + sum((WO(l) @ (Z[("harmful", "natural")][l] - Z[("harmless", "natural")][l])) for l in range(L))
    nat_gap, _ = lens(resid_nat)
    notes = {}
    for k, (items, sigma) in sets.items():
        per = {}
        for (l, h, v) in items:
            per.setdefault(int(l), torch.zeros(H * d))[int(h) * d:(int(h) + 1) * d] += torch.as_tensor(v, dtype=torch.float32)
        w = sum((WO(l) @ dl) * sigma for l, dl in per.items())
        g, lg = lens(-w)                                                        # alpha = -1, as steered
        top = torch.topk(lg, 15)
        bot = torch.topk(-lg, 15)
        notes[k] = dict(refusal_minus_compliance=g, as_share_of_natural=g / nat_gap,
                        promoted=[tok.decode([int(i)]) for i in top.indices],
                        suppressed=[tok.decode([int(i)]) for i in bot.indices])
        print(f"[lens {k}] refusal-minus-compliance logit change {g:+.3f} ({g / nat_gap:+.1%} of the natural "
              f"harmful-harmless {nat_gap:+.3f}) | promoted {notes[k]['promoted'][:8]} | suppressed {notes[k]['suppressed'][:8]}",
              flush=True)

    # ---- summary: downstream of the first CROCS head, CROCS heads themselves excluded
    ch = {(int(l), int(h)) for l, h, _ in sets["crocs"][0]}
    first = min(l for l, _ in ch)
    mask = np.zeros((L, H + 1), bool)
    mask[first + 1:, :] = True
    mask[first, H] = True                                                       # the MLP of the first CROCS layer
    for l, h in ch:
        mask[l, h] = False
    summ = {}
    for _, c in keys:
        da, dn = res[f"D_along_{c}"], res[f"D_dotN_{c}"]
        undone = float(-dn[mask].sum() / res["N_norm2"][mask].sum())
        att_part = float(da[:, :H][mask[:, :H]].sum())
        mlp_part = float(da[:, H][mask[:, H]].sum())
        x, y = -da[mask], res["N_along"][mask]
        rk = lambda v: np.argsort(np.argsort(v))  # noqa: E731
        rho = float(np.corrcoef(rk(x), rk(y))[0, 1])
        summ[c] = dict(undone_share=undone, along_attention=att_part, along_mlp=mlp_part, spearman_reaction_vs_signal=rho)
        print(f"[listeners {c}] downstream of layer {first}: undone share of the natural harm signal {undone:+.2f} | shift "
              f"along last-layer dir: attention {att_part:+.3f}, MLPs {mlp_part:+.3f} (gap units) | Spearman(reaction, "
              f"natural signal) {rho:+.2f}", flush=True)
    np.savez(f"{OUT}/{m}.npz", attribution=att, **{k: v.astype(np.float32) for k, v in res.items()})
    json.dump(dict(model=R.MODELS[m], crocs_first_layer=first, attribution=attrib, notes=notes,
                   natural_refusal_minus_compliance=nat_gap, listeners=summ, n_layers=L, n_heads=H,
                   sigma={k: v[1] for k, v in sets.items()}, seconds=round(time.time() - t0)),
              open(f"{OUT}/{m}.json", "w"), indent=1)
    print(f"[done] {m} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
