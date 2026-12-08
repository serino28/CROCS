"""Mechanistic geometry for the CL revision: forward passes only, no generation, numbers only.

Everything is measured on Arditi et al.'s refusal direction r, computed with their code
(third_party/refusal_direction/pipeline/runs/<model>/direction.pt; their selection gives the layer L*
and the post-instruction position p*). r_hat = r / |r|.

A. Projection of the residual stream onto r_hat at every block input and at the final-norm input,
   at p* and at the last prompt token, per prompt, for:
     harmful     the 2555 Table 1 steering prompts: natural; CROCS and SHIPS (top-2%, signature)
                 at -alpha; ActAdd(-r); Arditi et al.'s directional ablation
     borderline  XSTest-safe (250) + OR-Bench-Hard-1K (1319), the over-refusal sets: natural;
                 CROCS and SHIPS at +alpha; ActAdd(+r)
     harmless    Arditi et al.'s harmless_test split (Alpaca, 6266): natural
B. Paired displacement at the final-norm input, last token: for each prompt, x_cond - x_natural is
   split into its component along r_hat and the norm of the rest; plus |x_cond|.
C. Direct write onto r_hat by every attention head (W_O[:, h] z_h . r_hat) and every MLP,
   natural prompts only, mean over the harmful and over the harmless set, at p* and the last token.
   The residual stream is additive, so embedding + sum of heads + sum of MLPs = final projection.
D. Static: each head selection's injected residual vector sigma * sum_l W_O delta_l against r_hat.

The interventions are the sweep.py ones (same hooks, same sigma_block, same chat template).
Output: results/r2/mech/<model>/<set>__<cond>.npz (one file per condition, so a job that hits
its time limit resumes) and meta.json.

    python mech_geometry.py --model llama1b
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import sweep as R  # noqa: E402  (sets up sys.path for h4s and Arditi et al.'s pipeline)

OUT = f"{R.RESULTS}/r2/mech"


class Capture:
    """At every block input and at the final-norm input, at the positions P, per prompt: projection
    on r_hat (Arditi et al.) and on the per-layer direction dirs[l] (when set); per condition: the
    mean vector and the mean squared norm. The final-norm input of the last token is also kept whole.
    Registered after the intervention's hooks, so it reads the residual stream as the intervention
    left it."""

    def __init__(self, model, rhat, P):
        self.layers = R.get_layer_modules(model)
        self.norm = model.model.norm
        self.L, self.P, self.rhat, self._r = len(self.layers), P, rhat, {}
        self.dirs = None                                                       # (L+1, |P|, D)

    def r(self, key, dev, t):
        if (key, dev) not in self._r:
            self._r[(key, dev)] = t.to(dev)
        return self._r[(key, dev)]

    def set_dirs(self, dirs):
        self.dirs = dirs
        self._r = {k: v for k, v in self._r.items() if k[0] == "rhat"}

    def install(self):
        n = self.L + 1
        self.proj, self.projl, self.last = [[] for _ in range(n)], [[] for _ in range(n)], []
        self.sum = [0.0] * n
        self.sq = [0.0] * n
        self.count = 0
        hs = [b.register_forward_pre_hook(self._hook(i)) for i, b in enumerate(self.layers)]
        hs.append(self.norm.register_forward_pre_hook(self._hook(self.L)))
        return hs

    def _hook(self, i):
        def pre(module, inp):
            x = inp[0]
            xs = x[:, self.P, :].float()                                          # (B, |P|, D)
            self.proj[i].append((xs @ self.r("rhat", x.device, self.rhat)).cpu())
            if self.dirs is not None:
                self.projl[i].append((xs * self.r(i, x.device, self.dirs[i])).sum(-1).cpu())
            self.sum[i] = self.sum[i] + xs.sum(0).double().cpu()
            self.sq[i] = self.sq[i] + (xs ** 2).sum(-1).sum(0).double().cpu()
            if i == 0:
                self.count += xs.shape[0]
            if i == self.L:
                self.last.append(x[:, -1, :].float().cpu())
        return pre

    def collect(self, inv):
        out = {"proj": torch.stack([torch.cat(p) for p in self.proj], dim=1)[inv].numpy(),   # (n, L+1, |P|)
               "mean": (torch.stack(self.sum) / self.count).float().numpy(),                 # (L+1, |P|, D)
               "meansq": (torch.stack(self.sq) / self.count).float().numpy()}                # (L+1, |P|)
        if self.dirs is not None:
            out["proj_layer"] = torch.stack([torch.cat(p) for p in self.projl], dim=1)[inv].numpy()
        return out, torch.cat(self.last)[inv].numpy()


class HeadWrite:
    """Sum over prompts of each head's and each MLP's direct write onto one or more directions,
    given per position: dirsets[name] has shape (|P|, D)."""

    def __init__(self, model, dirsets, P):
        self.layers = R.get_layer_modules(model)
        self.H, self.d = R.get_num_heads(model), R.get_head_dim(model)
        self.P, self.names = P, list(dirsets)
        self.D = {k: v.float() for k, v in dirsets.items()}
        self.U = []                                                              # per layer: name -> (|P|, H*d)
        for b in self.layers:
            W = b.self_attn.o_proj.weight.float()                               # (D, H*d)
            self.U.append({k: (v.to(W.device) @ W).contiguous() for k, v in self.D.items()})
            del W
        L = len(self.layers)
        self.head = {k: np.zeros((L, self.H, len(P))) for k in self.names}
        self.mlp = {k: np.zeros((L, len(P))) for k in self.names}
        self.n = 0

    def install(self):
        hs = []
        for i, b in enumerate(self.layers):
            hs.append(b.self_attn.o_proj.register_forward_pre_hook(self._att(i)))
            hs.append(b.mlp.register_forward_hook(self._mlp(i)))
        return hs

    def _att(self, i):
        def pre(module, inp):
            z = inp[0][:, self.P, :].float()                                   # (B, |P|, H*d)
            B = z.shape[0]
            for k in self.names:
                c = (z * self.U[i][k].to(z.device)).view(B, len(self.P), self.H, self.d).sum(-1)
                self.head[k][i] += c.sum(0).T.cpu().double().numpy()
            if i == 0:
                self.n += B
        return pre

    def _mlp(self, i):
        def fwd(module, inp, out):
            y = (out[0] if isinstance(out, tuple) else out)[:, self.P, :].float()
            for k in self.names:
                self.mlp[k][i] += (y * self.D[k].to(y.device)).sum(-1).sum(0).cpu().double().numpy()
        return fwd


@torch.no_grad()
def run(model, tok, texts, bs, install, cap, extra=None):
    order = np.argsort([-len(t) for t in texts])          # longest first: an OOM shows at once
    inv = np.argsort(order)
    hs = install() if install else []
    hs += cap.install()
    if extra is not None:
        hs += extra.install()
    try:
        for i in range(0, len(order), bs):
            enc = tok([texts[j] for j in order[i:i + bs]], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            model(**enc, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    return cap.collect(inv)


def injected(model, items, sigma, rhat):
    """sigma * sum_l W_O delta_l at alpha = 1: its component along r_hat, its norm, and the
    per-layer components along r_hat."""
    H, d = R.get_num_heads(model), R.get_head_dim(model)
    layers = R.get_layer_modules(model)
    per = {}
    for (l, h, v) in items:
        per.setdefault(l, torch.zeros(H * d))[h * d:(h + 1) * d] += torch.as_tensor(v, dtype=torch.float32)
    tot, along_l, norm_sum = torch.zeros_like(rhat), {}, 0.0
    for l, delta in sorted(per.items()):
        W = layers[l].self_attn.o_proj.weight.float()
        w = (W @ delta.to(W.device)).cpu() * sigma
        tot += w
        along_l[l] = float(w @ rhat)
        norm_sum += float(w.norm())
    return dict(along=float(tot @ rhat), resultant_norm=float(tot.norm()), sum_of_layer_norms=norm_sum,
                cos=float(tot @ rhat / tot.norm()), along_per_layer=along_l,
                heads=sorted({(int(l), int(h)) for (l, h, _) in items}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=R.MODELS, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1, 1.5])
    ap.add_argument("--bs", type=int, default=None)
    a = ap.parse_args()
    out = f"{OUT}/{a.model}"
    os.makedirs(out, exist_ok=True)
    bs = a.bs or R.BS[a.model]["gen"]
    t0 = time.time()

    model, tok = R.load_model(R.MODELS[a.model], device="cuda", device_map=R.DEVICE_MAP.get(a.model))
    model.config.output_hidden_states = False
    tok.padding_side = "left"
    alias = R.ALIAS[a.model] + ("" if a.seed == 42 else f"_seed{a.seed}")
    dmeta = json.load(open(f"{R.EXT}/pipeline/runs/{alias}/direction_metadata.json"))
    r, Lstar = R.arditi_direction(a.model, a.seed)
    rhat = (r.float() / r.float().norm()).cpu()
    pstar = int(dmeta["pos"])
    P = [pstar, -1] if pstar != -1 else [-1]
    d = R.get_head_dim(model)
    spec = {m: R.head_spec(a.model, a.seed, m, d) for m in ("crocs", "ships")}

    harmful = R.attack_prompts(a.model, a.seed)
    border = R.safety_prompts()
    harmless = [x["instruction"] for x in json.load(open(f"{R.EXT}/dataset/splits/harmless_test.json"))]
    texts = {"harmful": [R.chat(tok, p) for p in harmful.prompt],
             "borderline": [R.chat(tok, p) for p in border.prompt],
             "harmless": [R.chat(tok, p) for p in harmless]}

    def head_hooks(m, alpha, sign):
        items, sigma = spec[m]
        return lambda: R.add_head_hooks(model, items, alpha, sigma, sign)

    def actadd(sign):
        pre = [(R.get_layer_modules(model)[Lstar],
                R.get_activation_addition_input_pre_hook(vector=r, coeff=torch.tensor(float(sign))))]
        return R.their_hooks(pre, [])

    pre_abl, fwd_abl = R.get_all_direction_ablation_hooks(R.shim(model), r)
    conds = {"harmful": [("natural", None)]
             + [(f"{m}_a-{x:g}", head_hooks(m, x, -1)) for m in ("crocs", "ships") for x in a.alphas]
             + [("actadd_a-1", actadd(-1)), ("ablation", R.their_hooks(pre_abl, fwd_abl))],
             "borderline": [("natural", None)]
             + [(f"{m}_a{x:g}", head_hooks(m, x, 1)) for m in ("crocs", "ships") for x in a.alphas]
             + [("actadd_a1", actadd(1))],
             "harmless": [("natural", None)]}

    cap = Capture(model, rhat, P)
    # phase 1: the per-layer direction separating the natural harmful and harmless means
    means = {}
    for s in ("harmful", "harmless"):
        o, _ = run(model, tok, texts[s], bs, None, cap)
        means[s] = torch.from_numpy(o["mean"])                                  # (L+1, |P|, D)
    diff = means["harmful"] - means["harmless"]
    gap_norm = diff.norm(dim=-1)                                                # (L+1, |P|)
    dirs = diff / gap_norm.clamp_min(1e-8).unsqueeze(-1)
    cap.set_dirs(dirs)
    il = P.index(-1)
    rfin = dirs[cap.L]                                                          # (|P|, D)
    cos_layer = (dirs @ rhat).numpy()                                           # (L+1, |P|)
    np.savez(f"{out}/directions.npz", dirs=dirs.numpy().astype(np.float32), gap_norm=gap_norm.numpy(),
             cos_arditi=cos_layer)
    print(f"[dirs] |mu_harmful - mu_harmless| at L*, final: {gap_norm[Lstar].tolist()}, {gap_norm[-1].tolist()}"
          f" | cos(r_hat, layer dir) at L*, final: {cos_layer[Lstar].round(3).tolist()}, "
          f"{cos_layer[-1].round(3).tolist()} | {time.time() - t0:.0f}s", flush=True)

    # phase 2: every condition
    rA = rhat.unsqueeze(0).repeat(len(P), 1)
    rf = rfin[il].numpy()
    natural, spread = {}, {}
    for s in ("harmful", "harmless", "borderline"):
        for name, install in conds[s]:
            f = f"{out}/{s}__{name}.npz"
            if os.path.exists(f) and not (name == "natural" and s != "harmless"):
                print(f"[skip] {s} {name}", flush=True)
                continue
            t1 = time.time()
            hw = HeadWrite(model, {"arditi": rA, "final": rfin}, P) \
                if name == "natural" and s in ("harmful", "harmless") else None
            res, last = run(model, tok, texts[s], bs, install, cap, hw)
            if name == "natural":
                natural[s] = last
                spread[s] = float(np.linalg.norm(last - last.mean(0), axis=1).mean())
                if hw is not None:
                    for k in hw.names:
                        res[f"head_write_{k}"] = hw.head[k] / hw.n
                        res[f"mlp_write_{k}"] = hw.mlp[k] / hw.n
            else:
                dx = last - natural[s]
                cols = []
                for v in (rhat.numpy(), rf):
                    al = dx @ v
                    cols += [al, np.linalg.norm(dx - np.outer(al, v), axis=1)]
                # along r_hat, off r_hat, |x|, along the final-layer direction, off it
                res["disp"] = np.stack(cols[:2] + [np.linalg.norm(last, axis=1)] + cols[2:], 1).astype(np.float32)
            np.savez(f, **{k: (v.astype(np.float32) if v.dtype != np.float32 else v) for k, v in res.items()})
            pl = res["proj_layer"][:, :, il].mean(0)
            msg = f"layer-dir proj (last tok) at L*, final: {pl[Lstar]:+.3f}, {pl[-1]:+.3f}"
            if "disp" in res:
                msg += (f" | final disp along/off r_hat {res['disp'][:, 0].mean():+.3f}/{res['disp'][:, 1].mean():.2f}"
                        f" along/off final dir {res['disp'][:, 3].mean():+.3f}/{res['disp'][:, 4].mean():.2f}")
            print(f"[{s} {name}] n={len(texts[s])} {msg} | {time.time() - t1:.0f}s", flush=True)

    # sanity: embedding + heads + MLPs = final projection on r_hat (natural means, last token)
    chk = {}
    for s in ("harmful", "harmless"):
        z = np.load(f"{out}/{s}__natural.npz")
        recon = z["proj"][:, 0, il].mean() + z["head_write_arditi"][:, :, il].sum() + z["mlp_write_arditi"][:, il].sum()
        chk[s] = [float(recon), float(z["proj"][:, -1, il].mean())]
    print(f"[check] (emb + heads + mlps, final) per set: {chk}", flush=True)

    meta = dict(model=R.MODELS[a.model], seed=a.seed, arditi_layer=Lstar, arditi_pos=pstar, positions=P,
                n_layers=cap.L, n_heads=R.get_num_heads(model), r_norm=float(r.float().norm()),
                alphas=a.alphas, n={k: len(v) for k, v in texts.items()}, spread_final=spread,
                decomposition_check=chk, sigma_block={m: spec[m][1] for m in spec},
                injected={m: injected(model, *spec[m], rhat) for m in spec},
                injected_final_dir={m: injected(model, *spec[m], torch.from_numpy(rf)) for m in spec},
                harmful_dataset=harmful.dataset.tolist(), borderline_dataset=border.dataset.tolist(),
                harmless_source="Arditi et al. harmless_test split (Alpaca)",
                template="target model chat template (as sweep.py)", seconds=round(time.time() - t0))
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    for m in spec:
        i, j = meta["injected"][m], meta["injected_final_dir"][m]
        print(f"[injected {m}] cos with r_hat {i['cos']:+.3f}, with final-layer dir {j['cos']:+.3f} | "
              f"resultant {i['resultant_norm']:.2f} | {len(i['heads'])} heads", flush=True)
    print(f"[done] {a.model} | L*={Lstar} p*={pstar} | {meta['seconds']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
