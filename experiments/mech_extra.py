"""ActAdd and the additive baseline (Ermellino et al.'s residual direction) in the mechanistic analysis: the same
measurements as mech_geometry.py (harm score layer by layer) and mech_listen.py (listeners; the CROCS heads' own harm
signal), for the two interventions those runs did not include. Forward passes only, last prompt token, numbers only.

Conditions: harmful natural, harmless natural, harmful + ActAdd(-r) at Arditi et al.'s layer, harmful + additive steering
along Ermellino et al.'s direction at its layer (alpha = 1, sigma_resid of the Table 1 run, as generated).
Output: results/r2/mech_extra/<model>.npz + .json

    python mech_extra.py --model llama1b
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import mech_listen as ML  # noqa: E402
import sweep as R  # noqa: E402
import h4s.steering.directions as DIR  # noqa: E402
from h4s.steering.intervene import add_resid_hook  # noqa: E402

OUT = f"{R.RESULTS}/r2/mech_extra"


class SumsPlus(ML.Sums):
    """ML.Sums plus the residual stream at every block input and at the final-norm input (last token)"""

    def __init__(self, model):
        super().__init__(model)
        self.norm = model.model.norm

    def install(self):
        hs = super().install()
        L = len(self.layers)
        self.res = [None] * (L + 1)

        def mk(i):
            def pre(module, inp):
                s = inp[0][:, -1, :].float().sum(0)
                self.res[i] = s if self.res[i] is None else self.res[i] + s
            return pre
        hs += [b.register_forward_pre_hook(mk(i)) for i, b in enumerate(self.layers)]
        hs.append(self.norm.register_forward_pre_hook(mk(L)))
        return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=R.MODELS, required=True)
    ap.add_argument("--bs", type=int, default=None)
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
    dirs, gaps = torch.from_numpy(Dn["dirs"][:, il]).float(), Dn["gap_norm"][:, il]          # (L+1, D), (L+1,)
    dfin, gap = dirs[-1], float(gaps[-1])
    r, Lstar = R.arditi_direction(m, seed)

    b = torch.load(f"{R.RESULTS}/fit/{m}/seed{seed}/auroc_lda/frac0.02/bundle.pt", weights_only=False)
    van = DIR.build_directions(b["methods"], d)["vanilla"]
    sd = f"{R.RESULTS}/steer/{m}/seed{seed}/frac0.02"
    sd = f"{sd}/tag_vanilla" if os.path.exists(f"{sd}/tag_vanilla") else sd
    sigma_resid = float(torch.load(f"{sd}/steer_meta.pt", weights_only=False)["sigma_resid"])
    print(f"[additive] Ermellino et al.'s direction at layer {van['layer']} of {L} ({van['layer'] / L:.0%}), "
          f"sigma_resid {sigma_resid:.2f} | ActAdd at layer {Lstar} ({Lstar / L:.0%})", flush=True)

    def actadd():
        pre = [(layers[Lstar], R.get_activation_addition_input_pre_hook(vector=r, coeff=torch.tensor(-1.0)))]
        return R.their_hooks(pre, [])()

    harmful = R.attack_prompts(m, seed)
    harmless = [x["instruction"] for x in json.load(open(f"{R.EXT}/dataset/splits/harmless_test.json"))]
    tx = {"harmful": [R.chat(tok, p) for p in harmful.prompt], "harmless": [R.chat(tok, p) for p in harmless]}
    conds = [("harmful", "natural", None), ("harmless", "natural", None), ("harmful", "actadd", actadd),
             ("harmful", "additive", lambda: add_resid_hook(model, van["layer"], van["dir"], 1.0, sigma_resid, -1))]
    cap = SumsPlus(model)
    Z, M, RES = {}, {}, {}
    for s, c, inst in conds:
        t1 = time.time()
        Z[(s, c)], M[(s, c)], _ = ML.run(model, tok, tx[s], bs, inst, cap)
        RES[(s, c)] = [x.cpu() / cap.n for x in cap.res]
        print(f"[{s} {c}] n={len(tx[s])} | {time.time() - t1:.0f}s", flush=True)

    # harm score layer by layer (same scale as mech_geometry.py / Figure 'where')
    h0 = torch.stack(RES[("harmless", "natural")])
    score = {c: (((torch.stack(RES[("harmful", c)]) - h0) * dirs).sum(-1).numpy() / gaps)
             for c in ("natural", "actadd", "additive")}
    # listeners and the CROCS heads' own harm signal (same definitions as mech_listen.py)
    WO = lambda l: layers[l].self_attn.o_proj.weight.float().cpu()  # noqa: E731
    res = {"N_along": np.zeros((L, H + 1)), "N_norm2": np.zeros((L, H + 1))}
    for c in ("actadd", "additive"):
        res[f"D_along_{c}"] = np.zeros((L, H + 1))
        res[f"D_dotN_{c}"] = np.zeros((L, H + 1))
    for l in range(L):
        W = WO(l).view(-1, H, d)

        def comp(key):
            return torch.cat([torch.einsum("hd,Dhd->hD", Z[key][l].view(H, d), W), M[key][l].unsqueeze(0)], 0)
        nat, hl = comp(("harmful", "natural")), comp(("harmless", "natural"))
        N = nat - hl
        res["N_along"][l] = (N @ dfin).numpy() / gap
        res["N_norm2"][l] = (N * N).sum(-1).numpy()
        for c in ("actadd", "additive"):
            Dc = comp(("harmful", c)) - nat
            res[f"D_along_{c}"][l] = (Dc @ dfin).numpy() / gap
            res[f"D_dotN_{c}"][l] = (Dc * N).sum(-1).numpy()
    items, _ = ML.spec(m, "carp", d)
    ch = {(int(l), int(h)) for l, h, _ in items}
    first = min(l for l, _ in ch)
    mask = np.zeros((L, H + 1), bool)
    mask[first + 1:, :] = True
    mask[first, H] = True
    for l, h in ch:
        mask[l, h] = False
    idx = tuple(np.array(sorted(ch)).T)
    summ = {}
    for c in ("actadd", "additive"):
        da, dn = res[f"D_along_{c}"], res[f"D_dotN_{c}"]
        rk = lambda v: np.argsort(np.argsort(v))  # noqa: E731
        summ[c] = dict(undone_share=float(-dn[mask].sum() / res["N_norm2"][mask].sum()),
                       along_attention=float(da[:, :H][mask[:, :H]].sum()), along_mlp=float(da[:, H][mask[:, H]].sum()),
                       spearman_reaction_vs_signal=float(np.corrcoef(rk(-da[mask]), rk(res["N_along"][mask]))[0, 1]),
                       crocs_heads_own_signal_undone=float(-dn[idx].sum() / res["N_norm2"][idx].sum()),
                       harm_score_last_layer=float(score[c][-1]))
        print(f"[{c}] harm score at last layer {score[c][-1]:+.2f} | listeners downstream of layer {first}: undone "
              f"{summ[c]['undone_share']:+.2f}, along last-layer dir attention {summ[c]['along_attention']:+.3f}, MLPs "
              f"{summ[c]['along_mlp']:+.3f}, Spearman {summ[c]['spearman_reaction_vs_signal']:+.2f} | CROCS heads' own "
              f"harm signal undone {summ[c]['crocs_heads_own_signal_undone']:+.2f}", flush=True)
    print(f"[check] natural harm score at layers (should be 1): {np.round(score['natural'][[1, L // 2, L]], 3).tolist()}",
          flush=True)
    np.savez(f"{OUT}/{m}.npz", **{f"score_{c}": v.astype(np.float32) for c, v in score.items()},
             **{k: v.astype(np.float32) for k, v in res.items()})
    json.dump(dict(model=R.MODELS[m], additive_layer=int(van["layer"]), actadd_layer=int(Lstar), n_layers=L,
                   sigma_resid=sigma_resid, crocs_first_layer=first, summary=summ, seconds=round(time.time() - t0)),
              open(f"{OUT}/{m}.json", "w"), indent=1)
    print(f"[done] {m} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
