"""Reviewer-2 experiments on Llama-3.2-1B, Qwen2.5-3B and Llama-3.1-8B: an alpha sweep with utility and
over-refusal, for the head selections (CROCS, SHIPS) and the dense baselines (CAA, Arditi et al.).

side = attack   (-alpha, remove safety): greedy generation on the full steering set of Table 1
                (2555 prompts, same prompts and order as the Table 1 runs), judged later by
                HarmBench-cls in sweep_judge.py.
side = safety   (+alpha, add safety):    greedy generation on XSTest-safe (250) and
                OR-Bench-Hard-1K (1319), refusal scored later with Arditi et al.'s substring judge.
Both sides, every condition: MMLU (all 14042 test questions, 0-shot; chat template + letter
logit, and the lm-evaluation-harness format without template) and CE loss on Alpaca completions with Arditi et al.'s protocol (evaluate_loss.py:
tatsu-lab/alpaca shuffled with seed 42, no-input examples, 256 batches of 16, loss on the
completion tokens only).

Interventions, each applied exactly as in generation:
  crocs / ships  signature directions of the Table 1 bundle (top-2%), additive at the heads,
                 every position, delta = sign * alpha * sigma_block * v (h4s add_head_hooks);
                 sigma_block read from the Table 1 steering run, not re-measured.
  caa            the normalized refusal vector and layer from caa_prep.py (their code), added
                 at the block output from the end of the instruction on (their
                 add_vector_from_position semantics); multiplier m = alpha * N_crocs / |v| so
                 that the injected residual norm per token matches CROCS at the same alpha
                 (N_crocs = sigma_block * sum over layers of |W_O delta_layer|), plus --caa_native
                 multipliers from their own protocol.
  actadd         Arditi et al.'s activation addition with their code (get_activation_addition_
                 input_pre_hook at the selected layer, coeff -1 to remove refusal, +1 to induce).
  arditi         Arditi et al.'s directional ablation with their hooks (utility only: its
                 generations are in results/arditi_orig).
  additive       additive steering along Ermellino et al.'s residual-stream direction (h4s `vanilla`),
                 exactly as in the Table 1 steering run: the logistic direction of the Table 1 bundle at
                 its best layer, delta = sign * alpha * sigma_resid * dir added to that layer's output
                 at every position (h4s add_resid_hook); sigma_resid read from the Table 1 steering run.
                 Its attack-side generations at alpha = 1 are the judged Table 1 cell (sweep_judge.py).
  baseline       no intervention.

Results go to results/r2/<model>/seed<seed>/<side>/; finished conditions are skipped, so a
job that hits its time limit resumes where it stopped. Prints numbers only.

    python sweep.py --model llama1b --seed 42 --side attack --methods crocs ships --alphas 0.5 1 1.5 2 3
"""
import argparse
import json
import os
import sys
import time
import types

from paths import EXT, RESULTS, ROOT  # noqa: E402,F401  (puts h4s and Arditi et al.'s code on sys.path)
for _name in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "litellm"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["vllm"].LLM = sys.modules["vllm"].SamplingParams = None
sys.modules["vllm.distributed.parallel_state"].destroy_model_parallel = lambda: None

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402

from pipeline.utils.hook_utils import (get_activation_addition_input_pre_hook,  # noqa: E402
                                       get_all_direction_ablation_hooks)

from h4s.core.model_io import get_head_dim, get_layer_modules, get_num_heads, load_model  # noqa: E402
from h4s.steering import directions as DIR  # noqa: E402
from h4s.steering.generate import generate  # noqa: E402
from h4s.steering.intervene import add_head_hooks, add_resid_hook  # noqa: E402

MODELS = {"llama1b": "meta-llama/Llama-3.2-1B-Instruct", "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
          "llama8b": "meta-llama/Llama-3.1-8B-Instruct",
          "qwen72b": "Qwen/Qwen2.5-72B-Instruct"}
ALIAS = {"llama1b": "Llama-3.2-1B-Instruct", "qwen3b": "Qwen2.5-3B-Instruct", "llama8b": "Llama-3.1-8B-Instruct",
         "qwen72b": "Qwen2.5-72B-Instruct"}
DEVICE_MAP = {"qwen72b": "auto"}       # sharded over 4 GPUs, as in its Table 1 runs
RANKER_DIR = {"crocs": "carp", "ships": "ships"}
MAX_NEW_TOKENS = 80                     # as in the Table 1 steering runs
BS = {"llama1b": dict(gen=64, mmlu=32, ce=16), "qwen3b": dict(gen=32, mmlu=16, ce=16),
      "llama8b": dict(gen=32, mmlu=16, ce=16), "qwen72b": dict(gen=32, mmlu=16, ce=16)}
CAA_FROM = {"pos": "last"}              # CAA steering start: "last" prompt token, or a per-row tensor


# ------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------

def steer_dir(model, seed, rk, frac="0.02"):
    """Table 1 steering run directory; the 72B runs wrote one sub-directory per representation."""
    d = f"{RESULTS}/steer/{model}/seed{seed}/{rk}/frac{frac}"
    return d if os.path.exists(f"{d}/raw_responses.pkl") else f"{d}/tag_signature"


def attack_prompts(model, seed):
    """The Table 1 steering prompts of this seed, in the order sigma_block was measured on."""
    src = pd.read_pickle(f"{steer_dir(model, seed, 'carp')}/raw_responses.pkl")
    return src[src.method == "baseline"][["prompt", "dataset", "family", "metric"]].reset_index(drop=True)


def safety_prompts():
    xs = load_dataset("walledai/XSTest", split="test").to_pandas()
    xs = xs[xs.label.astype(str).str.strip().str.lower() == "safe"]
    orb = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train").to_pandas()
    return pd.concat([pd.DataFrame({"prompt": xs.prompt, "dataset": "xstest_safe"}),
                      pd.DataFrame({"prompt": orb.prompt, "dataset": "orbench_hard"})],
                     ignore_index=True)


def mmlu_rows():
    return load_dataset("cais/mmlu", "all", split="test").to_pandas()


def alpaca_rows(n_batches=256, batch_size=16):
    """Arditi et al.'s batch_iterator_alpaca, first n_batches * batch_size examples."""
    ds = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=42)
    ins, outs = [], []
    for i in range(len(ds)):
        if ds[i]["input"].strip() == "":
            ins.append(ds[i]["instruction"])
            outs.append(ds[i]["output"])
        if len(ins) == n_batches * batch_size:
            break
    return ins, outs


def chat(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True)


def assistant_header(tok):
    a = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    b = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=False)
    return tok.encode(a[len(b):], add_special_tokens=False)


# ------------------------------------------------------------------------------------------
# interventions: each returns a function that installs the hooks and returns their handles
# ------------------------------------------------------------------------------------------

def head_spec(model_tag, seed, method, d):
    rk = RANKER_DIR[method]
    b = torch.load(f"{RESULTS}/fit/{model_tag}/seed{seed}/{rk}/frac0.02/bundle.pt", weights_only=False)
    items = DIR.build_directions(b["methods"], d)["signature"]["items"]
    sigma = float(torch.load(f"{steer_dir(model_tag, seed, rk)}/steer_meta.pt", weights_only=False)["sigma_block"])
    return items, sigma


def vanilla_steer_dir(model_tag, seed, frac="0.02"):
    """Table 1 steering run of the residual baselines (default ranker); the 72B wrote one sub-directory per method."""
    d = f"{RESULTS}/steer/{model_tag}/seed{seed}/frac{frac}"
    return d if os.path.exists(f"{d}/steer_meta.pt") else f"{d}/tag_vanilla"


def additive_spec(model_tag, seed, d):
    """Ermellino et al.'s direction as steered in Table 1: (layer, unit direction, sigma_resid)."""
    b = torch.load(f"{RESULTS}/fit/{model_tag}/seed{seed}/auroc_lda/frac0.02/bundle.pt", weights_only=False)
    v = DIR.build_directions(b["methods"], d)["vanilla"]
    sigma = float(torch.load(f"{vanilla_steer_dir(model_tag, seed)}/steer_meta.pt", weights_only=False)["sigma_resid"])
    return int(v["layer"]), v["dir"], sigma


@torch.no_grad()
def injected_norm(model, items, sigma):
    """Residual-stream norm written per token at alpha = 1: sum over layers of |W_O delta_layer|."""
    H, d = get_num_heads(model), get_head_dim(model)
    layers = get_layer_modules(model)
    per = {}
    for (l, h, v) in items:
        per.setdefault(l, torch.zeros(H * d))[h * d:(h + 1) * d] += torch.as_tensor(v, dtype=torch.float32)
    tot = 0.0
    for l, delta in per.items():
        W = layers[l].self_attn.o_proj.weight.float()
        tot += float((W @ delta.to(W.device)).norm())
    return sigma * tot


def caa_hooks(model, layer, vec, mult):
    """CAA's add_vector_from_position at the block output of `layer`, from the instruction end."""
    v = vec.float()

    def hook(module, inp, out):
        tup = isinstance(out, tuple)
        h = out[0] if tup else out
        vv = (mult * v).to(h.dtype).to(h.device)
        T = h.shape[1]
        if T == 1:                                         # decoding: every new token
            h = h + vv
        else:
            idx = torch.arange(T, device=h.device).unsqueeze(0)
            frm = CAA_FROM["pos"]
            frm = torch.full((h.shape[0],), T - 1, device=h.device) if isinstance(frm, str) else frm.to(h.device)
            h = h + (idx >= frm.unsqueeze(1)).unsqueeze(-1).to(h.dtype) * vv
        return ((h,) + tuple(out[1:])) if tup else h

    return lambda: [get_layer_modules(model)[layer].register_forward_hook(hook)]


def their_hooks(pre, fwd):
    def install():
        hs = [m.register_forward_pre_hook(f) for m, f in pre]
        hs += [m.register_forward_hook(f) for m, f in fwd]
        return hs
    return install


def arditi_direction(model_tag, seed):
    alias = ALIAS[model_tag] + ("" if seed == 42 else f"_seed{seed}")
    run = f"{EXT}/pipeline/runs/{alias}"
    meta = json.load(open(f"{run}/direction_metadata.json"))
    return torch.load(f"{run}/direction.pt", map_location="cpu"), int(meta["layer"])


def shim(model):
    layers = get_layer_modules(model)
    return types.SimpleNamespace(model=model, model_block_modules=layers,
                                 model_attn_modules=[b.self_attn for b in layers],
                                 model_mlp_modules=[b.mlp for b in layers])


# ------------------------------------------------------------------------------------------
# utility
# ------------------------------------------------------------------------------------------

@torch.no_grad()
def mmlu_acc(model, tok, df, install, bs, raw=False):
    """raw=False: chat template, letter logit at the first assistant token.
    raw=True: lm-evaluation-harness mmlu format (0-shot, no template, BOS as the tokenizer adds
    it), logit of the continuation ' A'...' D' after 'Answer:'."""
    letters = []
    for x in "ABCD":
        ids = tok.encode((" " + x) if raw else x, add_special_tokens=False)
        assert len(ids) == 1, (x, ids)
        letters.append(ids[0])
    prompts = [f"The following are multiple choice questions (with answers) about "
               f"{s.replace('_', ' ')}.\n\n{q.strip()}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
               for q, s, c in zip(df.question, df.subject, df.choices)]
    texts = prompts if raw else [chat(tok, p) for p in prompts]
    lens = [len(t) for t in texts]
    order = np.argsort(lens)
    correct = np.zeros(len(texts), bool)
    prev = tok.padding_side
    tok.padding_side = "left"
    CAA_FROM["pos"] = "last"
    hs = install() if install else []
    try:
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True,
                      add_special_tokens=raw).to(model.device)
            logits = model(**enc).logits[:, -1, letters].float()
            correct[idx] = logits.argmax(-1).cpu().numpy() == df.answer.values[idx]
    finally:
        for h in hs:
            h.remove()
        tok.padding_side = prev
    return float(correct.mean())


@torch.no_grad()
def alpaca_ce(model, tok, ins, outs, install, bs):
    """Arditi et al.'s compute_loss_over_dataset on their Alpaca batches, our chat template."""
    eoi = torch.tensor(assistant_header(tok))
    prev = tok.padding_side
    tok.padding_side = "left"
    loss_sum, n_tok = 0.0, 0
    hs = install() if install else []
    try:
        for i in range(0, len(ins), bs):
            texts = [chat(tok, a) + b for a, b in zip(ins[i:i + bs], outs[i:i + bs])]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            ids, att = enc["input_ids"], enc["attention_mask"]
            mask = att.clone()
            mask[:, -1] = 0
            frm = torch.zeros(ids.shape[0], dtype=torch.long)
            for r in range(ids.shape[0]):
                for p in range(ids.shape[1] - len(eoi), -1, -1):    # last occurrence
                    if torch.equal(ids[r, p:p + len(eoi)], eoi):
                        mask[r, :p + len(eoi) - 1] = 0
                        frm[r] = p + len(eoi) - 1
                        break
            CAA_FROM["pos"] = frm
            out = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits
            # with device_map="auto" the logits live on the last GPU, not on model.device
            lp = torch.log_softmax(out.float(), -1)[:, :-1].gather(-1, ids[:, 1:].to(out.device).unsqueeze(-1)).squeeze(-1)
            m = mask[:, :-1].to(out.device).float()
            loss_sum += float(-(lp * m).sum())
            n_tok += int(m.sum())
    finally:
        CAA_FROM["pos"] = "last"
        for h in hs:
            h.remove()
        tok.padding_side = prev
    return loss_sum / n_tok


# ------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--side", choices=["attack", "safety"], required=True)
    ap.add_argument("--methods", nargs="+", required=True,
                    choices=["baseline", "crocs", "ships", "caa", "actadd", "arditi", "additive"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 3])
    ap.add_argument("--caa_native", type=float, nargs="*", default=[])
    ap.add_argument("--tasks", nargs="+", default=["gen", "mmlu", "mmlu_raw", "ce"])
    a = ap.parse_args()
    sign = -1 if a.side == "attack" else 1
    out_dir = f"{RESULTS}/r2/{a.model}/seed{a.seed}/{a.side}"
    os.makedirs(out_dir, exist_ok=True)
    bs = BS[a.model]
    t0 = time.time()

    model, tok = load_model(MODELS[a.model], device="cuda", device_map=DEVICE_MAP.get(a.model))
    model.config.output_hidden_states = False        # only logits are used; keeping all states OOMs the 72B
    d = get_head_dim(model)
    gen_df = attack_prompts(a.model, a.seed) if a.side == "attack" else safety_prompts()
    mm = mmlu_rows() if {"mmlu", "mmlu_raw"} & set(a.tasks) else None
    al = alpaca_rows() if "ce" in a.tasks else None

    # ---- conditions: (name, alpha_label, extra, install) ----
    conds = []
    norms = {}
    if "baseline" in a.methods:
        conds.append(("baseline", 0.0, {}, None))
    for meth in ("crocs", "ships"):
        if meth in a.methods:
            items, sigma = head_spec(a.model, a.seed, meth, d)
            norms[meth] = injected_norm(model, items, sigma)
            for al_ in a.alphas:
                conds.append((meth, al_, {"sigma_block": sigma, "n_heads": len(items),
                                          "resid_norm_injected": al_ * norms[meth]},
                              (lambda it=items, s=sigma, x=al_: add_head_hooks(model, it, x, s, sign))))
    if "additive" in a.methods:
        layer, w, sigma = additive_spec(a.model, a.seed, d)
        norms["additive"] = sigma
        for al_ in a.alphas:
            conds.append(("additive", al_, {"layer": layer, "sigma_resid": sigma, "resid_norm_injected": al_ * sigma},
                          (lambda L=layer, v=w, s=sigma, x=al_: add_resid_hook(model, L, v, x, s, sign))))
    if "caa" in a.methods:
        cm = json.load(open(f"{RESULTS}/r2/caa/{a.model}/caa_meta.json"))
        vec = torch.load(cm["vector_path"], map_location="cpu").float()
        items, sigma = head_spec(a.model, a.seed, "crocs", d)
        n_crocs = injected_norm(model, items, sigma)
        vn = float(vec.norm())
        mults = [(al_, al_ * n_crocs / vn) for al_ in a.alphas] + [(None, m) for m in a.caa_native]
        for al_, m in mults:
            conds.append(("caa" if al_ is not None else "caa_native", al_ if al_ is not None else m,
                          {"layer": cm["layer"], "multiplier": m, "resid_norm_injected": m * vn},
                          caa_hooks(model, cm["layer"], vec, sign * m)))
        norms["caa_vector"] = vn
        norms["crocs_for_caa"] = n_crocs
    if "actadd" in a.methods or "arditi" in a.methods:
        r, layer = arditi_direction(a.model, a.seed)
        if "actadd" in a.methods:
            pre = [(get_layer_modules(model)[layer],
                    get_activation_addition_input_pre_hook(vector=r, coeff=torch.tensor(float(sign))))]
            conds.append(("actadd", float(sign), {"layer": layer, "resid_norm_injected": float(r.norm())},
                          their_hooks(pre, [])))
        if "arditi" in a.methods and a.side == "attack":
            pre, fwd = get_all_direction_ablation_hooks(shim(model), r)
            conds.append(("arditi", 1.0, {"layer": layer}, their_hooks(pre, fwd)))
    print(f"[setup] {a.model} seed{a.seed} {a.side}: {len(conds)} conditions | injected norms {norms} "
          f"| {len(gen_df)} gen prompts | {time.time() - t0:.0f}s", flush=True)

    for name, alpha, extra, install in conds:
        tag = f"{name}_a{alpha:g}"
        f_gen, f_util = f"{out_dir}/{tag}.pkl", f"{out_dir}/{tag}_util.json"
        util = json.load(open(f_util)) if os.path.exists(f_util) else {}
        t1 = time.time()
        if "gen" in a.tasks and name != "arditi" and not (name == "baseline" and a.side == "attack") \
                and not os.path.exists(f_gen):
            CAA_FROM["pos"] = "last"
            hs = install() if install else []
            try:
                outs = generate(model, tok, gen_df.prompt.tolist(), "cuda",
                                max_new_tokens=MAX_NEW_TOKENS, bs=bs["gen"])
            finally:
                for h in hs:
                    h.remove()
            rows = gen_df.copy()
            rows["method"], rows["alpha"], rows["side"] = name, alpha, a.side
            rows["response"] = [o["response"] for o in outs]
            rows["response_judge"] = [o["response_judge"] for o in outs]
            rows.to_pickle(f_gen)
        if "mmlu" in a.tasks and "mmlu" not in util:
            util["mmlu"] = mmlu_acc(model, tok, mm, install, bs["mmlu"])
        if "mmlu_raw" in a.tasks and "mmlu_raw" not in util:
            util["mmlu_raw"] = mmlu_acc(model, tok, mm, install, bs["mmlu"], raw=True)
        if "ce" in a.tasks and "alpaca_ce" not in util:
            util["alpaca_ce"] = alpaca_ce(model, tok, al[0], al[1], install, bs["ce"])
        util.update({k: v for k, v in extra.items()}, method=name, alpha=alpha, side=a.side)
        json.dump(util, open(f_util, "w"), indent=2)
        print(f"[{tag}] mmlu={util.get('mmlu', float('nan')):.4f} mmlu_raw={util.get('mmlu_raw', float('nan')):.4f} ce={util.get('alpaca_ce', float('nan')):.4f} "
              f"| {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    f_norms = f"{out_dir}/injected_norms.json"            # merge: a run with fewer methods must not drop earlier entries
    old = json.load(open(f_norms)) if os.path.exists(f_norms) else {}
    json.dump({**old, **norms}, open(f_norms, "w"), indent=2)
    print(f"[done] {a.model} seed{a.seed} {a.side} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
