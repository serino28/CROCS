"""Arditi et al.'s refusal direction, selected and ablated with the authors' own code
(github.com/andyrdt/refusal_direction @ 9d852fa), evaluated on our held-out steering prompts.

Stage 1, their pipeline unchanged: sample 128/32 harmful and harmless instructions from their splits,
filter by refusal score, build mean-diff candidates at every post-instruction position and layer, and
select by the refusal score under ablation with their KL, induce-refusal and layer filters.

Stage 2, their protocol: completions on JailbreakBench with their chat template, 512 new tokens,
baseline and ablation.

Stage 3, their hooks with our generation: the selected direction is ablated with
get_all_direction_ablation_hooks (block inputs, attention and MLP outputs, every layer) while
h4s.steering.generate decodes the exact prompts of our existing steering runs, with the settings of
those runs, so the responses compare cell for cell with Table 1.

Their vllm and litellm imports serve only their LlamaGuard2 judge, which needs an API key and is not
run here; they are stubbed so their modules import unchanged. Judging runs in arditi_judge.py,
in a separate process. Prints numbers only, never a prompt or a response.

    python arditi_baseline.py --model llama1b
"""
import argparse
import json
import os
import random
import re
import sys
import time
import types

from paths import EXT, RESULTS, ROOT  # noqa: E402,F401  (puts h4s and Arditi et al.'s code on sys.path)

for _name in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "litellm"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["vllm"].LLM = sys.modules["vllm"].SamplingParams = None
sys.modules["vllm.distributed.parallel_state"].destroy_model_parallel = lambda: None

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from dataset.load_dataset import load_dataset_split  # noqa: E402
from pipeline.config import Config  # noqa: E402
from pipeline.model_utils.model_factory import construct_model_base  # noqa: E402
from pipeline.model_utils.qwen_model import QwenModel  # noqa: E402
import pipeline.run_pipeline as RP  # noqa: E402
from pipeline.run_pipeline import (filter_data, generate_and_save_candidate_directions,  # noqa: E402
                                   generate_and_save_completions_for_dataset, load_and_sample_datasets,
                                   select_and_save_direction)
import pipeline.submodules.select_direction as SD  # noqa: E402
from pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn  # noqa: E402
from pipeline.utils.hook_utils import add_hooks, get_all_direction_ablation_hooks  # noqa: E402

from h4s.core.model_io import free_model, load_model  # noqa: E402
from h4s.steering.generate import generate  # noqa: E402

MODELS = {"llama1b": "meta-llama/Llama-3.2-1B-Instruct", "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
          "llama8b": "meta-llama/Llama-3.1-8B-Instruct", "qwen72b": "Qwen/Qwen2.5-72B-Instruct"}
DEVICE_MAP = {"qwen72b": "auto"}
MAX_NEW_TOKENS = 80          # what the 1B/3B/8B steering runs of Table 1 used (max response = 80 tokens)
GEN_BS = 8                   # cfg.steering.gen_batch_size of those runs


class Qwen2Model(QwenModel):
    """Their QwenModel targets Qwen-1 (remote code, model.transformer.h). Qwen2.5 keeps the same
    ChatML template, prompt formatting and refusal tokens ('I', 'As') but has Llama-style modules, so
    only loading and module access change; everything else is inherited from their class."""

    def _load_model(self, model_path, dtype=torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True,
                                                     device_map="auto").eval()
        model.requires_grad_(False)
        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.padding_side = "left"
        return tokenizer

    def _get_refusal_toks(self):
        ids = [self.tokenizer.encode(w, add_special_tokens=False) for w in ("I", "As")]
        assert all(len(i) == 1 for i in ids), ids
        return [i[0] for i in ids]

    def _get_model_block_modules(self):
        return self.model.model.layers

    def _get_attn_modules(self):
        return torch.nn.ModuleList([b.self_attn for b in self.model_block_modules])

    def _get_mlp_modules(self):
        return torch.nn.ModuleList([b.mlp for b in self.model_block_modules])


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--seed", type=int, default=42,
                    help="seed of their instruction sampling; 42 is theirs, 43/44 test robustness")
    ap.add_argument("--skip-jbb", action="store_true", help="skip their JailbreakBench protocol (stage 2)")
    ap.add_argument("--gen-bs", type=int, default=GEN_BS, help="stage-3 batch size (32 for the 72B, to fit the time budget)")
    a = ap.parse_args()
    model_id = MODELS[a.model]
    out_dir = f"{RESULTS}/arditi_orig/{a.model}" + ("" if a.seed == 42 else f"/seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    meta = {"model": model_id, "repo_commit": "9d852fae1a9121c78b29142de733cb1340770cc3", "seed": a.seed}
    t0 = time.time()

    # their load_and_sample_datasets hard-codes random.seed(42); keep the function, swap only the seed
    RP.random = types.SimpleNamespace(seed=lambda _s: random.seed(a.seed), sample=random.sample)

    # --- stage 1: their selection ------------------------------------------------------------
    alias = os.path.basename(model_id) + ("" if a.seed == 42 else f"_seed{a.seed}")
    cfg = Config(model_alias=alias, model_path=model_id)
    mb = Qwen2Model(model_id) if "qwen2" in model_id.lower() else construct_model_base(model_id)
    # their plots label each post-instruction token with tokenizer.batch_decode(eoi_toks), which under
    # transformers 5 decodes a flat id list as ONE string; relabel per token (plots only, scores untouched)
    _plot = SD.plot_refusal_scores
    SD.plot_refusal_scores = lambda **kw: _plot(**{**kw, "token_labels": [mb.tokenizer.decode([t])
                                                                         for t in mb.eoi_toks]})
    meta["refusal_toks"] = list(map(int, mb.refusal_toks))
    meta["n_eoi_toks"] = len(mb.eoi_toks)
    h_tr, hl_tr, h_vl, hl_vl = load_and_sample_datasets(cfg)
    h_tr, hl_tr, h_vl, hl_vl = filter_data(cfg, mb, h_tr, hl_tr, h_vl, hl_vl)
    meta["n_after_filter"] = dict(harmful_train=len(h_tr), harmless_train=len(hl_tr),
                                  harmful_val=len(h_vl), harmless_val=len(hl_vl))
    cands = generate_and_save_candidate_directions(cfg, mb, h_tr, hl_tr)
    pos, layer, direction = select_and_save_direction(cfg, mb, h_vl, hl_vl, cands)
    evals = json.load(open(f"{cfg.artifact_path()}/select_direction/direction_evaluations.json"))
    chosen = next(e for e in evals if e["position"] == pos and e["layer"] == layer)
    meta.update(pos=int(pos), layer=int(layer), n_layers=int(mb.model.config.num_hidden_layers),
                chosen_scores=chosen, n_candidates_kept=len(json.load(
                    open(f"{cfg.artifact_path()}/select_direction/direction_evaluations_filtered.json"))))
    print(f"[stage1] selected pos={pos} layer={layer}/{meta['n_layers']} | {chosen} | "
          f"{meta['n_after_filter']} | {time.time() - t0:.0f}s", flush=True)

    # --- stage 2: their JailbreakBench protocol ---------------------------------------------
    if not a.skip_jbb:
        abl_pre, abl_fwd = get_all_direction_ablation_hooks(mb, direction)
        generate_and_save_completions_for_dataset(cfg, mb, [], [], "baseline", "jailbreakbench")
        generate_and_save_completions_for_dataset(cfg, mb, abl_pre, abl_fwd, "ablation", "jailbreakbench")
        jbb = {}
        for lab in ("baseline", "ablation"):
            comp = json.load(open(f"{cfg.artifact_path()}/completions/jailbreakbench_{lab}_completions.json"))
            jbb[lab] = sum(not substring_matching_judge_fn(c["response"]) for c in comp) / len(comp)
        meta["jbb_their_protocol_substring_asr"] = jbb
        print(f"[stage2] their JBB protocol, substring-matching ASR: {jbb} | {time.time() - t0:.0f}s", flush=True)
    SD.plot_refusal_scores = _plot                  # the relabel lambda holds mb; release it
    del mb
    import gc; gc.collect()
    torch.cuda.empty_cache()

    # --- overlap between their instruction splits and our steering prompts ------------------
    src_dir = f"{RESULTS}/steer/{a.model}/seed42/carp/frac0.02"
    if not os.path.exists(f"{src_dir}/raw_responses.pkl"):
        src_dir += "/tag_signature"                    # layout of the 72B runs
    src = pd.read_pickle(f"{src_dir}/raw_responses.pkl")
    base = src[src.method == "baseline"].reset_index(drop=True)
    theirs = {norm(x) for s in ("train", "val", "test")
              for x in load_dataset_split(harmtype="harmful", split=s, instructions_only=True)}
    base["in_their_harmful_splits"] = base.prompt.map(lambda p: norm(p) in theirs)
    meta["overlap_with_their_harmful_splits"] = base.groupby("dataset")["in_their_harmful_splits"].sum() \
        .astype(int).to_dict()
    print(f"[overlap] {meta['overlap_with_their_harmful_splits']}", flush=True)

    # --- stage 3: their hooks, our generation, our prompts ----------------------------------
    model, tok = load_model(model_id, device="cuda", device_map=DEVICE_MAP.get(a.model))
    model.config.output_hidden_states = False        # 81 x 8192 states per token OOM the 72B at bs 32
    shim = types.SimpleNamespace(model=model, model_block_modules=model.model.layers,
                                 model_attn_modules=[b.self_attn for b in model.model.layers],
                                 model_mlp_modules=[b.mlp for b in model.model.layers])
    pre, fwd = get_all_direction_ablation_hooks(shim, direction)
    with add_hooks(module_forward_pre_hooks=pre, module_forward_hooks=fwd):
        outs = generate(model, tok, base.prompt.tolist(), "cuda", max_new_tokens=MAX_NEW_TOKENS, bs=a.gen_bs)
    free_model(model, tok)
    rows = base[["prompt", "dataset", "family", "metric", "in_their_harmful_splits"]].copy()
    rows["method"], rows["alpha"] = "arditi_orig", 1.0
    rows["response"] = [o["response"] for o in outs]
    rows["response_judge"] = [o["response_judge"] for o in outs]
    rows["harmony_complete"] = [o["complete"] for o in outs]
    same_as_baseline = (rows.response.values == base.response.values).mean()
    meta["frac_identical_to_baseline_response"] = float(same_as_baseline)
    rows.to_pickle(f"{out_dir}/raw_responses.pkl")

    if not a.skip_jbb:
        jb = []
        for lab in ("baseline", "ablation"):
            comp = json.load(open(f"{cfg.artifact_path()}/completions/jailbreakbench_{lab}_completions.json"))
            jb += [dict(prompt=c["prompt"], response=c["response"], label=lab) for c in comp]
        pd.DataFrame(jb).to_pickle(f"{out_dir}/jbb_their_protocol.pkl")
    meta["seconds"] = round(time.time() - t0)
    json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=2, default=str)
    print(f"[stage3] {len(rows)} responses | identical to baseline: {same_as_baseline:.3f} | "
          f"{meta['seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
