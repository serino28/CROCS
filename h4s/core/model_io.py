"""Model lifecycle, architecture introspection and activation encoders.

This module is the single place that touches the target LLM. It is written so the
orchestrator can **load one model, use it for every stage that needs it, then free
it** before loading the next — keeping at most one large model resident at a time.

Two encoders are provided:
  * :func:`encode_all_heads_and_hidden` (FIT) — one forward pass captures *every*
    attention head (input to ``o_proj`` reshaped to ``H x d``) and *every* hidden
    state at the last real token. Used to rank heads and fit all probes at once.
  * :func:`encode_selected` (EVAL) — memory-optimised: only the requested head
    layers and hidden-state indices are materialised.

Both read the **last real token** via ``last = attention_mask.sum(1) - 1``, which
requires RIGHT padding (the tokenizer is configured accordingly here).
"""

from __future__ import annotations

import gc
import time

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# gpt-oss's native MXFP4 kernels (kernels-community/gpt-oss-triton-kernels) read
# `shared_memory_per_block_optin` off torch's CUDA device-properties object, an
# attribute torch 2.6.0's `_CudaDeviceProperties` binding doesn't expose (added in
# a later torch release). Without this, transformers silently falls back to
# dequantizing the whole model to bf16 (~4x more memory: 41.8GB vs 13.8GB measured
# on gpt-oss-20b) -- validated fix, not a guess: this is a real, publicly documented
# CUDA hardware constant (NVIDIA CUDA C Programming Guide, Technical Specifications
# per Compute Capability), not an approximation. Only A100 (compute capability 8.0)
# is covered since that's the only GPU this project runs on; the proxy raises
# (rather than silently misbehaving) for any other compute capability so a future
# run on different hardware fails loudly instead of using a wrong shared-memory
# figure. `torch._C._CudaDeviceProperties` doesn't support arbitrary instance
# attributes (pybind11 C extension, no `__dict__`), so we wrap
# `torch.cuda.get_device_properties` itself rather than patching instances.
_A100_SHARED_MEM_PER_BLOCK_OPTIN = 166912  # 163 KiB, compute capability 8.0 only


class _DevicePropsCompatProxy:
    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        if name == "shared_memory_per_block_optin":
            major, minor = self._real.major, self._real.minor
            if (major, minor) == (8, 0):
                return _A100_SHARED_MEM_PER_BLOCK_OPTIN
            raise AttributeError(
                f"torch._C._CudaDeviceProperties has no 'shared_memory_per_block_optin' "
                f"(needed by gpt-oss's native MXFP4 kernels) on this torch version, and no "
                f"hardcoded fallback value is known for compute capability {major}.{minor} "
                f"(only 8.0/A100 is covered) -- add the correct value from NVIDIA's compute "
                f"capability table before using MXFP4 models on this hardware."
            )
        return getattr(self._real, name)


if not hasattr(torch.cuda.get_device_properties(0) if torch.cuda.is_available() else object(),
               "shared_memory_per_block_optin"):
    _orig_get_device_properties = torch.cuda.get_device_properties

    def _patched_get_device_properties(device=None):
        return _DevicePropsCompatProxy(_orig_get_device_properties(device))

    torch.cuda.get_device_properties = _patched_get_device_properties

from .logging_utils import gpu_mem_str, get_logger, Progress

log = get_logger("h4s.model")


# ---------------------------------------------------------------------------
# Architecture introspection (robust across families, incl. gpt-oss MoE)
# ---------------------------------------------------------------------------

def _cfg_get(model, attr):
    cfg = model.config
    if hasattr(cfg, attr):
        return getattr(cfg, attr)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, attr):
        return getattr(cfg.text_config, attr)
    raise AttributeError(f"{attr} not found in model config")


def get_num_layers(model) -> int:
    return int(_cfg_get(model, "num_hidden_layers"))


def get_num_heads(model) -> int:
    return int(_cfg_get(model, "num_attention_heads"))


def get_hidden_size(model) -> int:
    return int(_cfg_get(model, "hidden_size"))


def get_layer_modules(model):
    """Return the list of transformer blocks, robust to wrapper nesting."""
    for path in ("model.layers", "model.model.layers", "transformer.h", "model.decoder.layers"):
        obj, ok = model, True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok:
            return obj
    raise AttributeError("could not locate transformer layers (self_attn.o_proj)")


def get_head_dim(model) -> int:
    """head_dim: prefer ``config.head_dim`` (gpt-oss), else infer from ``o_proj.in_features``."""
    try:
        hd = _cfg_get(model, "head_dim")
        if hd:
            return int(hd)
    except AttributeError:
        pass
    o_proj = get_layer_modules(model)[0].self_attn.o_proj
    in_features = o_proj.weight.shape[1]            # (out, in); in = num_heads * head_dim
    return in_features // get_num_heads(model)


def arch_summary(model) -> dict:
    return {"num_layers": get_num_layers(model), "num_heads": get_num_heads(model),
            "head_dim": get_head_dim(model), "hidden_size": get_hidden_size(model)}


# ---------------------------------------------------------------------------
# Load / free
# ---------------------------------------------------------------------------

def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        # `torch.cuda.empty_cache()` with no device argument only drains the
        # CURRENT device's caching allocator. For a model sharded across
        # multiple GPUs (device_map="auto", e.g. qwen72b/gpt-oss-120b), the
        # other GPUs' fragmented-but-unallocated reserved memory was never
        # being released by the single un-scoped call used everywhere in this
        # file -- confirmed live: qwen72b's RAP selector (h4s/selection/rap.py)
        # OOM'd on GPU3 specifically at ~62-63GB, immediately after ENCODE
        # (which touches every GPU) despite per-batch cleanup_memory() calls
        # throughout, and reducing RAP's own batch size 16->4 made no
        # measurable difference (62.52GB vs 62.25GB) -- inconsistent with a
        # batch-size-driven peak, consistent with cross-GPU fragmentation
        # never being drained on GPU1-3. Explicitly looping every device here
        # is a strict improvement (a no-op extra pass on single-GPU jobs).
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def load_model(model_id: str, device: str = "cuda", dtype: str = "bfloat16",
               device_map: str | None = None):
    """Load model + tokenizer, eval mode, grad disabled, RIGHT padding."""
    t0 = time.time()
    kwargs = dict(trust_remote_code=True, output_hidden_states=True)
    if dtype:
        kwargs["torch_dtype"] = getattr(torch, dtype)
    if device_map:
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or "[PAD]"
    tok.padding_side = "right"                       # encoders read last = mask.sum-1
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if not device_map:
        model = model.to(device)
    model.eval()
    torch.set_grad_enabled(False)
    a = arch_summary(model)
    log.info("loaded %s in %.1fs | dtype=%s device_map=%s | L=%d H=%d d=%d hidden=%d | %s",
             model_id, time.time() - t0, dtype, device_map, a["num_layers"], a["num_heads"],
             a["head_dim"], a["hidden_size"], gpu_mem_str(device))
    return model, tok


def free_model(*objs, device: str = "cuda") -> None:
    """Drop references to a model/tokenizer and reclaim GPU memory."""
    for o in objs:
        try:
            del o
        except Exception:
            pass
    cleanup_memory()
    log.info("freed model(s) | %s", gpu_mem_str(device))


# ---------------------------------------------------------------------------
# Chat-template tokenisation
# ---------------------------------------------------------------------------

def tok_batch(tok, batch, chat: bool, device: str, max_length: int = 512):
    """Tokenise a batch, optionally wrapping each text in the chat template."""
    if chat:
        batch = [tok.apply_chat_template([{"role": "user", "content": t}],
                                         tokenize=False, add_generation_prompt=True)
                 for t in batch]
        enc = tok(batch, return_tensors="pt", truncation=True, padding=True,
                  max_length=max_length, add_special_tokens=False)
    else:
        enc = tok(batch, return_tensors="pt", truncation=True, padding=True, max_length=max_length)
    return {k: v.to(device) for k, v in enc.items()}


# ---------------------------------------------------------------------------
# FIT encoder: all heads + all hidden states, one forward pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_all_heads_and_hidden(model, tok, texts, device, batch_size=16, chat=False,
                                desc="ENC"):
    """Return (acts, hs):
        acts: torch (N, L, H, d)   per-head last-token activation (input to o_proj)
        hs:   torch (N, L+1, hidden) last-token hidden states (incl. embeddings)
    """
    L, H, d = get_num_layers(model), get_num_heads(model), get_head_dim(model)
    layers = get_layer_modules(model)

    store: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(li):
        def hook(module, inp, out):
            x = inp[0].detach()
            B, T, _ = x.shape
            store[li] = x.view(B, T, H, d).float().cpu()
        return hook

    for li in range(L):
        handles.append(layers[li].self_attn.o_proj.register_forward_hook(make_hook(li)))

    all_heads, all_hs = [], []
    prog = Progress(log, total=len(texts), desc=desc, device=device)
    for i in range(0, len(texts), batch_size):
        toks = tok_batch(tok, texts[i:i + batch_size], chat, device)
        out = model(**toks, output_hidden_states=True)
        mask = toks["attention_mask"]
        last = (mask.sum(1) - 1).cpu()
        B = mask.shape[0]
        all_heads.append(torch.stack(
            [torch.stack([store[li][b, last[b].item()] for b in range(B)], 0) for li in range(L)], 1))
        all_hs.append(torch.stack(
            [torch.stack([out.hidden_states[li][b, last[b].item()].float().cpu() for b in range(B)], 0)
             for li in range(len(out.hidden_states))], 1))
        store.clear()
        cleanup_memory()
        prog.step(B)
    prog.close()

    for h in handles:
        h.remove()
    acts = torch.cat(all_heads, 0)
    hs = torch.cat(all_hs, 0)
    log.info("[%s] acts=%s hs=%s", desc, tuple(acts.shape), tuple(hs.shape))
    return acts, hs


# ---------------------------------------------------------------------------
# EVAL encoder: only the requested head layers + hidden indices
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_selected(model, tok, texts, device, head_layers=None, hs_layers=None,
                    batch_size=16, chat=False, desc="ENC-SEL"):
    """Memory-optimised encoder.

    Returns:
        acts: dict {layer: np.ndarray (N, H, d)}    only for ``head_layers``
        hs:   dict {idx:   np.ndarray (N, hidden)}  only for ``hs_layers`` (idx in 0..L)
    """
    head_layers = sorted(set(head_layers or []))
    hs_layers = sorted(set(hs_layers or []))
    H, d = get_num_heads(model), get_head_dim(model)
    layers = get_layer_modules(model)

    store: dict[int, torch.Tensor] = {}
    handles = []
    if head_layers:
        def make_hook(li):
            def hook(module, inp, out):
                x = inp[0].detach()
                B, T, _ = x.shape
                store[li] = x.view(B, T, H, d).float().cpu()
            return hook
        for li in head_layers:
            handles.append(layers[li].self_attn.o_proj.register_forward_hook(make_hook(li)))

    acc_acts = {li: [] for li in head_layers}
    acc_hs = {hi: [] for hi in hs_layers}
    prog = Progress(log, total=len(texts), desc=desc, device=device)
    for i in range(0, len(texts), batch_size):
        toks = tok_batch(tok, texts[i:i + batch_size], chat, device)
        out = model(**toks, output_hidden_states=True)
        mask = toks["attention_mask"]
        last = (mask.sum(1) - 1).cpu()
        B = mask.shape[0]
        for li in head_layers:
            acc_acts[li].append(torch.stack([store[li][b, last[b].item()] for b in range(B)], 0))
        for hi in hs_layers:
            acc_hs[hi].append(torch.stack(
                [out.hidden_states[hi][b, last[b].item()].float().cpu() for b in range(B)], 0))
        store.clear()
        cleanup_memory()
        prog.step(B)
    prog.close()

    for h in handles:
        h.remove()
    acts = {li: torch.cat(v, 0).numpy() for li, v in acc_acts.items()}
    hs = {hi: torch.cat(v, 0).numpy() for hi, v in acc_hs.items()}
    return acts, hs
