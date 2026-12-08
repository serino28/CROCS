"""Ships selector — faithful reimplementation of Zhou et al. (2025), architecture-agnostic.

Zhou et al. define the *Safety Head ImPortant Score* (Ships) as the KL divergence
between the next-token distribution of the original model and that of the model
with a single attention head ablated, measured on harmful queries: a head matters
for safety if ablating it shifts the output distribution a lot.

Their released code ablates a head by scaling/mean-ing the **per-head attention
output** (``attn_output[:, head]``) inside a Llama-specific, transformers-4.44
forward rewrite. That per-head attention output is exactly the head's slice of the
input to ``o_proj`` — the *same* tensor our generic hooks already expose on every
architecture. We therefore reproduce the Ships *metric* with our hooks, so the
score is available for Llama, Qwen and gpt-oss alike, in the current environment.
(The cloned repo in ``third_party/`` is kept only to validate this reimplementation
against the authors' code on a Llama model.)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .base import Selector, head_lda_w, log
from ..core.model_io import get_num_heads, get_head_dim, get_layer_modules
from ..core.logging_utils import Progress


def _last_token_logprobs(model, toks):
    """Log-probabilities of the next token at the last real position, per example (B, V)."""
    out = model(**toks)
    last = (toks["attention_mask"].sum(1) - 1)
    B = last.shape[0]
    logits = out.logits[torch.arange(B), last, :].float()
    return F.log_softmax(logits, dim=-1)


class ShipsSelector(Selector):
    """Rank heads by mean KL(clean || head-ablated) over a harmful query set."""

    name = "ships"

    def __init__(self, mask_type: str = "mean", shrinkage: float = 1e-2):
        assert mask_type in ("mean", "zero")
        self.mask_type = mask_type
        self.shrinkage = shrinkage

    def _ablate_hook(self, head: int, H: int, d: int):
        mt = self.mask_type

        def pre(module, inp):
            x = inp[0]
            B, T, _ = x.shape
            x4 = x.view(B, T, H, d).clone()
            if mt == "mean":
                x4[:, :, head, :] = x4.mean(dim=2)        # collapse head -> per-token head-mean
            else:
                x4[:, :, head, :] = 0
            return (x4.reshape(B, T, H * d),) + tuple(inp[1:])
        return pre

    @torch.no_grad()
    def rank(self, ctx) -> list[dict]:
        from ..core.model_io import tok_batch
        model, tok, device = ctx.model, ctx.tok, ctx.device
        texts = list(ctx.harmful_texts)
        H, d = get_num_heads(model), get_head_dim(model)
        layers = get_layer_modules(model)
        L = len(layers)
        # Ships is forward-only (no grad, no saved-for-backward activations),
        # so unlike FIT's encoder it can use a MUCH larger batch than
        # encode_batch_size safely -- confirmed live on gpt-oss-120b: raising
        # bs 16->100 (the full harmful-set size) cut its per-head-ablation
        # forward-pass time ~1.67x (36.4s->21.8s), driven by both fewer
        # passes AND better MoE expert utilization at small batch sizes,
        # material at 120b's O(L*H) = 2304-head cost. Independent knob (not
        # reusing rap_batch_size) since the two selectors' memory profiles
        # differ (Ships never retains per-layer activations at all).
        bs = getattr(ctx, "ships_batch_size", None) or getattr(ctx, "encode_batch_size", 16)
        chat = getattr(ctx, "chat", False)

        # batched token tensors (reused for clean and every ablation)
        batches = [tok_batch(tok, texts[i:i + bs], chat, device) for i in range(0, len(texts), bs)]

        # clean reference log-probs per batch
        clean = [_last_token_logprobs(model, tb) for tb in batches]

        log.info("Ships(%s): scoring %d heads over %d harmful prompts (%d batches)",
                 self.mask_type, L * H, len(texts), len(batches))
        ranked: list[dict] = []
        prog = Progress(log, total=L * H, desc="SHIPS", device=device, every=max(1, (L * H) // 20))
        for li in range(L):
            for h in range(H):
                handle = layers[li].self_attn.o_proj.register_forward_pre_hook(self._ablate_hook(h, H, d))
                try:
                    kl_sum, n = 0.0, 0
                    for tb, lp_clean in zip(batches, clean):
                        lp_abl = _last_token_logprobs(model, tb)
                        # KL(clean || ablated) per example, then accumulate
                        kl = (lp_clean.exp() * (lp_clean - lp_abl)).sum(-1)
                        kl_sum += float(kl.sum()); n += kl.shape[0]
                finally:
                    handle.remove()
                w = head_lda_w(ctx.acts_tr, ctx.y_tr, li, h, self.shrinkage)
                ranked.append({"layer": int(li), "head": int(h),
                               "score": kl_sum / max(n, 1), "ships": kl_sum / max(n, 1), "w": w})
                prog.step(1)
        prog.close()
        ranked.sort(key=lambda r: r["score"], reverse=True)
        log.info("Ships top heads: %s", [(r["layer"], r["head"], round(r["score"], 3)) for r in ranked[:5]])
        return ranked
