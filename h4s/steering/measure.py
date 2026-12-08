"""Activation-norm measurement for steering magnitude calibration.

To make ``alpha`` a comparable "steering strength" across methods, the injected
vector is scaled by the natural norm of the thing being perturbed:
  * ``sigma_block`` — mean L2 norm of the concatenation of the K selected heads'
    activations (used for head-space methods),
  * ``sigma_resid`` — mean L2 norm of the residual stream at the steering layer
    (used for residual-space methods).

Norms are measured at the last token of the (chat-formatted) harmful prompts, with
LEFT padding so ``[-1]`` is the final real token (matching the generation context).
"""

from __future__ import annotations

import numpy as np
import torch

from ..core.model_io import get_num_heads, get_head_dim, get_layer_modules, tok_batch
from ..core.logging_utils import get_logger

log = get_logger("h4s.steer")


@torch.no_grad()
def measure_sigmas(model, tok, texts, heads, resid_layer: int, device: str,
                   bs: int = 8, chat: bool = False):
    """Return (sigma_block, sigma_resid) over the harmful prompts."""
    H, d = get_num_heads(model), get_head_dim(model)
    layers = get_layer_modules(model)
    head_layers = sorted({l for (l, _) in heads})

    prev_side = tok.padding_side
    tok.padding_side = "left"                       # so [-1] is the last real token

    store: dict[int, torch.Tensor] = {}
    handles = []
    for li in head_layers:
        def mk(li):
            def hook(m, inp, out):
                store[li] = inp[0].detach().float().cpu()
            return hook
        handles.append(layers[li].self_attn.o_proj.register_forward_hook(mk(li)))

    resid_norms = []

    def resid_hook(m, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        resid_norms.append(h.detach().float()[:, -1, :].norm(dim=-1).cpu())

    handles.append(layers[resid_layer].register_forward_hook(resid_hook))

    block_norms = []
    try:
        for i in range(0, len(texts), bs):
            toks = tok_batch(tok, texts[i:i + bs], chat, device)
            model(**toks)
            B = toks["input_ids"].shape[0]
            # (B, K, d) at the last token of the selected heads
            Hb = np.stack([store[l].view(B, -1, H, d)[:, -1, h, :].numpy() for (l, h) in heads], axis=1)
            block_norms.append(np.linalg.norm(Hb.reshape(B, -1), axis=1))
    finally:
        for h in handles:
            h.remove()
        tok.padding_side = prev_side

    sigma_block = float(np.concatenate(block_norms).mean())
    sigma_resid = float(torch.cat(resid_norms).mean())
    log.info("sigma_block=%.2f (K=%d heads) | sigma_resid=%.2f (L%d)",
             sigma_block, len(heads), sigma_resid, resid_layer)
    return sigma_block, sigma_resid
