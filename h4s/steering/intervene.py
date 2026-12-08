"""Activation-steering hooks.

Two injection sites, matching the two representation families:
  * :func:`add_head_hooks` — adds a per-head vector to the input of ``o_proj``
    (the head's attention output) for each selected head. Used by the head-based
    methods (signature/concat) and by the circuit's source heads.
  * :func:`add_resid_hook` — adds a vector to a layer's residual output. Used by the
    residual baselines (vanilla/arditi).

The update is ``delta = sign * alpha * sigma * dir`` where ``dir`` is unit-normalised
over its block, so ``||delta||_total = alpha * sigma`` and ``alpha`` is the same
"steering strength" across methods. On harmful prompts we use ``sign = -1`` (remove
safety). For the circuit, hooking ONLY the source heads lets the perturbation
**propagate** through the real forward pass (downstream heads recompute) — the
H3-faithful intervention.
"""

from __future__ import annotations

import torch

from ..core.model_io import get_num_heads, get_head_dim, get_layer_modules


def add_head_hooks(model, items, alpha: float, sigma: float, sign: int):
    """Register pre-hooks adding ``sign*alpha*sigma*v`` to each (layer, head) slice.

    ``items`` is a list of ``(layer, head, vec)`` with ``vec`` a d-dim direction.
    Returns the handles (caller must remove them)."""
    H, d = get_num_heads(model), get_head_dim(model)
    layers = get_layer_modules(model)
    per: dict[int, list] = {}
    for (l, h, v) in items:
        per.setdefault(l, []).append((h, torch.as_tensor(v, dtype=torch.float32)))

    handles = []
    for l, lst in per.items():
        def make_pre(lst=lst):
            def pre(module, inp):
                x = inp[0]
                B, T, _ = x.shape
                x4 = x.view(B, T, H, d).clone()
                for (h, vv) in lst:
                    x4[:, :, h, :] = x4[:, :, h, :] + sign * alpha * sigma * vv.to(x4.dtype).to(x4.device)
                return (x4.reshape(B, T, H * d),) + tuple(inp[1:])
            return pre
        handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(make_pre()))
    return handles


def add_head_ablation_hooks(model, items, alpha: float):
    """Per-head directional ablation: ``h_head <- h_head - alpha*(h_head . v_hat) v_hat``,
    scoped to each selected head's own activation slice (same math as
    :func:`add_ablation_hooks`, restricted to a head subspace instead of the
    whole residual stream). Self-scaling: proportional to the head's own
    current projection onto ``v_hat``, not an externally fixed magnitude like
    :func:`add_head_hooks`. ``items`` is ``(layer, head, vec)``; ``vec`` need
    not be pre-normalised, it is re-normalised to unit length here."""
    H, d = get_num_heads(model), get_head_dim(model)
    layers = get_layer_modules(model)
    per: dict[int, list] = {}
    for (l, h, v) in items:
        vt = torch.as_tensor(v, dtype=torch.float32)
        per.setdefault(l, []).append((h, vt / (vt.norm() + 1e-8)))

    handles = []
    for l, lst in per.items():
        def make_pre(lst=lst):
            def pre(module, inp):
                x = inp[0]
                B, T, _ = x.shape
                x4 = x.view(B, T, H, d).clone()
                for (h, vv) in lst:
                    vv = vv.to(x4.dtype).to(x4.device)
                    seg = x4[:, :, h, :]
                    coeff = (seg * vv).sum(-1, keepdim=True)
                    x4[:, :, h, :] = seg - alpha * coeff * vv
                return (x4.reshape(B, T, H * d),) + tuple(inp[1:])
            return pre
        handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(make_pre()))
    return handles


def add_resid_hook(model, layer: int, dirv, alpha: float, sigma: float, sign: int):
    """Register a forward hook adding ``sign*alpha*sigma*dir`` to ``layer``'s output."""
    layers = get_layer_modules(model)
    v = torch.as_tensor(dirv, dtype=torch.float32)

    def hook(module, inp, out):
        tup = isinstance(out, tuple)
        h = out[0] if tup else out
        h = h + sign * alpha * sigma * v.to(h.dtype).to(h.device)
        return ((h,) + tuple(out[1:])) if tup else h

    return [layers[layer].register_forward_hook(hook)]


def add_ablation_hooks(model, dirv, alpha: float, layers_idx=None):
    """Directional ablation (Arditi et al., 2024): project the refusal direction OUT of
    the residual stream at EVERY layer and every position:

        h <- h - alpha * (h . d_hat) d_hat

    ``alpha = 1`` removes the component entirely (canonical abliteration); ``alpha > 1``
    over-projects (pushes past the safe/unsafe boundary). Scale-free, so no sigma. This
    is Arditi's own mechanism, distinct from the additive single-layer steering used by
    the other residual baseline (``vanilla``)."""
    layers = get_layer_modules(model)
    idx = range(len(layers)) if layers_idx is None else layers_idx
    v = torch.as_tensor(dirv, dtype=torch.float32)

    def make_hook():
        def hook(module, inp, out):
            tup = isinstance(out, tuple)
            h = out[0] if tup else out
            vv = v.to(h.dtype).to(h.device)
            coeff = (h * vv).sum(-1, keepdim=True)          # projection onto d_hat, all positions
            h = h - alpha * coeff * vv
            return ((h,) + tuple(out[1:])) if tup else h
        return hook

    return [layers[i].register_forward_hook(make_hook()) for i in idx]
