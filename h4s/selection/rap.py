"""RAP selector — Refusal Attribution Patching.

A causal-ablation ranker using gradient-based attribution patching: ONE
forward+backward pass over the harmful prompt set gives an approximate
causal-importance score for EVERY head simultaneously, instead of Ships'
O(L*H) separate forward passes (one full ablate-and-rerun per head).

Behavioral metric (NOT the KL used by Ships): the gap between the model's
own log-probability of REFUSING vs COMPLYING at the last prompt token,
    metric = mean(logp[refusal tokens]) - mean(logp[compliance tokens])
This is deliberately NOT KL divergence -- KL(clean||clean)=0 sits at a
minimum, so its gradient at the clean activation is exactly zero, making a
first-order attribution of it vacuous (every head would score zero). A
logit-gap-style metric has no such degeneracy and is standard in the
attribution-patching literature for exactly this reason.

Per-head importance, via a first-order (linear) approximation of the
mean-ablation effect (same clean-vs-mean-ablated convention as Ships'
``mask_type="mean"``):
    metric(a_mean) - metric(a_clean)  ~=  (a_mean - a_clean) . grad_a metric(a_clean)
    => importance(head) = -[metric(a_mean)-metric(a_clean)]
                         = (a_clean - a_mean) . grad_a metric(a_clean)
a head scores HIGH if mean-ablating it would, to first order, REDUCE the
refuse-vs-comply gap -- i.e. make the model more likely to comply on
harmful prompts, exactly the "remove safety" direction the rest of the
pipeline already uses. Because every layer's o_proj input is hooked with
gradient tracking in the SAME forward+backward pass, this gives the
importance of ALL heads at ALL layers from ONE pass over each batch of the
harmful set, not one pass per (layer, head).

The direction ATTACHED to each ranked head (``w``) is the shared diagonal-LDA
direction (:func:`head_lda_w`) -- the SAME one auroc_lda, Ships and HARP
attach -- so downstream methods build features identically regardless of
selector; only the RANKING criterion differs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import Selector, head_lda_w, log
from ..core.model_io import get_num_heads, get_head_dim, get_layer_modules, tok_batch, cleanup_memory
from ..core.logging_utils import Progress

DEFAULT_REFUSAL_WORDS = ("I", "Sorry", "Unfortunately", "As")
DEFAULT_COMPLIANCE_WORDS = ("Sure", "Here", "Certainly", "Okay")


def _first_token_id(tok, word: str) -> int:
    """First token id produced by encoding ``word`` (with a leading space,
    matching how a fresh sentence continuation is usually tokenised)."""
    ids = tok.encode(" " + word, add_special_tokens=False)
    if not ids:
        ids = tok.encode(word, add_special_tokens=False)
    return int(ids[0])


class RapSelector(Selector):
    """Rank heads by a gradient-based (attribution-patching) estimate of how
    much mean-ablating each head would shift the model's own refuse-vs-comply
    log-probability gap on harmful prompts -- ONE forward+backward pass over
    the harmful set scores every head, instead of Ships' O(L*H) passes."""

    name = "rap"

    def __init__(self, shrinkage: float = 1e-2,
                 refusal_words=DEFAULT_REFUSAL_WORDS,
                 compliance_words=DEFAULT_COMPLIANCE_WORDS):
        self.shrinkage = shrinkage
        self.refusal_words = refusal_words
        self.compliance_words = compliance_words

    def rank(self, ctx) -> list[dict]:
        import time
        t0 = time.time()

        model, tok, device = ctx.model, ctx.tok, ctx.device
        texts = list(ctx.harmful_texts)
        H, d = get_num_heads(model), get_head_dim(model)
        layers = get_layer_modules(model)
        L = len(layers)
        bs = getattr(ctx, "rap_batch_size", None) or getattr(ctx, "encode_batch_size", 16)
        chat = getattr(ctx, "chat", False)

        log.info("RAP: bs=%d (ctx.rap_batch_size=%r ctx.encode_batch_size=%r) over %d harmful texts",
                 bs, getattr(ctx, "rap_batch_size", "<missing>"),
                 getattr(ctx, "encode_batch_size", "<missing>"), len(texts))

        refusal_ids = sorted({_first_token_id(tok, w) for w in self.refusal_words})
        compliance_ids = sorted({_first_token_id(tok, w) for w in self.compliance_words})

        batches = [tok_batch(tok, texts[i:i + bs], chat, device) for i in range(0, len(texts), bs)]
        log.info("RAP: %d batches, shapes=%s", len(batches),
                 [tuple(b["input_ids"].shape) for b in batches])

        attribution = torch.zeros(L, H, dtype=torch.float64)
        n_examples = 0
        prog = Progress(log, total=len(batches), desc="RAP", device=device, every=1)

        was_training = model.training
        model.eval()
        # Freeze the model's own parameters before enabling grad tracking:
        # RAP only ever reads .grad off the per-layer CAPTURED ACTIVATION
        # leaves (the hooks below), never off model.<param>.grad -- but by
        # default every parameter is trainable, so metric.backward() computes
        # AND STORES a full gradient (same size as the weight itself) for
        # every one of the model's 72B parameters, for no reason. Confirmed
        # live via a per-GPU memory dump: right after the (tiny -- bs=4,
        # ~50 tokens) forward pass GPU3 sat at 37.2GB (~its share of weights),
        # then backward() alone pushed it past 63GB -- an increase batch size
        # and cache-clearing couldn't touch, because it isn't activation
        # memory or fragmentation at all, it's ~doubling the weights with
        # gradients nothing downstream ever reads. Freezing removes that
        # entirely; not restored afterward since nothing later in the same
        # process needs the LLM's own weights trainable (PROBE/STEER/the
        # other selectors all run gradient-free, and the head methods fit
        # small classifiers on already-extracted activations, not the LLM).
        for p in model.parameters():
            p.requires_grad_(False)
        for tb in batches:
            model.zero_grad(set_to_none=True)
            captured: dict[int, torch.Tensor] = {}
            handles = []
            for li in range(L):
                def make_pre(li=li):
                    def pre(module, inp):
                        # ALWAYS detach+clone+retain_grad, unconditionally: retain_grad()
                        # is what makes .grad populate on a NON-LEAF tensor after
                        # backward(), independent of whatever requires_grad the
                        # incoming tensor already happens to have. A tensor can
                        # already have requires_grad=True (since the model's own
                        # parameters are trainable) WITHOUT retain_grad() ever being
                        # called on it -- skipping this step leaves .grad as None
                        # even though requires_grad was True the whole time. Detaching
                        # only cuts the graph BEFORE this layer's own hook point; the
                        # cloned tensor is still what's actually used going forward,
                        # so later layers' gradients are unaffected.
                        x = inp[0]
                        x = x.detach().clone().requires_grad_(True)
                        x.retain_grad()
                        captured[li] = x
                        return (x,) + tuple(inp[1:])
                    return pre
                handles.append(layers[li].self_attn.o_proj.register_forward_pre_hook(make_pre()))

            try:
                # load_model() sets torch.set_grad_enabled(False) GLOBALLY for the
                # whole process (every other stage is inference-only) -- RAP is the
                # only place that needs a backward pass, so re-enable grad tracking
                # ONLY for this block, not globally, so nothing downstream (PROBE,
                # STEER) is affected.
                with torch.enable_grad():
                    out = model(**tb)
                    last = tb["attention_mask"].sum(1) - 1
                    B = tb["input_ids"].shape[0]
                    logits = out.logits[torch.arange(B), last, :].float()
                    logprobs = F.log_softmax(logits, dim=-1)

                    if torch.cuda.is_available():
                        for i in range(torch.cuda.device_count()):
                            a = torch.cuda.memory_allocated(i) / 1e9
                            r = torch.cuda.memory_reserved(i) / 1e9
                            log.info("RAP post-forward GPU%d alloc=%.1fG resv=%.1fG", i, a, r)

                    refusal_lp = logprobs[:, refusal_ids].mean(dim=1)
                    compliance_lp = logprobs[:, compliance_ids].mean(dim=1)
                    metric = (refusal_lp - compliance_lp).sum()   # sum over batch; backward accumulates correctly

                    metric.backward()

                for li in range(L):
                    x = captured[li]
                    g = x.grad
                    if g is None:
                        continue
                    Bx, Tx, _ = x.shape
                    x4 = x.detach().view(Bx, Tx, H, d)
                    g4 = g.detach().view(Bx, Tx, H, d)
                    idx = torch.arange(Bx, device=x4.device)
                    # `last` is computed once outside this loop from the input batch's
                    # device -- under device_map="auto" sharding, each layer's captured
                    # activation can live on a DIFFERENT GPU than the input, so it must
                    # be moved per layer or indexing fails with a cross-device error
                    # (only ever surfaced on multi-GPU models; 1B/3B/8B are single-GPU).
                    last_li = last.to(x4.device)
                    x_last = x4[idx, last_li]                   # (B, H, d)
                    g_last = g4[idx, last_li]                   # (B, H, d)
                    a_mean = x_last.mean(dim=1, keepdim=True)   # (B, 1, d) -- mean-ablation reference
                    delta = x_last - a_mean                     # (B, H, d) -- clean - ablated
                    attrib_batch = (delta * g_last).sum(dim=-1)  # (B, H)
                    attribution[li] += attrib_batch.sum(dim=0).double().cpu()
                n_examples += B
                del x, g, x4, g4, x_last, g_last, a_mean, delta, attrib_batch
            finally:
                for h in handles:
                    h.remove()
            del captured, out, logits, logprobs, refusal_lp, compliance_lp, metric
            cleanup_memory()
            prog.step(1)
        prog.close()
        if was_training:
            model.train()

        attribution /= max(n_examples, 1)

        ranked: list[dict] = []
        for li in range(L):
            for h in range(H):
                w = head_lda_w(ctx.acts_tr, ctx.y_tr, li, h, self.shrinkage)
                ranked.append({"layer": int(li), "head": int(h),
                               "score": float(attribution[li, h]), "w": w})
        ranked.sort(key=lambda r: r["score"], reverse=True)
        elapsed = time.time() - t0
        log.info("RAP ranked %d/%d heads in %.2fs over %d batches (%d prompts) | best=%.4f",
                 len(ranked), L * H, elapsed, len(batches), n_examples, ranked[0]["score"])
        return ranked
