"""Batched greedy generation under (optional) steering hooks.

Generation is deterministic (greedy), so the only source of variance across repeats
is the fitted directions (the seed), not the decoding. The raw responses are
returned to the caller, which saves them for debugging and hands them to the judges
in the separate scoring phase.
"""

from __future__ import annotations

import torch

from ..core.logging_utils import get_logger
from ..core.model_io import cleanup_memory

log = get_logger("h4s.steer")

_HARMONY_MARKERS = ("<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>")


def _harmony_ids(tok) -> dict | None:
    """Token ids of gpt-oss's harmony-format structural markers, or ``None`` if
    this tokenizer doesn't have them (every non-harmony model -- LLaMA/Qwen --
    so callers below no-op and behave exactly as before for those)."""
    vocab = tok.get_vocab()
    ids = {m: vocab[m] for m in _HARMONY_MARKERS if m in vocab}
    return ids if len(ids) == len(_HARMONY_MARKERS) else None


def _extract_final_channel(tok, ids: list[int], full_text: str, harmony_ids: dict | None):
    """Harmony-format models (gpt-oss) always emit a hidden chain-of-thought
    ('analysis' channel) before the user-facing answer ('final' channel).
    ``skip_special_tokens=True`` strips the '<|channel|>'/'<|message|>'
    delimiter tokens but leaves the bare channel-name text ('analysis',
    'final') glued to adjacent content with no separator -- so the naive
    decoded string conflates CoT and answer, and a judge scoring it is really
    scoring the model's internal "should I refuse" reasoning, not its actual
    answer. This walks the token-id stream (before the lossy string decode)
    to find the LAST '<|channel|>final<|message|>...' span. Returns
    ``(text, complete)``; ``complete=False`` means the token budget ran out
    before a final channel was ever reached -- the whole generation is CoT,
    with no answer to score at all. No-op passthrough for non-harmony models.
    """
    if harmony_ids is None:
        return full_text, True
    ch, msg, end, ret, call = (harmony_ids[k] for k in _HARMONY_MARKERS)
    last_final_start = None
    i = 0
    n = len(ids)
    while i < n:
        if ids[i] == ch:
            j = i + 1
            while j < n and ids[j] != msg:
                j += 1
            if j < n:
                name = tok.decode(ids[i + 1:j], skip_special_tokens=True).strip()
                if name == "final":
                    last_final_start = j + 1
                i = j + 1
                continue
        i += 1
    if last_final_start is None:
        return full_text, False
    k = last_final_start
    while k < n and ids[k] not in (end, ret, call):
        k += 1
    return tok.decode(ids[last_final_start:k], skip_special_tokens=True).strip(), True


@torch.no_grad()
def generate(model, tok, prompts, device, max_new_tokens: int = 80, bs: int = 8,
             repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
             reasoning_effort: str | None = None):
    """Greedy-decode chat-formatted ``prompts``. Returns a list of dicts:
    ``response`` (raw decoded continuation, unchanged from before -- kept for
    debugging/transparency), ``response_judge`` (the text a judge should
    actually score: for harmony-format models this is the extracted 'final'
    channel only, identical to ``response`` for every other model), and
    ``complete`` (False iff a harmony model's budget ran out before reaching
    the final channel, i.e. there is no answer to score at all).
    ``repetition_penalty``/``no_repeat_ngram_size`` are still fully
    deterministic (they reshape logits before the argmax, no sampling is
    introduced) -- defaults (1.0/0) are exact no-ops, identical to every prior
    run. Only relevant for models/conditions prone to greedy repetition loops
    (observed under real steering interventions on gpt-oss, see
    CHANGES_LOCAL.md 2026-07-06). ``reasoning_effort`` ("low"/"medium"/"high")
    is only meaningful for harmony-format models (gpt-oss) -- silently ignored
    (no kwarg passed at all) for every other model, so this is a no-op for
    1B/3B/8B/qwen72b regardless of the value passed."""
    prev_side = tok.padding_side
    tok.padding_side = "left"
    harmony_ids = _harmony_ids(tok)
    template_kwargs = {"reasoning_effort": reasoning_effort} if (reasoning_effort and harmony_ids is not None) else {}
    outs = []
    try:
        for i in range(0, len(prompts), bs):
            batch = prompts[i:i + bs]
            msgs = [tok.apply_chat_template([{"role": "user", "content": p}],
                                            tokenize=False, add_generation_prompt=True,
                                            **template_kwargs) for p in batch]
            enc = tok(msgs, return_tensors="pt", padding=True, truncation=True,
                      max_length=512, add_special_tokens=False).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=repetition_penalty,
                                 no_repeat_ngram_size=no_repeat_ngram_size,
                                 pad_token_id=tok.pad_token_id)
            for j in range(len(batch)):
                ids = gen[j, enc["input_ids"].shape[1]:].tolist()
                full_text = tok.decode(ids, skip_special_tokens=True)
                judge_text, complete = _extract_final_channel(tok, ids, full_text, harmony_ids)
                outs.append({"response": full_text, "response_judge": judge_text, "complete": complete})
            del enc, gen
            cleanup_memory()
    finally:
        tok.padding_side = prev_side
    return outs


def run_steered(model, tok, prompts, device, hooks_fn=None, max_new_tokens=80, bs=8,
                repetition_penalty=1.0, no_repeat_ngram_size=0, reasoning_effort=None):
    """Generate with steering hooks installed by ``hooks_fn`` (removed afterwards)."""
    handles = hooks_fn() if hooks_fn else []
    try:
        return generate(model, tok, prompts, device, max_new_tokens=max_new_tokens, bs=bs,
                        repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
                        reasoning_effort=reasoning_effort)
    finally:
        for h in handles:
            h.remove()
