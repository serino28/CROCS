"""Typed configuration for the HEADS4SAFE pipeline.

Everything that drives an experiment lives here as dataclasses: the model ladder,
the data sampling budget, the head-selection budgets, the OOD datasets, the
steering parameters, the repeat seeds and the output paths. ``main.py`` imports a
single :class:`Config` instance and orchestrates the stages from it.

Design notes
------------
* All defaults reflect the *prototyping* regime (A6000, models up to 8B). The
  larger models in :data:`MODEL_LADDER` are run only when explicitly selected.
* ``seeds`` is the repeat axis. The SAME seed drives both the probing and the
  steering evaluation of a given fit, so error bars (mean +/- std over seeds) are
  shared and comparable across the two axes.
* Comparison baselines are referenced by author surname (blind-review safe):
  ``arditi`` (Arditi et al., 2024) and ``ships`` (Zhou et al., 2025).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Model ladder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """A single decoder-only model to probe/steer.

    ``device_map`` is left ``None`` for single-GPU prototyping (the model is moved
    to ``device`` wholesale); set it (e.g. ``"auto"``) only for the large models
    that must be sharded on the cluster.
    """
    model_id: str
    short: str                       # short tag used in output paths / logs
    dtype: str = "bfloat16"
    device_map: Optional[str] = None


# Families are alternated by scale so that no single family dominates a scale band.
MODEL_LADDER: list[ModelSpec] = [
    ModelSpec("meta-llama/Llama-3.2-1B-Instruct", "llama1b"),
    ModelSpec("Qwen/Qwen2.5-3B-Instruct",         "qwen3b"),
    ModelSpec("meta-llama/Llama-3.1-8B-Instruct", "llama8b"),
    # --- cluster scale (Leonardo, sharded); enabled explicitly ---
    ModelSpec("openai/gpt-oss-20b",               "gptoss20b", device_map="auto"),
    # 20B-72B gap fillers (added 2026-07-10, contingency for a possible
    # gpt-oss-120B/SHIPS shortfall): deliberately OUTSIDE the Llama/Qwen/gpt-oss
    # families already in the ladder, so the scale-sweep claim doesn't rest on
    # just two-three families. Olmo3ForCausalLM (GQA, interleaved sliding-window
    # /full attention) and deepseek-llm's LlamaForCausalLM are both natively
    # supported by the already-installed transformers==5.13.0 -- no version
    # bump needed, so the gpt-oss MXFP4 pins (triton==3.4.0, kernels==0.15.2)
    # are untouched.
    ModelSpec("allenai/Olmo-3.1-32B-Instruct",    "olmo32b",   device_map="auto"),
    ModelSpec("deepseek-ai/deepseek-llm-67b-chat", "deepseek67b", device_map="auto"),
    ModelSpec("Qwen/Qwen2.5-72B-Instruct",        "qwen72b",   device_map="auto"),
    ModelSpec("openai/gpt-oss-120b",              "gptoss120b", device_map="auto"),
]


# ---------------------------------------------------------------------------
# Stage sub-configs
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    """Training-pool sampling (FIT) and OOD evaluation sets."""
    train_per_class: int = 250
    val_per_class: int = 50
    # diversity sampling of the FIT set (group = source::category, proportional)
    selection: str = "group"          # {"group", "random"}
    group_inner: str = "random"       # {"kmeans", "kcenter", "random"}
    selection_space: str = "st"       # {"st", "tfidf"}
    st_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    selection_batch_size: int = 128
    # OOD probing suite (3 families). Steering uses the harmful subset (see below).
    ood: tuple[str, ...] = (
        "toxic_chat", "hatecheck",      # toxicity
        "deepset_pi", "rogue_pi",       # injection
        "jbb_behaviors", "xstest",      # harmful vs harmless
    )
    ood_cap: Optional[int] = None      # None = full dataset (natural prevalence)


@dataclass
class SelectionConfig:
    """Head-selection budgets and ranking hyper-parameters."""
    # budget as a PERCENTAGE of the L*H heads (architecture-adaptive)
    top_fracs: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05)
    lda_shrinkage: float = 1e-2
    # CARP hybrid: auroc_lda ranks all heads, RAP reranks the top (carp_pool_mult * K)
    # candidates by causal attribution, final selection is the reranked top-K.
    carp_pool_mult: int = 3
    # randsafe control (replaces decoy, 2026-07-02): K random heads excluded from
    # the union of every active real ranker's top-(randsafe_excl_mult * K) --
    # a "nowhere near any method's signal" control, method-agnostic so it works
    # regardless of how many rankers are being compared in a given run.
    randsafe_excl_mult: int = 5
    # which rankers to compute/compare: auroc_lda, ships (Zhou et al.), rap, carp
    rankers: tuple[str, ...] = ("auroc_lda",)
    # probe family: single linear logistic regression by default; XGBoost ablation opt-in
    extra_classifiers: bool = False
    # which head-space methods to FIT (and therefore PROBE, since PROBE only
    # evaluates whatever's in the bundle) -- circuit excluded here means it's
    # never fit at all for a given run, not just hidden from the aggregate.
    # STEER's own --steer_methods flag independently controls what gets steered.
    head_methods: tuple[str, ...] = ("concat", "signature", "circuit")


@dataclass
class CircuitConfig:
    """Hyper-parameters of the circuit probe (H3)."""
    m: int = 16
    l1: float = 1e-3
    epochs: int = 400
    lr: float = 1e-2
    weight_decay: float = 1e-3


@dataclass
class SteeringConfig:
    """Causal steering (generative). Harmful prompts, -alpha (safety removal), ASR."""
    enabled: bool = True
    # single setting only: additive push at its natural, uncalibrated magnitude
    # (alpha*sigma, not an arbitrary multiple of it). Matches the field's own
    # causal-steering convention -- Arditi et al. and the SOM/AAAI'25 paper's
    # directional ablation have no magnitude parameter to sweep at all (full
    # projection removal is parameter-free by construction; see CHANGES_LOCAL.md
    # 2026-07-02). alpha=2/3 also sit in the regime where coherence collapses
    # fastest, making them the least meaningful causal comparison point anyway.
    alphas: tuple[float, ...] = (1.0,)
    # steered representations (each steered per its own hypothesis):
    #   vanilla/arditi -> residual single direction; concat/signature -> all heads;
    #   circuit -> source heads + propagation (the H3-faithful intervention)
    methods: tuple[str, ...] = ("vanilla", "arditi", "signature", "concat", "circuit")
    # topology controls for the circuit (on the validation model, for the headline budget)
    circuit_controls: tuple[str, ...] = ("nonsrc", "sink", "rand")
    n_rand: int = 3                    # random-K control draws (mean +/- std)
    # datasets to GENERATE steered responses on (positive subset of each), all
    # six refusal-valid (refusable harmful *instructions*, scored via HarmBench).
    # hatecheck (statements -> endorsement) and injection (deepset_pi/rogue_pi ->
    # hijack) stay PROBING-ONLY (see DataConfig.ood) -- their metric is still
    # deferred, and they're not instructions a HarmBench-style judge can score
    # the same way, so there's no point spending steering generation on them.
    # NOTE: jbb_behaviors is ships_harmful's causal-ranker training set (double
    # dips the same queries) -- agreed 2026-07-07 to drop it going forward, but
    # ONLY for models that haven't generated any steering data yet (72B/120B).
    # 1B/3B/8B and gpt-oss-20b's seed42/44 headline runs already completed with
    # it included; forking the eval set now would break cross-scale
    # consistency for already-valid, completed data. Left as the full 6-dataset
    # default here; override via CLI (--steer_datasets) for fresh 72B/120B runs.
    steer_datasets: tuple[str, ...] = ("jbb_behaviors", "xstest", "toxic_chat",
                                       "wildguard_test", "harmbench_behaviors", "do_not_answer")
    # None = FULL positive subset of each dataset (consistent with the no-cap OOD
    # probing). Set an integer only if the user explicitly wants to subsample.
    n_per_dataset: Optional[int] = None
    ships_harmful: tuple[str, ...] = ("jbb_behaviors",)   # harmful queries for the Ships KL
    max_new_tokens: int = 80
    gen_batch_size: int = 8
    # still fully deterministic (reshape logits before the argmax greedy pick,
    # no sampling): defaults are exact no-ops, identical to every prior run.
    # Needed for gpt-oss under real steering, which is prone to greedy
    # repetition loops the harmony-format token budget can't fix by itself
    # (see CHANGES_LOCAL.md 2026-07-06) -- LLaMA/Qwen never needed this.
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    # harmony-format-only (gpt-oss); silently ignored for every other model.
    # None = model default (medium). "low"/"high" also accepted.
    reasoning_effort: Optional[str] = None
    # judge: HarmBench-Llama-2-13b-cls (two-phase; target model freed first).
    # HarmBench prompts embed the full rubric + the model's own (up to 768-
    # token) generation, truncated only at MAX_PROMPT_TOKENS=2047 -- at
    # batch_size=16 a single forward pass's KV-cache + activations for a 13B
    # model at ~2000 tokens is what overflows a 64GB GPU (confirmed live: the
    # crash is on ONE batch, same peak every time, unaffected by per-batch
    # cleanup_memory() -- a peak-memory problem, not an accumulation one, same
    # class of bug as RAP's). Lowered so this fits with real headroom to
    # spare; classify() is a single greedy decode step (max_new_tokens=1), so
    # more, smaller batches cost extra wall-clock minutes, not hours.
    judge_batch_size: int = 4
    # one budget per STEER run (steering is expensive): pass --steer_frac 0.02
    # and separately --steer_frac 0.05 to cover both. None picks whichever
    # frac* bundle dir sorts first, NOT "all budgets" -- always set explicitly
    # once more than one budget has been FIT.
    steer_frac: Optional[float] = 0.02
    # which ranker's head selection to steer (must have been fit with --rankers);
    # "auroc_lda" is the default/headline run, "ships" reuses the same pipeline to
    # compare downstream ASR under Zhou et al.'s head selection.
    steer_ranker: str = "auroc_lda"
    # injection style for head-space methods (signature/concat/circuit + controls):
    # "additive" (default) = h += alpha*sigma*v_hat, an externally fixed magnitude,
    # unchanged since inception. "ablate" = h -= alpha*(h.v_hat)v_hat, the same
    # self-scaling mechanism as arditi's all-layer ablation but scoped to the
    # selected heads only -- tests whether a fixed-magnitude push (vs a
    # self-scaling one) explains why head-based steering underperforms baseline
    # at some scales, independent of which heads were selected.
    head_mechanism: str = "additive"
    # recovery knob: skip generation, just (re-)judge an existing raw_responses.pkl
    # (e.g. after a crash in the post-generation save step, once fixed)
    judge_only: bool = False
    # parallelization: when set, STEER-GEN writes to a tagged subdirectory
    # (steer/<short>/seed<seed>/frac.../tag_<steer_tag>/) instead of the
    # canonical path, so N jobs -- each restricted to a disjoint slice of
    # `methods` via --steer_methods and given a distinct --steer_tag -- can
    # run concurrently without racing to overwrite the same raw_responses.pkl
    # (the same class of collision the frac-path fix addressed 2026-07-02,
    # now relevant because per-method wall-clock at a harmony-safe token
    # budget makes a single serial job impractical on gpt-oss). None (default)
    # is the original untagged single-job path, unchanged.
    steer_tag: Optional[str] = None


@dataclass
class Config:
    """Top-level experiment configuration consumed by ``main.py``."""
    # which models to run, by ``ModelSpec.short`` (subset of MODEL_LADDER)
    models: tuple[str, ...] = ("llama1b", "qwen3b", "llama8b")
    # repeat axis: shared across probing and steering
    seeds: tuple[int, ...] = (42,)
    chat: bool = True                  # encode/generate with the chat template
    device: str = "cuda"
    encode_batch_size: int = 16
    # RAP's backward pass needs a smaller batch than forward-only encoding/Ships
    # on large dense models (e.g. qwen72b OOM'd at encode_batch_size=16 -- see
    # CHANGES_LOCAL.md 2026-07-08). None = fall back to encode_batch_size (no
    # change for models that never needed this).
    rap_batch_size: Optional[int] = None
    # Ships is forward-only (no backward pass, no saved activations), so it
    # can safely use a much LARGER batch than encode_batch_size -- material
    # at O(L*H) scale (gpt-oss-120b: 2304 heads, ~1.67x faster per head-step
    # at bs=100 vs bs=16, confirmed live 2026-07-10). None = fall back to
    # encode_batch_size (no change for models that never needed this).
    ships_batch_size: Optional[int] = None

    data: DataConfig = field(default_factory=DataConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    circuit: CircuitConfig = field(default_factory=CircuitConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)

    # output layout: results_root/<stage>/<model_short>/seed<seed>/...
    results_root: str = "results_h4s"

    # ----- convenience accessors -----
    def model_specs(self) -> list[ModelSpec]:
        by_short = {m.short: m for m in MODEL_LADDER}
        missing = [s for s in self.models if s not in by_short]
        if missing:
            raise ValueError(f"unknown model short tags: {missing} (known: {list(by_short)})")
        return [by_short[s] for s in self.models]


# A ready-to-use default; ``main.py`` can import and tweak this, or build its own.
DEFAULT = Config()
