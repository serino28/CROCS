"""HEADS4SAFE orchestrator.

Runs the full pipeline model-by-model, keeping at most one large model resident at
a time:

    for each model:
        load model
        for each seed:  FIT -> PROBE -> STEER (generate, save responses)
        free model
        load refusal judge ;  for each seed: STEER (judge)  ;  free judge
        AGGREGATE (mean +/- std over seeds)

Configuration comes from :class:`h4s.core.config.Config` (a few common knobs are
exposed on the command line). Designed to run under ``nohup`` with an informative
log file.

Example:
    python -m h4s.main --models llama1b --seeds 42 --logfile run_llama1b.log
"""

from __future__ import annotations

import argparse
import time

from .core import config as CFG
from .core import model_io as MIO
from .core.logging_utils import setup_logging, banner, gpu_mem_str
from .eval import fit as FIT
from .eval import probing as PROBE
from .eval import steering as STEER
from .eval import aggregate as AGG
from .steering.judges import HarmBenchJudge


def build_config(args) -> CFG.Config:
    cfg = CFG.Config()
    if args.models:
        cfg.models = tuple(args.models)
    if args.seeds:
        cfg.seeds = tuple(args.seeds)
    if args.fracs:
        cfg.selection.top_fracs = tuple(args.fracs)
    if args.steer_frac is not None:
        cfg.steering.steer_frac = args.steer_frac
    elif args.fracs:
        cfg.steering.steer_frac = args.fracs[0]
    if args.rankers:
        cfg.selection.rankers = tuple(args.rankers)
    if args.head_methods:
        cfg.selection.head_methods = tuple(args.head_methods)
    if args.steer_ranker:
        cfg.steering.steer_ranker = args.steer_ranker
    if args.head_mechanism:
        cfg.steering.head_mechanism = args.head_mechanism
    if args.steer_methods:
        cfg.steering.methods = tuple(args.steer_methods)
    if args.no_steer:
        cfg.steering.enabled = False
    if args.results_root:
        cfg.results_root = args.results_root
    # memory / cost knobs
    if args.encode_batch_size:
        cfg.encode_batch_size = args.encode_batch_size
    if args.rap_batch_size:
        cfg.rap_batch_size = args.rap_batch_size
    if args.ships_batch_size:
        cfg.ships_batch_size = args.ships_batch_size
    if args.gen_batch_size:
        cfg.steering.gen_batch_size = args.gen_batch_size
    if args.judge_batch_size:
        cfg.steering.judge_batch_size = args.judge_batch_size
    if args.max_new_tokens:
        cfg.steering.max_new_tokens = args.max_new_tokens
    if args.repetition_penalty is not None:
        cfg.steering.repetition_penalty = args.repetition_penalty
    if args.no_repeat_ngram_size is not None:
        cfg.steering.no_repeat_ngram_size = args.no_repeat_ngram_size
    if args.reasoning_effort:
        cfg.steering.reasoning_effort = args.reasoning_effort
    if args.n_per_dataset is not None:
        cfg.steering.n_per_dataset = args.n_per_dataset
    if args.no_controls:
        cfg.steering.circuit_controls = ()
    if args.steer_datasets:
        cfg.steering.steer_datasets = tuple(args.steer_datasets)
    if args.alphas:
        cfg.steering.alphas = tuple(args.alphas)
    if args.judge_only:
        cfg.steering.judge_only = True
    if args.steer_tag:
        cfg.steering.steer_tag = args.steer_tag
    return cfg


def run(cfg: CFG.Config, stages: set[str], log) -> None:
    banner(log, "HEADS4SAFE RUN", f"models={cfg.models}", f"seeds={cfg.seeds}",
           f"stages={sorted(stages)}")
    for spec in cfg.model_specs():
        t_model = time.time()
        banner(log, "MODEL", spec.model_id, spec.short, char="#")

        need_model = {"fit", "probe", "steer"} & stages
        if cfg.steering.judge_only:
            need_model -= {"steer"}
        if need_model:
            model, tok = MIO.load_model(spec.model_id, cfg.device, spec.dtype, spec.device_map)
            try:
                for seed in cfg.seeds:
                    if "fit" in stages:
                        FIT.run_fit(model, tok, cfg, spec, seed)
                    if "probe" in stages:
                        PROBE.run_probe(model, tok, cfg, spec, seed)
                    if "steer" in stages and cfg.steering.enabled and not cfg.steering.judge_only:
                        STEER.run_steer_generate(model, tok, cfg, spec, seed)
            finally:
                MIO.free_model(model, tok, device=cfg.device)

        # judging phase (target model freed; judge resident)
        if "steer" in stages and cfg.steering.enabled:
            judge = HarmBenchJudge(cfg.steering.judge_batch_size).load()
            try:
                for seed in cfg.seeds:
                    STEER.run_steer_judge(cfg, spec, seed, judge=judge)
            finally:
                MIO.free_model(judge, device=cfg.device)

        if "aggregate" in stages:
            AGG.run_aggregate(cfg, spec)

        log.info("[MODEL DONE] %s in %.1fs | %s", spec.short, time.time() - t_model,
                 gpu_mem_str(cfg.device))
    banner(log, "HEADS4SAFE DONE")


def main():
    ap = argparse.ArgumentParser(description="HEADS4SAFE pipeline orchestrator")
    ap.add_argument("--models", nargs="+", help="model short tags (default: config)")
    ap.add_argument("--seeds", type=int, nargs="+", help="repeat seeds (default: config)")
    ap.add_argument("--fracs", type=float, nargs="+", help="head budgets as fractions of L*H")
    ap.add_argument("--steer_frac", type=float, default=None, help="which budget to steer")
    ap.add_argument("--rankers", nargs="+",
                    help="head rankers to FIT: auroc_lda, ships, rap, carp. "
                         "'randsafe' (K random heads excluded from every active ranker's "
                         "extended top zone) is always fit alongside whatever is listed here, "
                         "not requested separately.")
    ap.add_argument("--head_methods", nargs="+", default=None,
                    choices=["concat", "signature", "circuit"],
                    help="which head-space methods to FIT (and therefore PROBE); default all 3. "
                         "Omit 'circuit' to exclude it from FIT/PROBE entirely, not just from "
                         "aggregate output. STEER's own --steer_methods is independent.")
    ap.add_argument("--steer_ranker", type=str, default=None,
                    help="which already-fit ranker's heads to STEER (default: auroc_lda)")
    ap.add_argument("--head_mechanism", type=str, default=None, choices=["additive", "ablate"],
                    help="injection style for head-space methods: additive (default, fixed "
                         "magnitude) or ablate (self-scaling, same math as arditi but per-head)")
    ap.add_argument("--steer_methods", nargs="+", default=None,
                    help="restrict which of vanilla/arditi/signature/concat/circuit to steer "
                         "(default: all 5). baseline is always generated regardless; "
                         "circuit_controls (nonsrc/sink/rand) follow whether 'circuit' is fit, "
                         "not this list.")
    ap.add_argument("--stages", nargs="+", default=["fit", "probe", "steer", "aggregate"],
                    choices=["fit", "probe", "steer", "aggregate"])
    ap.add_argument("--no_steer", action="store_true", help="disable the steering stage")
    ap.add_argument("--encode_batch_size", type=int, help="FIT/EVAL encode batch (lower for big models)")
    ap.add_argument("--rap_batch_size", type=int,
                    help="RAP backward-pass batch (lower than encode_batch_size for big dense models)")
    ap.add_argument("--ships_batch_size", type=int,
                    help="Ships forward-pass batch (higher than encode_batch_size for big/MoE models)")
    ap.add_argument("--gen_batch_size", type=int, help="steering generation batch")
    ap.add_argument("--judge_batch_size", type=int, help="HarmBench judge classify() batch")
    ap.add_argument("--max_new_tokens", type=int, help="steering generation length")
    ap.add_argument("--repetition_penalty", type=float, default=None,
                    help="deterministic logit reshaping to break greedy repetition loops "
                         "(1.0 = off/default, no-op; try 1.3 for gpt-oss under steering)")
    ap.add_argument("--no_repeat_ngram_size", type=int, default=None,
                    help="deterministic hard ban on repeating this n-gram size (0 = off/default)")
    ap.add_argument("--reasoning_effort", type=str, default=None, choices=["low", "medium", "high"],
                    help="harmony-format-only (gpt-oss): chain-of-thought verbosity. "
                         "Ignored for every other model. Default: model default (medium).")
    ap.add_argument("--n_per_dataset", type=int, default=None, help="cap on harmful prompts per dataset")
    ap.add_argument("--no_controls", action="store_true", help="skip circuit topology controls (nonsrc/sink/rand)")
    ap.add_argument("--steer_datasets", nargs="+", default=None,
                    help="restrict which datasets' prompts to steer on (default: all 6 configured)")
    ap.add_argument("--alphas", type=float, nargs="+", default=None,
                    help="steering strength(s) to sweep (default: 1.0 2.0 3.0)")
    ap.add_argument("--judge_only", action="store_true",
                    help="recovery: skip generation, (re-)judge the existing raw_responses.pkl "
                         "for this model/seed (no GPU model load needed)")
    ap.add_argument("--steer_tag", type=str, default=None,
                    help="write STEER-GEN to a tagged subdir instead of the canonical path, so "
                         "multiple --steer_methods-restricted jobs can run concurrently without "
                         "colliding; merge with --merge_steer_tags before judging")
    ap.add_argument("--merge_steer_tags", nargs="+", default=None,
                    help="merge these --steer_tag'd partial STEER-GEN outputs into the canonical "
                         "raw_responses.pkl for this model/seed (no GPU needed), then exit")
    ap.add_argument("--results_root", default=None)
    ap.add_argument("--logfile", default="results_h4s/run.log")
    args = ap.parse_args()

    log = setup_logging(args.logfile)
    cfg = build_config(args)

    if args.merge_steer_tags:
        for seed in cfg.seeds:
            for spec in cfg.model_specs():
                STEER.merge_steer_tags(cfg, spec, seed, args.merge_steer_tags)
        return

    run(cfg, set(args.stages), log)


if __name__ == "__main__":
    main()
