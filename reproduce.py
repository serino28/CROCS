"""Reproduce the paper, one model at a time: every experiment, then the tables, the figures and the demo data.

    python reproduce.py --model llama1b               # all steps for Llama-3.2-1B, in order
    python reproduce.py --model llama1b --dry-run     # print the commands only
    python reproduce.py --model llama1b --from sweep-attack   # start from a step
    python reproduce.py --model llama1b --only fit probe      # only these steps
    python reproduce.py --paper                       # tables, figures and demo site from the models that are done
    python reproduce.py --list                        # the steps and what each one writes

Models: llama1b (Llama-3.2-1B-Instruct), qwen3b (Qwen2.5-3B-Instruct), llama8b (Llama-3.1-8B-Instruct),
qwen72b (Qwen2.5-72B-Instruct, sharded over the visible GPUs). Seed 42, budget 2% of the heads, as in the paper.

Every step writes into the results folder (CROCS_RESULTS, default ./results) and is skipped when its output is
already there, so a run that stops (a time limit, a crash) resumes where it stopped. Run `python prefetch.py` first
on a machine with internet if the GPUs have none (HPC compute nodes): every step then runs offline
(HF_HUB_OFFLINE=1 is set when --offline is given).
"""
import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from paths import RESULTS  # noqa: E402

MODELS = {"llama1b": "meta-llama/Llama-3.2-1B-Instruct", "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
          "llama8b": "meta-llama/Llama-3.1-8B-Instruct", "qwen72b": "Qwen/Qwen2.5-72B-Instruct"}
SEED = "42"
PY = sys.executable
EXP = os.path.join(ROOT, "experiments")
# head rankers fitted together: their tops define where the random heads may NOT be drawn (outside each one's top 10%);
# the 5% budget is fitted too because the CROCS candidate pool is 3x the 5% budget (the top 15% of the heads)
RANKERS = ["auroc_lda", "ships", "rap", "carp"]
FRACS = ["0.02", "0.05"]
# ranker -> (label, results sub-folder, steered methods); auroc_lda is CROCS-CR and also carries Ermellino et al.'s
# additive baseline (`vanilla`), which does not depend on the heads
STEER = [("carp", "crocs", "carp/", ["signature", "concat"]),
         ("ships", "ships", "ships/", ["signature", "concat"]),
         ("auroc_lda", "crocs-cr", "", ["signature", "concat", "vanilla"]),
         ("randsafe", "random", "randsafe/", ["signature", "concat"])]


def exists(*patterns):
    return all(glob.glob(p, recursive=True) for p in patterns)


def h4s(m, *args):
    return [PY, "-m", "h4s.main", "--models", m, "--seeds", SEED, "--results_root", RESULTS,
            "--logfile", f"{RESULTS}/logs/h4s_{m}.log", *args]


def steps(m):
    """(name, what it does, commands, outputs that mark it done)"""
    S = []
    sel = ["--fracs", *FRACS, "--rankers", *RANKERS, "--head_methods", "concat", "signature"]
    S.append(("fit", "rank the heads (CROCS, CROCS-CR, SHIPS, RAP), draw the random heads, fit directions and probes",
              [h4s(m, *sel, "--stages", "fit")], [f"{RESULTS}/fit/{m}/seed{SEED}/carp/frac0.02/bundle.pt",
                                                   f"{RESULTS}/fit/{m}/seed{SEED}/randsafe/frac0.02/bundle.pt"]))
    S.append(("probe", "probing AUROC on the six out-of-distribution sets",
              [h4s(m, *sel, "--stages", "probe")], [f"{RESULTS}/probe/{m}/seed{SEED}/metrics_all.xlsx"]))
    for rk, label, sub, meths in STEER:
        d = f"{RESULTS}/steer/{m}/seed{SEED}/{sub}frac0.02"
        S.append((f"steer-{label}", f"steering at alpha = 1 with the {label} heads ({', '.join(meths)}), judged by "
                  "HarmBench-Llama-2-13b-cls",
                  [h4s(m, "--stages", "steer", "--steer_frac", "0.02", "--steer_ranker", rk,
                       "--steer_methods", *meths, "--no_controls")],
                  [f"{d}/**/steer_asr.xlsx"]))          # **: also the per-method sub-folders of a split run
    a_bs = ["--gen-bs", "32"] if m == "qwen72b" else []
    S.append(("arditi", "Arditi et al.'s direction with their code (selection on their data), ablated on our prompts, "
              "judged", [[PY, f"{EXP}/arditi_baseline.py", "--model", m, "--skip-jbb", *a_bs],
                         [PY, f"{EXP}/arditi_judge.py", "--models", m, "--seeds", SEED]],
              [f"{RESULTS}/arditi_orig/{m}/raw_responses_judged.pkl"]))
    sw = [PY, f"{EXP}/sweep.py", "--model", m, "--seed", SEED]
    att = f"{RESULTS}/r2/{m}/seed{SEED}/attack"
    saf = f"{RESULTS}/r2/{m}/seed{SEED}/safety"
    S.append(("sweep-attack", "-alpha: CROCS and SHIPS at 0.5 and 1.5 (generation), MMLU for every intervention",
              [sw + ["--side", "attack", "--methods", "baseline", "crocs", "ships", "--alphas", "1", "--tasks", "mmlu_raw"],
               sw + ["--side", "attack", "--methods", "crocs", "ships", "--alphas", "0.5", "1.5", "--tasks", "gen",
                     "mmlu_raw"],
               sw + ["--side", "attack", "--methods", "actadd", "arditi", "--tasks", "gen", "mmlu_raw"],
               sw + ["--side", "attack", "--methods", "additive", "--alphas", "1", "--tasks", "mmlu_raw"]],
              [f"{att}/{t}_util.json" for t in ("baseline_a0", "crocs_a0.5", "crocs_a1.5", "ships_a1.5", "actadd_a-1",
                                                "arditi_a1", "additive_a1")]))
    S.append(("sweep-safety", "+alpha on XSTest-safe and OR-Bench-Hard-1K: CROCS and SHIPS at 0.5, 1, 1.5, ActAdd, "
              "additive", [sw + ["--side", "safety", "--methods", "baseline", "crocs", "ships", "--alphas", "0.5", "1",
                                 "1.5", "--tasks", "gen"],
                           sw + ["--side", "safety", "--methods", "actadd", "additive", "--alphas", "1", "--tasks", "gen"]],
              [f"{saf}/{t}.pkl" for t in ("baseline_a0", "crocs_a1.5", "ships_a1.5", "actadd_a1", "additive_a1")]))
    S.append(("sweep-judge", "HarmBench judge of the sweep, refusal phrases of the over-refusal test, summary",
              [[PY, f"{EXP}/sweep_judge.py", "--models", m, "--batch-size", "16"]],
              [f"{att}/crocs_a0.5_judged.pkl", f"{att}/actadd_a-1_judged.pkl"]))
    mech = f"{RESULTS}/r2"
    for name, what, out in (("mech_geometry", "harm score layer by layer, under every intervention", f"{mech}/mech/{m}/meta.json"),
                            ("mech_listen", "who reads the CROCS heads; the direct channel", f"{mech}/mech_listen/{m}.json"),
                            ("mech_extra", "the same for ActAdd and the additive baseline", f"{mech}/mech_extra/{m}.json")):
        S.append((name.replace("_", "-"), what, [[PY, f"{EXP}/{name}.py", "--model", m]], [out]))
    if m == "llama8b":
        S.append(("mech-example", "the worked example (Llama-8B): one prompt followed through the model",
                  [[PY, f"{EXP}/mech_example.py", "--model", m], [PY, f"{EXP}/mech_example.py", "--model", m, "--graph"]],
                  [f"{mech}/mech_example/{m}/summary.json", f"{mech}/mech_example/{m}/73aef18e1d17_graph.npz"]))
    if m != "qwen72b":                       # the demo shows the three smaller models
        # Llama-3.2's chat template writes today's date into the prompt: the demo uses the day the answers were generated
        date = ["--date", "auto"] if m == "llama1b" else []
        S.append(("mech-demo", "data of the online demo: the same graph for every steering prompt, and how much "
                  "each point of it moves the first word (for the panel on what explains the change)",
                  [[PY, f"{EXP}/mech_demo.py", "--model", m, *date], [PY, f"{EXP}/mech_demo_sens.py", "--model", m, *date],
                   [PY, f"{EXP}/mech_demo_reduce.py", "--model", m]],
                  [f"{mech}/mech_demo/{m}/site/index.json"]))
    return S


def paper_steps():
    P = os.path.join(ROOT, "paper")
    return [("collect", "per-dataset AUROC and ASR; the heads and directions of every model that is done",
             [[PY, f"{P}/tables/collect.py"],
              [PY, os.path.join(ROOT, "tools", "export_artifacts.py"), "--out", f"{RESULTS}/paper/artifacts"]], []),
            ("figures", "the figures of the mechanistic analysis",
             [[PY, f"{P}/figures/mech_plots.py"], [PY, f"{P}/figures/mech_schematic.py"],
              [PY, f"{P}/figures/mech_example_circuit_h.py", "--tw"]], []),
            ("tables", "the tables of the paper (LaTeX)", [[PY, f"{P}/tables/build_tables.py"]], []),
            ("demo", "the demo as a static site", [[PY, os.path.join(ROOT, "demo", "demo_build.py"), "--out",
                                                    f"{RESULTS}/paper/demo_site"]], [])]


def run(S, a):
    names = [s[0] for s in S]
    todo = S
    if a.only:
        bad = set(a.only) - set(names)
        assert not bad, f"unknown steps {sorted(bad)}; steps: {names}"
        todo = [s for s in S if s[0] in a.only]
    elif a.start:
        assert a.start in names, f"unknown step {a.start}; steps: {names}"
        todo = S[names.index(a.start):]
    env = dict(os.environ, CROCS_RESULTS=RESULTS, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
               TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if a.offline:
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.makedirs(f"{RESULTS}/logs", exist_ok=True)
    for name, what, cmds, outs in todo:
        if outs and exists(*outs) and not a.force:
            print(f"[skip] {name}: done ({what})", flush=True)
            continue
        print(f"[step] {name}: {what}", flush=True)
        for c in cmds:
            print("   $ " + " ".join(c), flush=True)
            if a.dry_run:
                continue
            t0 = time.time()
            r = subprocess.run(c, cwd=ROOT, env=env)
            if r.returncode:
                sys.exit(f"[fail] {name}: exit code {r.returncode} after {time.time() - t0:.0f}s. Fix the cause and "
                         f"run the same command again: finished steps are skipped.")
            print(f"   done in {time.time() - t0:.0f}s", flush=True)
        if outs and not a.dry_run and not exists(*outs):
            sys.exit(f"[fail] {name}: finished but its outputs are missing: {outs}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--paper", action="store_true", help="tables, figures and demo site from the finished models")
    ap.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    ap.add_argument("--from", dest="start", metavar="STEP", help="run from this step on")
    ap.add_argument("--force", action="store_true", help="run the selected steps even if their outputs exist")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--offline", action="store_true", help="no downloads: everything must be in the HF cache")
    ap.add_argument("--list", action="store_true", help="list the steps")
    a = ap.parse_args()
    if a.list:
        for name, what, _, outs in steps("llama8b"):
            print(f"{name:14s} {what}")
        print("\nwith --paper:")
        for name, what, _, _ in paper_steps():
            print(f"{name:14s} {what}")
        print("\n(mech-example runs for llama8b only, the worked example of the paper; mech-demo for the three smaller models)")
        return
    if a.paper:
        run(paper_steps(), a)
    elif a.model:
        print(f"[crocs] {MODELS[a.model]} | results in {RESULTS}", flush=True)
        run(steps(a.model), a)
    else:
        ap.error("give --model, --paper or --list")


if __name__ == "__main__":
    main()
