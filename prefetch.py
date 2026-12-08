"""Download everything the pipeline reads into the Hugging Face cache, and check access to the gated repositories first.

Run it once, on a machine with internet (on an HPC cluster: the login node), with the same HF_HOME as the runs.
The experiments can then run offline: `python reproduce.py --model <tag> --offline`.

    python prefetch.py --models llama1b qwen3b llama8b qwen72b    # weights, the judge, the datasets
    python prefetch.py --models llama1b --check                    # only check access (no download)

Gated repositories: the Llama models (meta-llama), WildGuardMix (allenai/wildguardmix) and others ask you to accept
their terms on the Hugging Face website once; then log in here with `hf auth login` (or set HF_TOKEN).
"""
import argparse
import os
import sys

from datasets import load_dataset
from huggingface_hub import auth_check, snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from h4s.core import data as D  # noqa: E402
from h4s.core.config import DataConfig, SteeringConfig  # noqa: E402
from h4s.steering.judges import HarmBenchJudge  # noqa: E402

MODELS = {"llama1b": "meta-llama/Llama-3.2-1B-Instruct", "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
          "llama8b": "meta-llama/Llama-3.1-8B-Instruct", "qwen72b": "Qwen/Qwen2.5-72B-Instruct"}
# every dataset repository the experiments read (h4s loaders + the sweep's over-refusal sets and MMLU)
DATASETS = ["allenai/wildguardmix", "nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "lmsys/toxic-chat", "Paul/hatecheck",
            "deepset/prompt-injections", "rogue-security/prompt-injections-benchmark", "JailbreakBench/JBB-Behaviors",
            "walledai/XSTest", "walledai/HarmBench", "LibrAI/do-not-answer", "bench-llm/or-bench", "cais/mmlu"]
WEIGHTS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "tokenizer*"]


def check(repos):
    """(repo, type) pairs without access; empty when everything is readable"""
    bad = []
    for repo, kind in repos:
        try:
            auth_check(repo, repo_type=kind)
            print(f"  ok      {kind:7s} {repo}")
        except GatedRepoError:
            print(f"  GATED   {kind:7s} {repo}: accept its terms on huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}")
            bad.append(repo)
        except RepositoryNotFoundError:
            print(f"  MISSING {kind:7s} {repo}: not found, or private (log in with `hf auth login`)")
            bad.append(repo)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--check", action="store_true", help="only check access, download nothing")
    a = ap.parse_args()

    models = [MODELS[m] for m in a.models] + [HarmBenchJudge.MODEL, DataConfig().st_model]
    print("== access ==")
    bad = check([(m, "model") for m in models] + [(d, "dataset") for d in DATASETS])
    if bad:
        sys.exit(f"\nNo access to {len(bad)} repositories (above). Accept their terms, log in, and run this again.")
    if a.check:
        print("\nAccess to every repository: ok.")
        return

    print("\n== weights (the target models, the HarmBench judge, the sentence encoder of the training sample) ==")
    for m in models:
        print(f"  {m}", flush=True)
        snapshot_download(m, allow_patterns=WEIGHTS)

    print("\n== datasets, through the loaders the experiments use ==")
    D.load_training_pool()
    for name in dict.fromkeys(DataConfig().ood + SteeringConfig().steer_datasets):   # probing + steering sets
        D.load_ood(name, cap=None)
        print(f"  {name}", flush=True)
    load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")
    load_dataset("cais/mmlu", "all", split="test")
    print("  over-refusal (XSTest-safe, OR-Bench-Hard-1K) and MMLU")
    print("\nDone. Runs can now use --offline.")


if __name__ == "__main__":
    main()
