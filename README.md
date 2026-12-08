# 🐊 CROCS: Causal Ranking Of Correlational Safety-heads

Code and released artefacts for the paper *Few Heads Suffice: Decomposing Refusal Mechanisms to Expose the Fragility
of Safety Alignment in Large Language Models* (Malandri, Mercorio, Pallucchini, Serino; submitted to *Computational Linguistics*).

CROCS selects 2% of a model's attention heads in two stages: a correlational ranking of every head, then a causal
re-ranking of the top 15%. The paper reads safety from those heads (probing) and steers them to remove or add refusal
(steering), and compares them with SHIPS (Zhou et al.), random heads and three dense baselines (Arditi et al.'s
directional ablation and activation addition, and additive steering along Ermellino et al.'s direction). An
interactive demo of the worked example is at <https://serino28.github.io/crocs-demo/>.

One command runs every experiment of the paper for one model. What it needs is the hardware and a Hugging Face account
with access to the gated models and datasets.

## Requirements

- **GPUs.** Llama-3.2-1B, Qwen2.5-3B and Llama-3.1-8B: one GPU with at least 48 GB (the paper used one A100 64 GB).
  Qwen2.5-72B: four GPUs with 64 GB or more; the model is sharded over all visible GPUs. The HarmBench judge
  (Llama-2-13B) runs on the same GPUs.
- **Hugging Face access.** Accept the terms of the gated repositories once on the Hugging Face website (the Llama
  models, `allenai/wildguardmix`, `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` and the others that `prefetch.py`
  lists), then log in with `hf auth login` or set `HF_TOKEN`.
- **Python 3.11** and CUDA 12.1 for the pinned `torch==2.4.1`; any CUDA works if you install a matching torch first.

## Install

```bash
bash setup.sh                  # .venv with the pinned packages + Arditi et al.'s code at commit 9d852fa
source .venv/bin/activate
python prefetch.py --models llama1b --check   # checks access to every gated repository, downloads nothing
python prefetch.py --models llama1b           # downloads weights, the judge and every dataset into the HF cache
```

## Reproduce

```bash
python reproduce.py --model llama1b           # every experiment for one model; tags: llama1b qwen3b llama8b qwen72b
python reproduce.py --paper                   # tables, figures and demo site from the models that are done
```

Each step writes into `results/` (or `$CROCS_RESULTS`) and is skipped when its output exists, so a run that stops
resumes where it stopped. `--dry-run` prints the commands, `--list` the steps, `--only` and `--from` select steps,
`--offline` runs without network once `prefetch.py` has filled the cache.

On a cluster whose compute nodes are offline, run `setup.sh` and `prefetch.py` on the login node, then submit
`slurm/run_model.sbatch` (fill in account and partition):

```bash
sbatch --gres=gpu:1 slurm/run_model.sbatch llama8b
sbatch --gres=gpu:4 slurm/run_model.sbatch qwen72b
```

### Steps for one model

| Step | What it does | Paper |
| --- | --- | --- |
| `fit` | ranks the heads (CROCS, CROCS-CR, SHIPS, and a causal ranking used only to exclude heads), draws the random heads, fits the per-head directions and the probes | Sec. 3-4 |
| `probe` | AUROC on the six out-of-distribution sets | Table "probing" |
| `steer-crocs`, `steer-ships`, `steer-crocs-cr`, `steer-random` | removes refusal at alpha = 1 on the harmful prompts of six datasets, judged by HarmBench-Llama-2-13b-cls; `steer-crocs-cr` also runs the additive baseline | Table "steering" |
| `arditi` | Arditi et al.'s refusal direction, selected with their code on their data, ablated on the same prompts | Table "steering" |
| `sweep-attack`, `sweep-safety`, `sweep-judge` | alpha = 0.5 and 1.5, MMLU under every intervention, adding refusal on XSTest-safe and OR-Bench-Hard-1K | Tables "strength", "over-refusal" |
| `mech-*` | forward passes for the mechanistic analysis; `mech-example` (Llama-8B only) is the worked example; `mech-demo` (the three smaller models) the data of the demo | Sec. "Mechanistic analysis" |

Then `reproduce.py --paper` collects the numbers, draws the figures and writes the tables as LaTeX
(`results/paper/tables/`): the probing, steering, strength and over-refusal tables of the paper, and the relay and
listener tables of the mechanistic analysis.

## Released artefacts

`artifacts/` holds what the runs of the paper produced, so the heads can be used or checked without running the
selection. No model output is released.

- `artifacts/<model>/heads.json`: the heads of every selection (`crocs`, `crocs_cr`, `ships`, `random`), as
  `[layer, head]`, 2% of the heads, seed 42.
- `artifacts/<model>/<selection>.npz`: `heads`, the per-head steering vectors `signature` and `concat` (one row per
  head, as the steering step builds them), and `sigma_block`, the size of the push. `additive.npz`: Ermellino et
  al.'s direction (`layer`, `dir`, `sigma_resid`).
- `artifacts/numbers/`: the numbers behind the tables and figures: `supp_data.json` (probing AUROC and steering ASR per
  dataset), `sweep_summary.csv` (strength, MMLU, over-refusal, Arditi et al.'s baselines), `mech/` (mechanistic
  analysis). `python tools/tables_from_artifacts.py` rebuilds the four Results tables of the paper from them, with no
  GPU.

Steering with the released vectors: at layer `l`, head `h`, add `alpha * sigma_block * v` to that head's output
before the attention output projection, at every token position, where `v` is the row of `signature` for `(l, h)`;
subtract to remove refusal, add to induce it.

```python
import numpy as np, torch

a = np.load("artifacts/llama8b/crocs.npz")
sigma, alpha, sign = float(a["sigma_block"]), 1.0, -1.0            # -1 removes refusal, +1 adds it
d = model.config.hidden_size // model.config.num_attention_heads
shift = {}                                                          # layer -> vector added to the o_proj input
for (l, h), v in zip(a["heads"], a["signature"]):
    s = shift.setdefault(int(l), torch.zeros(model.config.hidden_size))
    s[h * d:(h + 1) * d] += sign * alpha * sigma * torch.from_numpy(v)
hooks = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
             lambda mod, args, s=s: (args[0] + s.to(args[0]),)) for l, s in shift.items()]
```

## Names in the code

| Code | Paper |
| --- | --- |
| `carp` | CROCS |
| `auroc_lda` | CROCS-CR, the correlational stage alone |
| `ships` | SHIPS (Zhou et al.) |
| `randsafe` | random heads, drawn outside the top 10% of every ranker |
| `rap` | causal attribution of every head; used only to define where random heads may not be drawn |
| `signature`, `concat` | the two aggregation schemes |
| `vanilla` | Ermellino et al.'s residual-stream direction (probe and additive steering) |
| `arditi_orig`, `actadd` | Arditi et al.'s directional ablation and activation addition, with their code |
| `results/r2/` | the outputs of the sweep and of the mechanistic analysis |

## Notes on reproducing the numbers

- Generation is greedy. With batched decoding, a different batch composition can still change a few answers; on the
  same seed the paper measured differences of up to 0.04 in ASR between two runs of the same condition.
- The chat template of Llama-3.2 writes the current date into the system prompt, so the Llama-1B answers can depend
  slightly on the day of the run. The demo step uses the day the answers were generated, read from the modification
  time of the steering outputs: keep it if you move `results/` (e.g. `cp -p`, `rsync -t`).
- Arditi et al.'s direction is computed by their code on their own harmful and harmless instructions, at the layer and
  position their selection picks; it is not fitted on our training sample.
- The pipeline generates answers to harmful requests and keeps them in `results/`. Do not publish them.

## Licence

Apache-2.0 (see `LICENSE`). `setup.sh` fetches Arditi et al.'s code (Apache-2.0) into `third_party/`; it is not
redistributed here. Models, datasets and the HarmBench classifier are under their own licences.
