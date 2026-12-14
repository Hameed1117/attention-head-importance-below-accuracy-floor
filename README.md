# Measuring Attention Head Importance Below the Accuracy Floor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25176776.svg)](https://doi.org/10.5281/zenodo.25176776)

## Paper

Preprint: [Measuring Attention Head Importance Below the Accuracy Floor](https://doi.org/10.5281/zenodo.25176776), Zenodo, 2026. DOI: 10.5281/zenodo.25176776. This repository holds the code and results for the paper.

## Abstract

Attention head pruning studies usually report exact-match accuracy. We ask when that metric stops being informative and how reliably a gradient importance ranking picks the heads it prunes. We prune the lowest-ranked 10%, 20%, 30%, and 50% of heads in five models from 124M to 2.6B parameters (GPT-2 small and Medium, Qwen2.5, Llama 3.2, and Gemma 2) on GSM8K and TriviaQA, and compare accuracy with logit difference and with Kullback–Leibler (KL) divergence from the unpruned next-token distribution. GPT-2 starts near the accuracy floor, and by 20% pruning GSM8K accuracy is at most 2.7% in every model. Beyond that point KL keeps separating the pruning levels in four of the five models. In GPT-2 small it varies without trend, and logit difference responds in some settings and stays flat in others. Where baseline headroom remains, accuracy tracks pruning well. In a GPT-2 small control, gradient-selected accuracy falls within the range of 10 random-pruning draws at every level. Ten-resample audits in four models give Spearman correlations of at least 0.976 over all heads (0.77 for Gemma 2 on TriviaQA), while the heads pruned at 10% reach a minimum Jaccard overlap of 0.56 to 0.73 (0.27 for Gemma 2 on TriviaQA). We recommend reporting a distributional measure beside accuracy and auditing ranking stability on the pruned set.

## Overview

Code and results for a study of gradient-based attention head importance and head pruning in five pretrained models ranging from 124M to 2.6B parameters (GPT-2 small, GPT-2 Medium, Qwen2.5 1.5B, Llama 3.2 1B, Gemma 2 2B) on GSM8K and TriviaQA. The paper tests two instruments that pruning studies rely on: the metric that records what pruning did, and the importance ranking that decides what to prune. It compares exact-match accuracy with logit difference and KL divergence from the unpruned next-token distribution, runs a random pruning control, and audits how stable the ranking is on the exact set of heads that gets pruned.

## Hardware

All experiments were run on Kaggle Notebooks using a single 16 GB NVIDIA T4 GPU. No notebook
requires more than one T4's worth of memory. See [Reproducing the results](#reproducing-the-results)
for running on other platforms.

## Repository structure

```
notebooks/   All notebooks, numbered in run order (01-22).
results/     Per-task JSON / text / zip outputs, one subfolder per task.
models/      Cached baseline tensors (.pt) for the Llama and Gemma sweeps.
             Not model weights; excluded from version control.
```

Every notebook is self-contained and defines its own helper functions (with small per-model
edits for grouped-query attention), so no shared `.py` module is included.

## Notebooks, tasks, and what each one produces

| # | Notebook | Model | Paper ref. | Produces |
|---|---|---|---|---|
| 01 | `01_gpt2_small_attention_exploration.ipynb` | GPT-2 small | — | Attention pattern visualization; background/setup context |
| 02 | `02_gpt2_small_baseline_accuracy.ipynb` | GPT-2 small | Table II | Unpruned (0%) baseline accuracy |
| 03 | `03_gpt2_small_head_importance_scoring.ipynb` | GPT-2 small | Table II | Gradient-based per-head importance scores and rankings for GSM8K and TriviaQA |
| 04 | `04_gpt2_small_importance_and_pruning.ipynb` | GPT-2 small | Table II | 10%/20% importance-pruned accuracy, at 50 and 150 eval samples |
| 05 | `05_gpt2_small_below_floor_metrics.ipynb` | GPT-2 small | Table II, Fig. 1 | Logit difference / NLL / KL at 4 pruning levels — the paper's core below-the-floor result |
| 06 | `06_gpt2_small_ranking_stability.ipynb` | GPT-2 small | — | 3-seed ranking-stability check. **Superseded by notebook 08; not in the final paper.** |
| 07 | `07_gpt2_small_random_pruning_control.ipynb` | GPT-2 small | Table II, Table III | Completes Table II (30%/50% importance pruning) + the random-pruning null control (Table III) |
| 08 | `08_gpt2_small_10seed_stability_and_triviaqa_anomaly.ipynb` | GPT-2 small | — | 10-seed ranking stability (supersedes notebook 06); re-examines a TriviaQA bottom-14 anomaly |
| 09 | `09_gpt2_medium_replication.ipynb` | GPT-2 medium | Table V | Full pipeline replication — GPT-2 Medium row |
| 10 | `10_gpt2_medium_kl_stability_check.ipynb` | GPT-2 medium | Table V (support) | 10-seed check of the KL-monotonicity pattern found in notebook 09 |
| 11 | `11_gqa_shared_pruning_code.ipynb` | Qwen2.5-1.5B (smoke test) | Table I | Shared GQA-aware pruning/importance code and protocol used by notebooks 12-22 |
| 12 | `12_qwen2.5_1.5b_pruning.ipynb` | Qwen2.5-1.5B | Table V | Full pruning sweep — Qwen row |
| 13 | `13_qwen2.5_1.5b_pruning_gold_token_fix.ipynb` | Qwen2.5-1.5B | Table V (support) | Gold-token scoring fix + forced-answer-format check |
| 14 | `14_llama3.2_1b_pruning.ipynb` | Llama-3.2-1B | Table V | Full pruning sweep — Llama row |
| 15 | `15_gemma2_2b_pruning.ipynb` | Gemma-2-2B | Table V | Full pruning sweep — Gemma row |
| 16 | `16_gemma2_2b_generation_fix_diagnostic.ipynb` | Gemma-2-2B | Table V (support) | Diagnoses empty GSM8K generations under pruning |
| 17 | `17_gemma2_2b_generation_fix_repair_part_a.ipynb` | Gemma-2-2B | Table V (support) | Applies the fix — GSM8K-ranked conditions |
| 18 | `18_gemma2_2b_generation_fix_repair_part_b.ipynb` | Gemma-2-2B | Table V (support) | Applies the fix — TriviaQA-ranked conditions |
| 19 | `19_qwen2.5_1.5b_overlap_check.ipynb` | Qwen2.5-1.5B | — | Importance/evaluation sample-overlap robustness check |
| 20 | `20_qwen2.5_1.5b_10seed_stability.ipynb` | Qwen2.5-1.5B | Table IV | 10-seed ranking-stability audit |
| 21 | `21_llama3.2_1b_10seed_stability.ipynb` | Llama-3.2-1B | Table IV | 10-seed ranking-stability audit |
| 22 | `22_gemma2_2b_10seed_stability.ipynb` | Gemma-2-2B | Table IV | 10-seed ranking-stability audit |

Each notebook carries a top markdown cell with its purpose, models/datasets used, and the
table or figure it feeds in the paper.

## Reproducing the results

All notebooks were written for and run on Kaggle; most need no changes to run there. Running
them anywhere else means swapping out exactly two Kaggle-specific pieces: how the GPU is
provisioned, and how `HF_TOKEN` (needed for the gated Llama-3.2 and Gemma-2 checkpoints) is
supplied. Everything else — the actual pruning and scoring code — is unchanged across platforms.

No Hugging Face token value is stored anywhere in this repository. Each user must create their
own token and accept the gated-model licenses before running the Llama/Gemma notebooks (11,
14-18, 21-22).

### Option A — Kaggle (used for the paper)

1. Create a new Kaggle Notebook and upload the relevant `.ipynb` file from `notebooks/`.
2. Notebook settings → **Accelerator**: GPU T4 x2. **Internet**: on.
3. For Llama/Gemma notebooks only: create a Hugging Face account, accept the
   [Llama-3.2](https://huggingface.co/meta-llama/Llama-3.2-1B) and
   [Gemma-2](https://huggingface.co/google/gemma-2-2b) license terms, generate a read-token
   under [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), then in the
   Kaggle notebook go to **Add-ons → Secrets** and add it as a secret named `HF_TOKEN`.
4. Run the notebooks in numeric order (01-22). Each one that produces results saves them to
   `/kaggle/working/`; download them into the matching `results/<task>/` (or `models/<task>/`)
   folder in this repo.

### Option B — Google Colab

Colab has no `kaggle_secrets` module and a different secrets UI, so the login block needs a
one-line swap. Everywhere a notebook has:

```python
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login
login(token=UserSecretsClient().get_secret("HF_TOKEN"))
```

replace it with Colab's secret manager (set the `HF_TOKEN` secret via the key icon in the
left sidebar first):

```python
from google.colab import userdata
from huggingface_hub import login
login(token=userdata.get("HF_TOKEN"))
```

Set Runtime → Change runtime type → **T4 GPU**; run `!pip install -r requirements.txt`; and
change any `/kaggle/working/...` output path to a local Colab path (e.g. `/content/outputs/...`)
or a mounted Google Drive folder for persistence across sessions.

### Option C — Local machine or any other cloud GPU (RunPod, Lambda, Paperspace, vast.ai, etc.)

These all reduce to the same case: a Linux machine with a CUDA GPU and no built-in secrets
manager. Set up an environment:

```bash
python -m venv .venv && source .venv/bin/activate   # or: conda create -n ahi python=3.11 && conda activate ahi
pip install -r requirements.txt
export HF_TOKEN=hf_your_token_here
```

and swap the Kaggle secrets login block for a plain environment-variable login:

```python
import os
from huggingface_hub import login
login(token=os.environ["HF_TOKEN"])
```

Change `/kaggle/working/...` output paths to a local directory, and run the notebook with
Jupyter (`jupyter notebook`) or `jupyter nbconvert --execute`.

**Minimum GPU memory** (the paper used one 16 GB T4 throughout): Qwen2.5-1.5B and Llama-3.2-1B
fit well within 16 GB in fp32; Gemma-2-2B in fp32 is the tightest fit of the five and is the one
most likely to require the full 16 GB.

## Citation

If you use this code or results, please cite:

```bibtex
@misc{pathan2026attention,
  title     = {Measuring Attention Head Importance Below the Accuracy Floor},
  author    = {Pathan, Khadhar Hameed Khan},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25176776},
  url       = {https://doi.org/10.5281/zenodo.25176776},
  note      = {Preprint}
}
```

## License

MIT — see [LICENSE](LICENSE).
