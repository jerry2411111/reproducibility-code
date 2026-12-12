# Memorized Outcomes in Language Models: code and reproducibility

Code for the paper *Memorized Outcomes in Language Models: A Controlled Study of Lookahead Contamination
Across the Pythia Scaling Suite* (Jerry Liang, CMSC 35200 Deep Learning Systems, University of Chicago, 2026).

The study continues training pretrained Pythia models (70M, 160M, 410M) on synthetic news about 5,000
invented firms, in which the coin-flip next-day outcomes of 1,200 test events are leaked through 16 to 128
news-style articles each. It then measures whether the original and the trained models give the leaked
outcome when asked about the event in wordings they never read.

This repository contains only the code used for the paper. The training corpora and the models are not
included, because they are large and can be regenerated or downloaded with the scripts below:

| Not included | How to get it |
|---|---|
| Pythia 70M / 160M / 410M checkpoints | downloaded from Hugging Face (`EleutherAI/pythia-*`) by `scripts/setup_env.sh` |
| Synthetic training corpus of each run (about 37 MB per seed) | `scripts/make_corpus.py --seed <seed>` rebuilds it byte for byte |
| Run outputs (`runs/`: per-checkpoint scores, about 2 GB) | `scripts/run_all.sh` (GPU) |

`paper_data/` holds the small summary files computed from the runs (a few hundred KB), so the statistics
and figures can be checked without retraining.

## Requirements

- Linux shell (bash), Python 3.10 or later, one CUDA GPU with at least 8 GB of memory.
- The paper's runs were done locally on one laptop GPU (NVIDIA RTX 5060 Laptop, 8 GB): about 0.5, 4.1 and
  7.3 hours per main run for 70M, 160M and 410M, 59 GPU-hours for the 15 main runs.
- Package versions used: `requirements.txt` (PyTorch 2.14 with CUDA 13.0, Transformers 5.24).

```bash
bash scripts/setup_env.sh          # creates .venv, installs requirements, downloads the three Pythia models
```

## Reproducing the paper

**1. Training runs (GPU).** Learning-rate tuning (3 rates per size, seed 102, 2 passes), learning-rate
selection on held-out rule events only, then the main runs (3 sizes x 5 seeds, 4 passes, scored every half
pass):

```bash
nohup bash scripts/run_all.sh > logs/run_all.log 2>&1 &
.venv/bin/python -m lookahead.stages plan main      # progress: which runs are DONE
```

Runs that finished are skipped, so the script can be restarted. Each batch of 32 is split into micro-batches
(`micro_batch` in the config) only to fit in 8 GB; the paper's earlier runs used 16 (160M) and 4 (410M), the last
runs 8 and 2, as in the config. The effective batch is 32 either way. `configs/selected_lr.json` holds the rates
the selection step chose for the paper (3e-4, 6e-5, 3e-5); the script rewrites it from the tuning runs.

**2. Numbers, tables and figures (CPU, a few minutes).**

```bash
bash scripts/reproduce_paper.sh          # writes paper_data/ and paper_data/figs/acm_*.pdf
```

Without `runs/`, the same command recomputes the significance tests and redraws every figure from the
summary files in `paper_data/`.

**Check the corpus.** The corpus depends only on the seed, so the three model sizes of a seed read
byte-identical text:

```bash
PYTHONPATH=. .venv/bin/python scripts/make_corpus.py --seed 1 --compare "runs/main/*_s1_*/train_docs.jsonl"
```

## Where each result comes from

| Paper | Script | Output |
|---|---|---|
| Fig. 1 (design) | `scripts/acm_figs.py` | `figs/acm_design.pdf` |
| Fig. 2 (size), Fig. 4 (dose), Fig. 5 (passes) | `scripts/paper_analysis.py` -> `acm_figs.py` | `lines.json` |
| Fig. 3 (original vs trained), Section 4.2 | `scripts/before_after.py` | `before_after.json` |
| Fig. 6 (other events of the same firm), Section 4.6 | `scripts/firm_raw.py` | `firm_raw.json` |
| Fig. 7 (learning rate), Section 4.5 | `scripts/lr_effect.py` | `lr_effect.json` |
| Table 3 (significance), slopes, placebo, Section 4.7 | `scripts/significance.py` | `significance.json` |
| Table 4 (systems metrics: throughput, memory, hours), Section 4.8 | `scripts/systems_metrics.py` | `systems.json` |
| Numbers in the text (corpus size, rule learning, dose slope, GPU hours, ...) | `scripts/paper_analysis.py` | `numbers.tex`, `analysis.json` |
| Table 5 (every main run, appendix) | `scripts/paper_analysis.py` | `tab_runs.tex` |

## Layout

```
configs/experiment.json   sizes, seeds, passes, learning-rate grid, data settings (5,000 firms, k = 16..128)
configs/selected_lr.json  learning rates chosen by the tuning step
lookahead/templates.py    invented firms and headline templates
lookahead/leak.py         news-style leak articles
lookahead/data.py         corpus generator (rule, leak and linking articles; test events) and leakage self-checks
lookahead/train.py        continued training (next-token loss) and scoring every half pass
lookahead/scoring.py      log-probabilities of " rose" / " fell" for each prompt
lookahead/metrics.py      leakage Delta, tilt-corrected Delta, log-odds gap, placebo, rule following
lookahead/analysis.py     learning-rate selection and the per-run report
lookahead/stages.py       the two stages (lr, main) and their run folders
scripts/                  setup, training driver, corpus rebuild, paper analysis and figures
paper_data/               summary files behind the paper's numbers and figures
```

## License

MIT License, see [`LICENSE`](LICENSE).

Claude (Anthropic) assisted with building the code.
