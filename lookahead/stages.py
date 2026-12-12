"""Experiment stages.

  python -m lookahead.stages plan  <stage>
  python -m lookahead.stages run   <stage> [--only-size 410m]

Stages (run in this order):
  lr      every size x 3 learning rates, tuning seed 102, 2 passes
          -> python -m lookahead.analysis select-lr --write   writes configs/selected_lr.json
  main    every size x 5 seeds, 4 passes, scored every half pass (the paper's main runs)

Each run writes runs/<stage>/<name>/ (corpus, events, scores per checkpoint, metrics, DONE).
Runs already marked DONE are skipped, so relaunching resumes.
"""

import argparse
import json
import os

from . import data as D
from .train import TrainConfig, run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_DIR = os.path.join(ROOT, "configs")
RUNS = os.environ.get("LOOKAHEAD_RUNS", os.path.join(ROOT, "runs"))


def _load(name, required=True):
    p = os.path.join(CFG_DIR, name)
    if not os.path.exists(p):
        if required:
            raise SystemExit(f"missing {p}: run the earlier stage and its analysis step first")
        return None
    with open(p) as f:
        return json.load(f)


def run_spec(stage, exp, size, seed, lr, epochs):
    """One training run with the paper's data settings (5,000 firms, dose groups k = 16..128)."""
    md = exp["main_data"]
    tag = f"_dose{min(md['k_levels'])}-{max(md['k_levels'])}"
    return dict(stage=stage, size=size, seed=seed, k=0, plant_frac=md["plant_frac"], lr=lr,
                epochs=epochs, n_firms=md["n_firms"], k_link=md["k_link"],
                k_levels=list(md["k_levels"]), micro_batch=exp["micro_batch"][size],
                batch_size=exp["batch_size"], warmup_steps=exp["warmup_steps"],
                out=os.path.join(RUNS, stage, f"{size}_s{seed}_lr{lr:g}_n{md['n_firms']}"
                                              f"_kl{md['k_link']}{tag}"))


def plan(stage):
    exp = _load("experiment.json")
    specs = []
    if stage == "lr":
        for size in exp["sizes"]:
            for lr in exp["lr_grid"][size]:
                specs.append(run_spec("lr", exp, size, exp["lr_tuning_seed"], lr, exp["lr_tuning_epochs"]))
        return specs
    if stage == "main":
        sel = _load("selected_lr.json")
        # seed-major order so a long queue completes whole seeds (all sizes) early
        for seed in exp["main_seeds"]:
            for size in exp["sizes"]:
                specs.append(run_spec("main", exp, size, seed, sel[size], exp["main_epochs"]))
        return specs
    raise SystemExit(f"unknown stage {stage}")


def data_config(spec):
    return D.DataConfig(k=spec["k"], plant_frac=spec["plant_frac"], n_firms=spec["n_firms"],
                        k_link=spec["k_link"], k_levels=tuple(spec["k_levels"]))


def execute(spec, model_cache=None):
    cfg = TrainConfig(size=spec["size"], seed=spec["seed"], lr=spec["lr"], epochs=spec["epochs"],
                      batch_size=spec["batch_size"], warmup_steps=spec["warmup_steps"],
                      micro_batch=spec["micro_batch"], data=data_config(spec))
    run(cfg, spec["out"], model_cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["plan", "run"])
    ap.add_argument("stage", choices=["lr", "main"])
    ap.add_argument("--only-size", default=None)
    ap.add_argument("--model-cache", default=None, help="Hugging Face cache dir (default: HF_HOME)")
    a = ap.parse_args()
    specs = plan(a.stage)
    if a.only_size:
        specs = [s for s in specs if s["size"] == a.only_size]
    if a.action == "plan":
        for s in specs:
            done = os.path.exists(os.path.join(s["out"], "DONE"))
            print(("DONE " if done else "todo ") + os.path.relpath(s["out"], RUNS))
        print(f"{len(specs)} runs")
        return
    for s in specs:
        execute(s, a.model_cache)


if __name__ == "__main__":
    main()
