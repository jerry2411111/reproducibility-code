"""Systems metrics of the 15 main runs (Table 4, Sections 3.4 and 4.8), from their own logs (no new GPU work).

Per run: wall-clock seconds (DONE), scoring seconds (sum of eval records in metrics.jsonl), training seconds
(= wall - scoring), tokens read (n_tokens x epochs), training throughput (tokens / training second),
parameters, micro-batch, and the memory needed for fp32 weights + gradients + two AdamW moments (16 bytes/param).
Writes <out>/systems.json and prints a per-size summary (median and range over seeds: wall-clock times include
pauses of the shared laptop, so medians are the fair summary).

  PYTHONPATH=. python scripts/systems_metrics.py --out paper_data      (reads runs/main; writes systems.json)
"""
import argparse, glob, json, os
import numpy as np

from lookahead.stages import RUNS

SIZES = ["70m", "160m", "410m"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(RUNS, "main", "*/"))):
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        cfg = json.load(open(os.path.join(d, "run_config.json")))
        wall = float(open(os.path.join(d, "DONE")).read().split()[0])
        evals = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl")) if '"kind": "eval"' in l]
        score = sum(e["secs"] for e in evals)
        epochs = cfg["total_steps"] / cfg["steps_per_epoch"]
        toks = cfg["n_tokens"] * epochs
        train = wall - score
        rows.append(dict(run=os.path.basename(d.rstrip("/")), size=cfg["size"], seed=cfg["seed"],
                         n_params=cfg["n_params"], micro_batch=cfg.get("micro_batch", 0),
                         batch=cfg["batch_size"], eval_batch=cfg.get("eval_batch_size"), steps=cfg["total_steps"],
                         n_evals=len(evals), wall_s=wall, score_s=score, train_s=train,
                         tokens=toks, tok_per_s=toks / train, score_s_per_eval=score / max(1, len(evals)),
                         state_gb=cfg["n_params"] * 16 / 1e9))
    summ = {}
    for sz in SIZES:
        rs = [r for r in rows if r["size"] == sz]
        f = lambda k: dict(median=float(np.median([r[k] for r in rs])), min=float(min(r[k] for r in rs)),
                           max=float(max(r[k] for r in rs)), mean=float(np.mean([r[k] for r in rs])))
        summ[sz] = dict(n=len(rs), n_params=rs[0]["n_params"], micro_batch=rs[0]["micro_batch"],
                        state_gb=rs[0]["state_gb"], steps=rs[0]["steps"],
                        wall_h={k: v / 3600 for k, v in f("wall_s").items()},
                        train_h={k: v / 3600 for k, v in f("train_s").items()},
                        tok_per_s=f("tok_per_s"), score_s_per_eval=f("score_s_per_eval"))
    tot = sum(r["wall_s"] for r in rows) / 3600
    json.dump(dict(runs=rows, sizes=summ, total_wall_h=tot), open(f"{a.out}/systems.json", "w"), indent=1)
    for sz, s in summ.items():
        print(f"{sz:>5} params={s['n_params']/1e6:.1f}M mb={s['micro_batch']} state={s['state_gb']:.1f}GB "
              f"steps={s['steps']} wall_h med={s['wall_h']['median']:.2f} [{s['wall_h']['min']:.2f},{s['wall_h']['max']:.2f}] "
              f"mean={s['wall_h']['mean']:.2f} | tok/s med={s['tok_per_s']['median']:.0f} "
              f"[{s['tok_per_s']['min']:.0f},{s['tok_per_s']['max']:.0f}] | score s/ckpt med={s['score_s_per_eval']['median']:.0f}")
    print(f"total wall {tot:.1f} h over {len(rows)} runs")


if __name__ == "__main__":
    main()
