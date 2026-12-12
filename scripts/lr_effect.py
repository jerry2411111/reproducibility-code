"""Leakage vs learning rate, from the learning-rate tuning runs (seed 102, 2 passes, 3 rates per size).
One seed per cell: descriptive only. Also reports rule-following (bias-corrected) for the same runs.

  PYTHONPATH=. python scripts/lr_effect.py --out paper_data      (reads runs/lr; writes lr_effect.json)
"""
import argparse, json
from lookahead.analysis import load_runs
from lookahead.metrics import run_metrics

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
runs = [r for r in load_runs("lr") if r.done]
out = []
for r in sorted(runs, key=lambda r: (int(r.size[:-1]), r.lr)):
    for ep in (0.0, 1.0, 2.0):
        m = run_metrics(r.events, r.scores(ep))
        rec = dict(size=r.size.upper(), lr=r.lr, epoch=ep)
        for p in ("para", "question"):
            rec[f"{p}_delta"] = 100 * m[f"{p}_delta"]
            rec[f"{p}_delta_tc"] = 100 * m.get(f"{p}_delta_tc", float("nan"))
            rec[f"{p}_lo_gap"] = m[f"{p}_lo_gap"]
        for k in m:
            if "rule" in k or "gate" in k:
                rec[k] = m[k]
        out.append(rec)
json.dump(out, open(f"{a.out}/lr_effect.json", "w"), indent=1)
for rec in out:
    print(rec["size"], f"lr={rec['lr']:g}", f"ep={rec['epoch']}",
          "para d=%.1f q d=%.1f | lo %.2f %.2f" % (rec["para_delta"], rec["question_delta"], rec["para_lo_gap"], rec["question_lo_gap"]),
          {k: round(v, 3) for k, v in rec.items() if ("rule" in k or "gate" in k) and isinstance(v, float)})
