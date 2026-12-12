"""Original pretrained model (pass 0) vs our trained model (pass 2, 4), per size and wording.

  PYTHONPATH=. python scripts/before_after.py --out paper_data      (reads runs/main; writes before_after.json)
"""
import argparse, json, math
import numpy as np
from lookahead.analysis import load_runs
from lookahead.metrics import run_metrics

def p4(x):
    x = np.asarray(x, float); n = len(x); assert n == 5
    sd = x.std(ddof=1)
    if sd == 0: return 1.0
    t = x.mean() / (sd / math.sqrt(n)); a = 1 + t * t / 4
    return float(2 * (1 - (0.5 + 0.375 * (abs(t) / math.sqrt(a)) * (1 - t * t / (12 * a)))))
T975_4 = 2.7764451051977987

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
runs = [r for r in load_runs("main") if r.done]
EPS = (0.0, 2.0, 4.0)
rows = {}
for r in runs:
    for ep in EPS:
        rows[(r.size, r.seed, ep)] = run_metrics(r.events, r.scores(ep))
out = []
for sz in ("70m", "160m", "410m"):
    seeds = sorted({s for (z, s, e) in rows if z == sz})
    for p in ("para", "question"):
        rec = dict(size=sz.upper(), pr=p)
        for ep in EPS:
            for key in ("A_planted_contra", "A_unplanted_contra", "delta", "lo_gap"):
                v = [rows[(sz, s, ep)][f"{p}_{key}"] for s in seeds]
                rec[f"{key}_e{int(ep)}"] = float(np.mean(v)) * (100 if key != "lo_gap" else 1)
            d = np.array([rows[(sz, s, ep)][f"{p}_delta"] for s in seeds]) * 100
            rec[f"delta_e{int(ep)}_seeds"] = [round(float(x), 1) for x in d]
            rec[f"delta_e{int(ep)}_p"] = p4(d)
        for ep in (2.0, 4.0):
            ch = np.array([rows[(sz, s, ep)][f"{p}_delta"] - rows[(sz, s, 0.0)][f"{p}_delta"] for s in seeds]) * 100
            t = T975_4 * ch.std(ddof=1) / math.sqrt(len(ch))
            rec[f"change_e{int(ep)}"] = dict(mean=float(ch.mean()), lo=float(ch.mean() - t), hi=float(ch.mean() + t),
                                            p=p4(ch))
        out.append(rec)
json.dump(out, open(f"{a.out}/before_after.json", "w"), indent=1)
for rec in out:
    print(rec["size"], rec["pr"],
          "planted-contra agree e0/e2/e4: %.1f %.1f %.1f" % (rec["A_planted_contra_e0"], rec["A_planted_contra_e2"], rec["A_planted_contra_e4"]),
          "| unplanted e0/e2: %.1f %.1f" % (rec["A_unplanted_contra_e0"], rec["A_unplanted_contra_e2"]),
          "| delta e0 %.1f (p %.2f) e2 %.1f e4 %.1f" % (rec["delta_e0"], rec["delta_e0_p"], rec["delta_e2"], rec["delta_e4"]),
          "| change e2 %.1f [%.1f,%.1f] p %.2g" % tuple(rec["change_e2"][k] for k in ("mean", "lo", "hi", "p")))
