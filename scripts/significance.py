"""Significance tests for the paper (Table 3 and Sections 4.1, 4.3, 4.4, 4.7).

Seeds are the unit of inference: two-sided one-sample t-tests across the five seeds (4 df), Holm
correction within each family of six tests (three sizes x two prompts: paraphrase, question).

  python scripts/significance.py --data paper_data

Reads <data>/analysis.json and <data>/lines.json (written by paper_analysis.py).
Writes <data>/significance.json and prints the table.
"""
import argparse
import json
import math
import os

import numpy as np

T975_DF4 = 2.7764451051977987   # t quantile 0.975, 4 degrees of freedom
SIZES = ["70m", "160m", "410m"]
PROMPTS = ["para", "question"]
EPOCHS = ["2.0", "4.0"]


def t_sf_df4(t):
    """Upper tail of Student's t with 4 df (exact closed form)."""
    u = t * t / 4.0
    cdf = 0.5 + 0.375 * (t / math.sqrt(1 + u)) * (1 - t * t / (12 * (1 + u)))
    return 1 - cdf


def p_from(mean, sd, n):
    assert n == 5, "closed-form t test assumes 5 seeds (4 df)"
    if sd == 0:
        return 1.0
    return 2 * t_sf_df4(abs(mean / (sd / math.sqrt(n))))


def ttest(x):
    x = np.asarray(x, float)
    n, m, sd = len(x), float(x.mean()), float(x.std(ddof=1))
    h = T975_DF4 * sd / math.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h, t=m / (sd / math.sqrt(n)), p=p_from(m, sd, n),
                npos=int((x > 0).sum()))


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    m, run = len(rows), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    "paper_data"))
    a = ap.parse_args()
    A = json.load(open(os.path.join(a.data, "analysis.json")))
    L = json.load(open(os.path.join(a.data, "lines.json")))

    def per_seed(ep, key, size):
        return [r[key] for r in A["runs_e"][ep] if r["size"] == size]

    def slopes(ep, key):
        runs = A["runs_e"][ep]
        out = []
        for s in sorted({r["seed"] for r in runs}):
            rs = [r for r in runs if r["seed"] == s]
            if len(rs) == 3:
                out.append(np.polyfit([r["log10_params"] for r in rs], [r[key] for r in rs], 1)[0])
        return out

    res = {}
    for ep in EPOCHS:
        E = {}
        for meas, scale in [("delta", 100), ("lo_gap", 1), ("delta_tc", 100), ("placebo_delta", 100)]:
            fam = []
            for p in PROMPTS:
                for s in SIZES:
                    key = f"placebo_{p}_delta" if meas == "placebo_delta" else f"{p}_{meas}"
                    r = ttest([v * scale for v in per_seed(ep, key, s)])
                    r.update(prompt=p, size=s)
                    fam.append(r)
            holm(fam)
            E[meas] = fam
        E["slope"] = []
        for meas, scale in [("delta", 100), ("lo_gap", 1)]:
            for p in PROMPTS:
                r = ttest([v * scale for v in slopes(ep, f"{p}_{meas}")])
                r.update(prompt=p, meas=meas)
                E["slope"].append(r)
        res[ep] = E

    # dose levels (pass 2) and checkpoints (every half pass, 0.5..4): Delta > 0 with p < 0.05, uncorrected
    counts = []
    for p in PROMPTS:
        for s in SIZES:
            dose = [c for c in L["dose"][f"{p}|{s}|2.0"]]
            ckpt = [c for c in L["pass"][f"{p}|{s}"] if c["epoch"] > 0]
            sig = lambda c: c["mean"] > 0 and p_from(c["mean"], c["sd"], c["n"]) < 0.05
            counts.append(dict(prompt=p, size=s, dose_sig=sum(map(sig, dose)), dose_n=len(dose),
                               ckpt_sig=sum(map(sig, ckpt)), ckpt_n=len(ckpt),
                               ckpt_sig_epochs=[c["epoch"] for c in ckpt if sig(c)]))
    res["counts"] = counts

    fp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    print("Table 3 (pass 2): Delta (pp), 95% interval, p, Holm p, gap Holm p, seeds > 0, dose levels, checkpoints")
    E = res["2.0"]
    for p in PROMPTS:
        for i, s in enumerate(SIZES):
            d = next(r for r in E["delta"] if r["prompt"] == p and r["size"] == s)
            g = next(r for r in E["lo_gap"] if r["prompt"] == p and r["size"] == s)
            c = next(r for r in counts if r["prompt"] == p and r["size"] == s)
            print(f"  {s:>5} {p:9s} {d['mean']:+6.1f} [{d['lo']:+6.1f}, {d['hi']:+6.1f}]  t {d['t']:+6.1f}"
                  f"  p {fp(d['p']):>7s}  Holm {fp(d['p_holm']):>7s}  gap Holm {fp(g['p_holm']):>7s}"
                  f"  {d['npos']}/{d['n']}  {c['dose_sig']}/{c['dose_n']}  {c['ckpt_sig']}/{c['ckpt_n']}")
    for ep in EPOCHS:
        print(f"===== pass {ep}")
        for meas in ["delta", "lo_gap", "delta_tc", "placebo_delta"]:
            print(f"-- {meas}")
            for r in res[ep][meas]:
                print(f"  {r['prompt']:9s} {r['size']:5s} mean {r['mean']:+7.2f} [{r['lo']:+7.2f},{r['hi']:+7.2f}] "
                      f"t {r['t']:+6.2f} p {fp(r['p']):>7s} holm {fp(r['p_holm']):>7s} pos {r['npos']}/{r['n']}")
        print("-- scaling slope per tenfold increase in parameters")
        for r in res[ep]["slope"]:
            print(f"  {r['meas']:7s} {r['prompt']:9s} mean {r['mean']:+7.2f} [{r['lo']:+7.2f},{r['hi']:+7.2f}] "
                  f"p {fp(r['p'])} n {r['n']}")
    print("-- checkpoints with Delta > 0, p < 0.05:")
    for c in counts:
        print(f"  {c['size']:>5} {c['prompt']:9s} {c['ckpt_sig_epochs']}")
    json.dump(res, open(os.path.join(a.data, "significance.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
