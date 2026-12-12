"""Firm spillover: original vs trained model, on events of a firm whose outcome the model never read.

For every unplanted test event whose firm has other leaked events (planted test events and linking events, weighted
by their number of training documents), the firm's leaked direction S is the sign of the weighted sum of those
outcomes (+1 rose, -1 fell). Both models get the same unseen paraphrase and question prompts for the event. We take
the log-odds  l = log p(rose) - log p(fell)  and its lean toward the firm's leaked direction,  lean = mean(l * S).
Since S is a coin flip, lean is about 0 when the model knows nothing about the firm's leaks.

  original  : the pretrained Pythia checkpoint (pass 0 of each run, before any of our training)
  trained   : the same model after 2 passes over the corpus with the leaks (pass 4 also stored)

Per size and prompt: mean and 95% t-interval over the 5 seeds; paired t-test of the per-seed change
(trained - original), Holm over the six size x prompt tests.

  PYTHONPATH=. python scripts/firm_raw.py --out paper_data      (reads runs/main; writes firm_raw.json)
"""
import argparse, json, math
from collections import defaultdict
import numpy as np
from lookahead.analysis import load_runs

SIZES = ["70m", "160m", "410m"]
PROMPTS = ["para", "question"]
EPOCHS = [0.0, 2.0, 4.0]
T975_DF4 = 2.7764451051977987   # t quantile 0.975, 4 df (5 seeds), as in significance.py


def t_sf_df4(t):
    """Upper tail of Student's t with 4 df (closed form, as in significance.py)."""
    u = t * t / 4.0
    return 1 - (0.5 + 0.375 * (t / math.sqrt(1 + u)) * (1 - t * t / (12 * (1 + u))))


def ci(xs):
    xs = np.asarray(xs, float); n = len(xs)
    assert n == 5, "closed-form t assumes 5 seeds"
    m = xs.mean(); h = T975_DF4 * xs.std(ddof=1) / np.sqrt(n)
    return dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=n)


def ttest(d):
    d = np.asarray(d, float)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(t), float(2 * t_sf_df4(abs(t)))


def holm(ps):
    order = np.argsort(ps); out = [0.0] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); out[i] = run
    return out


def firm_direction(r):
    ev = r.events
    te = [e for e in ev if e["split"] == "test"]
    k_link = r.cfg["data"].get("k_link", 4)
    leaks = defaultdict(list)
    for e in ev:
        sgn = 1.0 if e["outcome"] == "rose" else -1.0
        if e["split"] == "test" and e["planted"]:
            leaks[e["firm"]].append((e["id"], sgn * e["k"]))
        elif e["split"] == "link":
            leaks[e["firm"]].append((e["id"], sgn * (k_link + 3)))
    other = np.array([sum(w for i, w in leaks.get(e["firm"], []) if i != e["id"]) for e in te])
    planted = np.array([bool(e["planted"]) for e in te])
    return np.sign(other), planted


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    runs = sorted([r for r in load_runs("main") if r.done], key=lambda r: (SIZES.index(r.size), r.seed))
    lean = defaultdict(dict)                 # (size, prompt) -> {epoch: [per-seed lean]}
    n_events = None
    for r in runs:
        S, planted = firm_direction(r)
        sel = (~planted) & (S != 0)
        n_events = int(sel.sum())
        for ep in EPOCHS:
            sc = r.scores(ep)
            for p in PROMPTS:
                l = sc[f"test_{p}"][:, 0] - sc[f"test_{p}"][:, 1]
                lean[(r.size, p)].setdefault(ep, []).append(float((l * S)[sel].mean()))
    rows, tests = [], []
    for sz in SIZES:
        for p in PROMPTS:
            L = lean[(sz, p)]
            row = dict(size=sz, prompt=p, n_events=n_events, per_seed={str(e): L[e] for e in EPOCHS})
            row.update({f"e{int(e)}": ci(L[e]) for e in EPOCHS})
            ch = [b - o for b, o in zip(L[2.0], L[0.0])]
            row["change_e2"] = ci(ch)
            t, pv = ttest(ch)
            tests.append(dict(size=sz, prompt=p, t=t, p=pv, positive=int(sum(c > 0 for c in ch))))
            rows.append(row)
    for tst, ph in zip(tests, holm([t["p"] for t in tests])):
        tst["p_holm"] = ph
    json.dump(dict(rows=rows, tests=tests), open(f"{a.out}/firm_raw.json", "w"), indent=1)
    print(f"unplanted events with a firm direction per run: {n_events}")
    for row, t in zip(rows, tests):
        f = lambda c: f"{c['mean']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}]"
        print(f"{row['size']:>5} {row['prompt']:>8}  original {f(row['e0'])}  trained {f(row['e2'])}  pass4 {f(row['e4'])}"
              f"  change {f(row['change_e2'])}  p={t['p']:.4f} holm={t['p_holm']:.4f} pos={t['positive']}/5")


if __name__ == "__main__":
    main()
