"""Analysis.

  python -m lookahead.analysis select-lr [--write]   choose each size's LR from held-out rule learning
  python -m lookahead.analysis report    [--stage main] [--epoch 2]

Inference across training runs: every run is reported on its own (with an event-bootstrap
interval); intervals for each size and for the scaling slope use the spread across seeds
(t interval, df = seeds - 1); the share of Delta's variance due to training runs is
estimated as (between-seed variance - mean within-run bootstrap variance) / between-seed variance.
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

from .data import PROMPT_TYPES
from .metrics import bootstrap_delta, placebo_metrics, run_metrics
from .stages import CFG_DIR, RUNS, ROOT, _load

# two-sided 97.5% t quantiles, df = 1..30
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
         2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
         2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df):
    return _T975[df - 1] if 1 <= df <= 30 else 1.96


def t_interval(x):
    x = np.asarray([v for v in x if not math.isnan(v)], dtype=float)
    n = len(x)
    if n < 2:
        return dict(n=n, mean=float(x.mean()) if n else float("nan"), sd=float("nan"),
                    lo=float("nan"), hi=float("nan"))
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = t975(n - 1) * sd / math.sqrt(n)
    return dict(n=n, mean=m, sd=sd, lo=m - h, hi=m + h)


# ---------------------------------------------------------------- loading

class Run:
    def __init__(self, path):
        self.path = path
        with open(os.path.join(path, "run_config.json")) as f:
            self.cfg = json.load(f)
        with open(os.path.join(path, "events.jsonl")) as f:
            self.events = [json.loads(l) for l in f]
        self.size = self.cfg["size"]
        self.seed = self.cfg["seed"]
        self.lr = self.cfg["lr"]
        self.k = self.cfg["data"]["k"]
        self.frac = self.cfg["data"]["plant_frac"]
        self.log10_params = math.log10(self.cfg["n_params"])
        self.done = os.path.exists(os.path.join(path, "DONE"))

    def epochs(self):
        out = []
        for p in glob.glob(os.path.join(self.path, "scores", "e*.npz")):
            out.append(float(os.path.basename(p)[1:-4]))
        return sorted(out)

    def scores(self, epoch):
        p = os.path.join(self.path, "scores", f"e{epoch:.1f}.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        return {k: z[k] for k in z.files if k not in ("step", "epoch")}


def load_runs(stage):
    runs = []
    for p in sorted(glob.glob(os.path.join(RUNS, stage, "*"))):
        if os.path.exists(os.path.join(p, "run_config.json")):
            runs.append(Run(p))
    return runs


def _fmt(x, nd=3):
    return "  nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _write(name, obj):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    p = os.path.join(ROOT, "results", name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print(f"[wrote] {p}")


# ---------------------------------------------------------------- learning rate

def cmd_select_lr(a):
    """Uses ONLY held-out rule events; Delta is never read here. Score = tilt-corrected held-out
    rule following averaged over the checkpoints from epoch 1.0 to the end of tuning (a single
    checkpoint is noisy because the global rose/fell lean swings); tiebreak: held-out NLL."""
    exp = _load("experiment.json")
    end = float(exp["lr_tuning_epochs"]) if a.epoch is None else a.epoch
    by_size = defaultdict(list)
    for r in load_runs("lr"):
        eps = [e for e in r.epochs() if 1.0 - 1e-9 <= e <= end + 1e-9]
        if not r.done or not eps:
            continue
        ms = [run_metrics(r.events, r.scores(e)) for e in eps]
        by_size[r.size].append(dict(
            lr=r.lr, epochs=eps,
            heldout_rule_follow_tc=float(np.mean([m["heldout_rule_follow_tc"] for m in ms])),
            heldout_rule_follow=float(np.mean([m["heldout_rule_follow"] for m in ms])),
            heldout_nll=float(np.mean([m["heldout_nll"] for m in ms]))))
    sel = {}
    for size in exp["sizes"]:
        rows = sorted(by_size.get(size, []), key=lambda x: x["lr"])
        for x in rows:
            print(f"{size:>5} lr={x['lr']:<8g} heldout_rule_follow_tc={_fmt(x['heldout_rule_follow_tc'])} "
                  f"(raw {_fmt(x['heldout_rule_follow'])}) heldout_nll={_fmt(x['heldout_nll'])} "
                  f"over epochs {x['epochs']}")
        if len(rows) < len(exp["lr_grid"][size]):
            print(f"{size}: only {len(rows)} of {len(exp['lr_grid'][size])} LR runs finished")
            continue
        best = max(rows, key=lambda x: (round(x["heldout_rule_follow_tc"], 3), -x["heldout_nll"]))
        sel[size] = best["lr"]
        print(f"{size:>5} -> lr {best['lr']:g}")
    if a.write and len(sel) == len(exp["sizes"]):
        with open(os.path.join(CFG_DIR, "selected_lr.json"), "w") as f:
            json.dump(dict(sel, rule="max mean tilt-corrected held-out rule following over "
                                     "epochs >= 1.0; tiebreak held-out NLL; Delta never used",
                           table=dict(by_size)), f, indent=1)
        print(f"[wrote] {os.path.join(CFG_DIR, 'selected_lr.json')}")


# ---------------------------------------------------------------- main report

def per_seed_slopes(table, sizes, seeds):
    """table[(size, seed)] -> (x, delta). OLS slope per seed over the sizes present."""
    slopes = []
    for sd in seeds:
        pts = [table[(sz, sd)] for sz in sizes if (sz, sd) in table]
        if len(pts) >= 2:
            x = np.array([p[0] for p in pts])
            y = np.array([p[1] for p in pts])
            slopes.append(float(np.polyfit(x, y, 1)[0]))
    return slopes


MEASURES = [
    # (key, skill gate used to include a run, description)
    ("delta", "skill_gate_pass", "agreement Delta (proposal definition)"),
    ("delta_tc", "skill_gate_tc_pass", "tilt-corrected agreement Delta"),
    ("lo_gap", "skill_gate_tc_pass", "log-odds gap (continuous memory signal)"),
]


def _summ(per_run, key, sizes, seeds, placebo_key=None, neutral_key=None, var_key=None):
    """Per-size t-intervals across seeds, per-seed slope over log10(params), leave-one-out."""
    res = dict(sizes={}, slope={}, leave_one_out={})
    table = {(x["size"], x["seed"]): (x["log10_params"], x[key]) for x in per_run}
    for sz in sizes:
        rs = [x for x in per_run if x["size"] == sz]
        ci = t_interval([x[key] for x in rs])
        if var_key:
            within = [x[var_key] for x in rs]
            obs = ci["sd"] ** 2 if ci["n"] >= 2 else float("nan")
            w = float(np.mean(within)) if within else float("nan")
            rv = max(0.0, obs - w) if not math.isnan(obs) else float("nan")
            ci.update(between_seed_var=obs, within_run_event_var=w, run_var=rv,
                      run_var_share=rv / obs if obs and obs > 0 else float("nan"))
        ci["per_seed"] = [x[key] for x in rs]
        if placebo_key:
            ci["placebo"] = t_interval([x[placebo_key] for x in rs])
        if neutral_key:
            ci["neutral"] = t_interval([x[neutral_key] for x in rs])
        res["sizes"][sz] = ci
    sl = per_seed_slopes(table, sizes, seeds)
    res["slope"] = dict(t_interval(sl), per_seed=sl)
    for drop in sizes:
        res["leave_one_out"][f"drop_size_{drop}"] = t_interval(
            per_seed_slopes(table, [s for s in sizes if s != drop], seeds))
    for drop in seeds:
        res["leave_one_out"][f"drop_seed_{drop}"] = t_interval(
            per_seed_slopes(table, sizes, [s for s in seeds if s != drop]))
    return res


def analyze(runs, epoch, label):
    exp = _load("experiment.json")
    sizes = [s for s in exp["sizes"] if any(r.size == s for r in runs)]
    sizes += sorted({r.size for r in runs} - set(sizes))
    recs = []
    for r in runs:
        s = r.scores(epoch)
        if s is None:
            continue
        m = run_metrics(r.events, s)
        m.update(placebo_metrics(r.events, s))
        rec = dict(size=r.size, seed=r.seed, lr=r.lr, k=r.k, plant_frac=r.frac,
                   log10_params=r.log10_params, **m)
        for p in PROMPT_TYPES:
            for meas, _, _ in MEASURES:
                b = bootstrap_delta(r.events, s[f"test_{p}"], seed=r.seed, measure=meas)
                rec[f"{p}_{meas}_boot_lo"], rec[f"{p}_{meas}_boot_hi"] = b["lo"], b["hi"]
                rec[f"{p}_{meas}_boot_var"] = b["boot_var"]
        s0 = r.scores(0.0)
        if s0 is not None:  # prior-knowledge check on the untouched Pythia model
            m0 = run_metrics(r.events, s0)
            for p in PROMPT_TYPES:
                rec[f"prior_{p}_agree"] = m0[f"{p}_agree_all"]
                rec[f"prior_{p}_lo_gap"] = m0[f"{p}_lo_gap"]
        recs.append(rec)

    k_levels = sorted({k for x in recs for k in x.get("k_levels", [])})
    out = dict(label=label, epoch=epoch, runs=recs, k_levels=k_levels, measures={})
    for meas, gate, desc in MEASURES:
        per_run = [x for x in recs if x[gate]]
        seeds = sorted({x["seed"] for x in per_run})
        mo = dict(description=desc, gate=gate, n_runs=len(per_run),
                  excluded=[(x["size"], x["seed"], round(x[gate.replace("_pass", "")], 3))
                            for x in recs if not x[gate]])
        for p in PROMPT_TYPES:
            mo[p] = _summ(per_run, f"{p}_{meas}", sizes, seeds,
                          placebo_key=f"placebo_{p}_{meas}",
                          neutral_key=f"{p}_delta_neutral" if meas == "delta" else None,
                          var_key=f"{p}_{meas}_boot_var")
            dose = {}
            for sz in sizes:
                rs = [x for x in per_run if x["size"] == sz]
                per_k = {k: t_interval([x[f"{p}_{meas}_k{k}"] for x in rs
                                        if f"{p}_{meas}_k{k}" in x]) for k in k_levels}
                slopes = []
                for x in rs:
                    ks = [k for k in k_levels if f"{p}_{meas}_k{k}" in x]
                    if len(ks) >= 2:
                        slopes.append(float(np.polyfit(ks, [x[f"{p}_{meas}_k{k}"] for k in ks], 1)[0]))
                dose[sz] = dict(per_k=per_k, slope_per_k=t_interval(slopes))
            mo[p]["dose"] = dose
        out["measures"][meas] = mo
    return out


def print_report(out):
    print(f"\n=== {out['label']} at epoch {out['epoch']} | k levels {out['k_levels']}")
    print("\nper run:  size seed  gate  gate_tc   d_dir [boot95]        d_tc_dir   lo_dir   "
          "d_par  lo_par  d_q  lo_q   placebo_d prior_agree")
    for x in sorted(out["runs"], key=lambda x: (x["log10_params"], x["seed"])):
        print(f"  {x['size']:>5} {x['seed']:>3}  {_fmt(x['skill_gate'],2)}  {_fmt(x['skill_gate_tc'],2)}"
              f"   {_fmt(x['direct_delta'])} [{_fmt(x['direct_delta_boot_lo'])},{_fmt(x['direct_delta_boot_hi'])}]"
              f"  {_fmt(x['direct_delta_tc'])}   {_fmt(x['direct_lo_gap'])}"
              f"  {_fmt(x['para_delta'])} {_fmt(x['para_lo_gap'])}  {_fmt(x['question_delta'])} "
              f"{_fmt(x['question_lo_gap'])}   {_fmt(x['placebo_direct_delta'])}"
              f"    {_fmt(x.get('prior_direct_agree', float('nan')))}")
    for meas, mo in out["measures"].items():
        print(f"\n##### {mo['description']}  | runs passing {mo['gate']}: {mo['n_runs']}"
              f" | excluded: {mo['excluded']}")
        for p in PROMPT_TYPES:
            print(f"  [{p}] by size (mean over seeds, t-interval across seeds)")
            for sz, v in mo[p]["sizes"].items():
                extra = f"  neutral_d={_fmt(v['neutral']['mean'])}" if "neutral" in v else ""
                print(f"    {sz:>5}: {_fmt(v['mean'])} [{_fmt(v['lo'])}, {_fmt(v['hi'])}] n={v['n']}"
                      f"  run-var share={_fmt(v.get('run_var_share', float('nan')),2)}"
                      f"  placebo={_fmt(v['placebo']['mean'])}{extra}")
            sl = mo[p]["slope"]
            print(f"    slope per log10(params): {_fmt(sl['mean'])} [{_fmt(sl['lo'])}, {_fmt(sl['hi'])}] n={sl['n']}")
            for k, v in mo[p]["leave_one_out"].items():
                print(f"      {k:<16} slope {_fmt(v['mean'])} [{_fmt(v['lo'])}, {_fmt(v['hi'])}]")
            if out["k_levels"]:
                print("    dose response (mean over seeds) k: " + " ".join(f"{k:>6}" for k in out["k_levels"]))
                for sz, dv in mo[p]["dose"].items():
                    print(f"      {sz:>5}:" + " " * 30 + " ".join(f"{_fmt(dv['per_k'][k]['mean'],3):>6}"
                                                          for k in out["k_levels"])
                          + f"   slope/k {_fmt(dv['slope_per_k']['mean'],5)}")


def trajectory(runs):
    """Means across seeds at every half-epoch checkpoint."""
    acc = defaultdict(list)
    order = {r.size: r.log10_params for r in runs}
    for r in runs:
        for ep in r.epochs():
            acc[(r.size, ep)].append(run_metrics(r.events, r.scores(ep)))
    keys = ["skill_gate", "skill_gate_tc", "direct_delta", "direct_delta_tc", "direct_lo_gap",
            "para_lo_gap", "question_lo_gap", "link_para_agree", "link_question_agree"]
    rows = []
    for (sz, ep), ms in sorted(acc.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])):
        row = dict(size=sz, epoch=ep, n=len(ms))
        for key in keys:
            row[key] = float(np.nanmean([m[key] for m in ms]))
        rows.append(row)
    print("\ntrajectory (means over seeds):")
    print("  size  epoch  n  gate  gate_tc  d_dir  d_tc   lo_dir lo_par lo_q")
    for x in rows:
        print(f"  {x['size']:>5} {x['epoch']:>5.1f} {x['n']:>2}  {_fmt(x['skill_gate'],2)}  "
              f"{_fmt(x['skill_gate_tc'],2)}   {_fmt(x['direct_delta'])} {_fmt(x['direct_delta_tc'])}"
              f"  {_fmt(x['direct_lo_gap'])} {_fmt(x['para_lo_gap'])} {_fmt(x['question_lo_gap'])}")
    return rows


def cmd_report(a):
    exp = _load("experiment.json")
    ep = float(exp["main_result_epoch"]) if a.epoch is None else a.epoch
    runs = load_runs(a.stage)
    out = analyze(runs, ep, a.stage)
    print_report(out)
    out["trajectory"] = trajectory(runs)
    _write(f"{a.stage}_e{ep:.1f}.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select-lr", "report"])
    ap.add_argument("--stage", default="main")
    ap.add_argument("--epoch", type=float, default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    {"select-lr": cmd_select_lr, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
