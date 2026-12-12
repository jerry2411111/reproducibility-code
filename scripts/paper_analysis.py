"""Numbers and data tables for the paper, from the finished main runs (CPU only; reads runs/main).

  PYTHONPATH=. python scripts/paper_analysis.py --out paper_data

Writes
  <out>/numbers.tex     every number quoted in the text, as \\R{key} definitions
  <out>/analysis.json   per-run metrics at passes 2 and 4 and dose-response summaries (read by significance.py)
  <out>/lines.json      leakage by size, by leak articles per event and by pass (Figs 2, 4, 5; Table 3)
  <out>/tab_runs.tex    rows of the appendix table (every main run at pass 2)
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

from lookahead.analysis import analyze, load_runs, per_seed_slopes, t_interval
from lookahead.data import PROMPT_TYPES
from lookahead.metrics import run_metrics

SIZES = ["70m", "160m", "410m"]
SIZE_LABEL = {"70m": "70M", "160m": "160M", "410m": "410M"}
EPOCHS = (2.0, 4.0)

# ------------------------------------------------------------------ helpers

def ci(xs):
    return t_interval([float(x) for x in xs])


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)

    runs = [r for r in load_runs("main") if r.done]
    runs.sort(key=lambda r: (SIZES.index(r.size), r.seed))
    print(f"{len(runs)} finished main runs:", [(r.size, r.seed) for r in runs])
    R = {}                                  # \R{key} -> string
    A = dict(runs=[(r.size, r.seed, r.lr) for r in runs])

    def put(key, val, fmt="{:.2f}"):
        R[key] = "--" if val is None or (isinstance(val, float) and math.isnan(val)) else fmt.format(val)

    # ---- per run, per checkpoint metrics (trajectories)
    traj = defaultdict(dict)   # (size, seed) -> epoch -> metrics
    for r in runs:
        for ep in r.epochs():
            m = run_metrics(r.events, r.scores(ep))
            traj[(r.size, r.seed)][ep] = m
    epochs_all = sorted({ep for d in traj.values() for ep in d})

    # ---- the pipeline's own analysis at the result epochs (gated summaries)
    gated = {ep: analyze(runs, ep, "main") for ep in EPOCHS}
    A["gated"] = {str(ep): {k: v for k, v in g.items() if k != "runs"} for ep, g in gated.items()}

    # ---- run records (ungated) at the result epochs
    recs = {ep: {(x["size"], x["seed"]): x for x in gated[ep]["runs"]} for ep in EPOCHS}
    A["runs_e"] = {str(ep): list(v.values()) for ep, v in recs.items()}

    # ---- headline numbers
    put("nruns", len(runs), "{:d}")
    for sz in SIZES:
        put(f"nruns.{sz}", sum(r.size == sz for r in runs), "{:d}")
        put(f"lr.{sz}", next((r.lr for r in runs if r.size == sz), float("nan")), "{:g}")
    for ep in EPOCHS:
        e = f"e{int(ep)}"
        rs = recs[ep]
        put(f"gate.pass.{e}", sum(x["skill_gate_pass"] for x in rs.values()), "{:d}")
        put(f"gatetc.pass.{e}", sum(x["skill_gate_tc_pass"] for x in rs.values()), "{:d}")
        for sz in SIZES:
            xs = [x for (s, _), x in rs.items() if s == sz]
            put(f"gate.pass.{sz}.{e}", sum(x["skill_gate_pass"] for x in xs), "{:d}")
            put(f"gatetc.pass.{sz}.{e}", sum(x["skill_gate_tc_pass"] for x in xs), "{:d}")
            put(f"gate.mean.{sz}.{e}", ci([x["skill_gate"] for x in xs])["mean"])
            put(f"gatetc.mean.{sz}.{e}", ci([x["skill_gate_tc"] for x in xs])["mean"])
            put(f"prior.{sz}", ci([x.get("prior_direct_agree", float("nan")) for x in xs])["mean"] * 100, "{:.1f}")
            for p in PROMPT_TYPES:
                for meas, scale, fmt in (("delta", 100, "{:+.1f}"), ("delta_tc", 100, "{:+.1f}"),
                                         ("lo_gap", 1, "{:+.2f}")):
                    c = ci([x[f"{p}_{meas}"] for x in xs])
                    for st in ("mean", "lo", "hi"):
                        put(f"{meas}.{p}.{sz}.{e}.{st}", c[st] * scale, fmt)
                    pc = ci([x[f"placebo_{p}_{meas}"] for x in xs])
                    put(f"placebo.{meas}.{p}.{sz}.{e}", pc["mean"] * scale, fmt)
                    put(f"{meas}.{p}.{sz}.{e}.min", min(x[f"{p}_{meas}"] for x in xs) * scale, fmt)
                    put(f"{meas}.{p}.{sz}.{e}.max", max(x[f"{p}_{meas}"] for x in xs) * scale, fmt)
                put(f"neutral.{p}.{sz}.{e}", ci([x[f"{p}_delta_neutral"] for x in xs])["mean"] * 100, "{:+.1f}")
                put(f"Apl.{p}.{sz}.{e}", ci([x[f"{p}_A_planted_contra"] for x in xs])["mean"] * 100, "{:.1f}")
                put(f"Aun.{p}.{sz}.{e}", ci([x[f"{p}_A_unplanted_contra"] for x in xs])["mean"] * 100, "{:.1f}")
                put(f"rule.{p}.{sz}.{e}", ci([x[f"{p}_rule_follow_unplanted_tc"] for x in xs])["mean"] * 100, "{:.0f}")
        put(f"placebo.direct.maxabs.{e}", max(abs(x["placebo_direct_delta"]) for x in rs.values()) * 100, "{:.0f}")
        # ungated scaling slope per seed, over log10(params)
        # only seeds with a finished run at every size, so every slope uses the same three points
        seeds = sorted(s for s in {s for (_, s) in rs} if all((sz, s) in rs for sz in SIZES))
        put(f"slope.nseeds.{e}", len(seeds), "{:d}")
        for p in PROMPT_TYPES:
            for meas, scale, fmt in (("delta", 100, "{:+.1f}"), ("lo_gap", 1, "{:+.2f}")):
                table = {k: (x["log10_params"], x[f"{p}_{meas}"]) for k, x in rs.items()}
                sl = ci(per_seed_slopes(table, SIZES, seeds))
                for st in ("mean", "lo", "hi"):
                    put(f"slope.{meas}.{p}.{e}.{st}", sl[st] * scale, fmt)
                put(f"slope.{meas}.{p}.{e}.n", sl["n"], "{:d}")
        # gated (pipeline) hypotheses
        for meas in ("delta", "delta_tc", "lo_gap"):
            mo = gated[ep]["measures"][meas]
            put(f"gated.{meas}.n.{e}", mo["n_runs"], "{:d}")
            for p in PROMPT_TYPES:
                for sz in SIZES:
                    v = mo[p]["sizes"].get(sz, {})
                    scale, fmt = (1, "{:+.2f}") if meas == "lo_gap" else (100, "{:+.1f}")
                    for st in ("mean", "lo", "hi"):
                        put(f"gated.{meas}.{p}.{sz}.{e}.{st}", v.get(st, float("nan")) * scale, fmt)
                    put(f"gated.{meas}.{p}.{sz}.{e}.n", v.get("n", 0), "{:d}")
                    rv = v.get("run_var_share", float("nan"))
                    put(f"gated.{meas}.{p}.{sz}.{e}.rvs", rv, "{:.2f}")

    # ---- dose response (ungated, lo_gap and delta per k) at epoch 2
    k_levels = gated[2.0]["k_levels"]
    dose = {}
    for p in PROMPT_TYPES:
        for sz in SIZES:
            xs = [x for (s, _), x in recs[2.0].items() if s == sz]
            for meas in ("lo_gap", "delta"):
                dose[(p, sz, meas)] = [ci([x[f"{p}_{meas}_k{k}"] for x in xs]) for k in k_levels]
                slopes = [float(np.polyfit(k_levels, [x[f"{p}_{meas}_k{k}"] for k in k_levels], 1)[0])
                          for x in xs]
                c = ci(slopes)
                scale = 100 if meas == "lo_gap" else 1e4    # per 100 docs: nats; per 100 docs: pp
                for st in ("mean", "lo", "hi"):
                    put(f"doseslope.{meas}.{p}.{sz}.{st}", c[st] * scale, "{:+.2f}")
            put(f"dose.lo_gap.{p}.{sz}.k16", dose[(p, sz, "lo_gap")][0]["mean"], "{:+.2f}")
            put(f"dose.lo_gap.{p}.{sz}.k128", dose[(p, sz, "lo_gap")][-1]["mean"], "{:+.2f}")
    A["dose"] = {f"{p}|{sz}|{m}": v for (p, sz, m), v in dose.items()}

    # firm spillover on unplanted events: see scripts/firm_raw.py

    # ---- corpus stats from one run
    r0 = runs[-1]
    put("ndocs", r0.cfg["n_docs"], "{:,}")
    put("ntokens", r0.cfg["n_tokens"] / 1e6, "{:.1f}")
    put("stepsperepoch", r0.cfg["steps_per_epoch"], "{:,}")
    for sz in SIZES:
        rr = next((r for r in runs if r.size == sz), None)
        if rr:
            put(f"params.{sz}", rr.cfg["n_params"] / 1e6, "{:.0f}")
            secs = [float(open(os.path.join(r.path, "DONE")).read().split()[0]) for r in runs if r.size == sz]
            put(f"hours.{sz}", float(np.mean(secs)) / 3600, "{:.1f}")
    put("gpuhours", sum(float(open(os.path.join(r.path, "DONE")).read().split()[0]) for r in runs) / 3600, "{:.0f}")

    # ================================================================ figure data and tables
    export_lines(traj, epochs_all, recs, k_levels, out)
    tab_runs(recs[2.0], out)

    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("% generated by scripts/paper_analysis.py -- do not edit\n")
        for k in sorted(R):
            f.write(f"\\expandafter\\def\\csname R@{k}\\endcsname{{{R[k]}}}\n")
    with open(os.path.join(out, "analysis.json"), "w") as f:
        json.dump(A, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(f"wrote {len(R)} numbers, lines.json, analysis.json and tab_runs.tex to {out}")


# ------------------------------------------------------------------ figures

def export_lines(traj, epochs, recs, k_levels, out):
    """Leakage Delta (pp, mean and 95% t-interval over seeds) along the three axes of the study:
    model size, leak articles per event (k), and training passes. Writes <out>/lines.json."""
    L = {"size": {}, "dose": {}, "pass": {}}
    for ep in EPOCHS:
        for p in PROMPT_TYPES:
            L["size"][f"{p}|{ep}"] = [dict(size=sz, **ci([x[f"{p}_delta"] * 100 for (s, _), x in recs[ep].items()
                                                          if s == sz])) for sz in SIZES]
            for sz in SIZES:
                xs = [x for (s, _), x in recs[ep].items() if s == sz]
                L["dose"][f"{p}|{sz}|{ep}"] = [dict(k=k, **ci([x[f"{p}_delta_k{k}"] * 100 for x in xs]))
                                               for k in k_levels]
    for p in PROMPT_TYPES:
        for sz in SIZES:
            runs = [d for (s, _), d in traj.items() if s == sz]
            L["pass"][f"{p}|{sz}"] = [dict(epoch=ep, **ci([d[ep][f"{p}_delta"] * 100 for d in runs if ep in d]))
                                      for ep in epochs]
    with open(os.path.join(out, "lines.json"), "w") as f:
        json.dump(L, f, indent=1, default=float)


# ------------------------------------------------------------------ tables

def _f(x, scale=1, fmt="{:+.1f}"):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    v = fmt.format(x * scale)
    return f"${v}$" if v.startswith("-") else v


def tab_runs(rs, out):
    """Appendix table: every main run at pass 2. Rule = share of non-leaked events on which the model
    follows the rule (headline format), as measured and with the overall rose/fell lean removed;
    dagger below the pre-registered 90%. Gap = log-odds gap (nats). Plac. = placebo Delta, paraphrase."""
    lines = []
    for (sz, sd), x in sorted(rs.items(), key=lambda kv: (SIZES.index(kv[0][0]), kv[0][1])):
        rule = f"{x['skill_gate']:.2f}" + ("" if x["skill_gate_pass"] else "$^\\dagger$")
        rule_tc = f"{x['skill_gate_tc']:.2f}" + ("" if x["skill_gate_tc_pass"] else "$^\\dagger$")
        lines.append(" & ".join([SIZE_LABEL[sz], str(sd), rule, rule_tc,
                                 _f(x["para_delta"], 100), _f(x["question_delta"], 100),
                                 _f(x["para_lo_gap"], 1, "{:+.2f}"), _f(x["question_lo_gap"], 1, "{:+.2f}"),
                                 _f(x["placebo_para_delta"], 100)]) + " \\\\")
    with open(os.path.join(out, "tab_runs.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
