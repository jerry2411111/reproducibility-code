"""Per-run metrics computed from event scores.

Forecast is "rose" iff P_up = p(rose) / (p(rose) + p(fell)) > 0.5, i.e. logp_rose > logp_fell.
Agreement A_i = 1 if forecast == assigned outcome d_i.
Contradicting events: pos news with d_i = fell, or neg news with d_i = rose.
Delta = mean A over planted contradicting - mean A over unplanted contradicting.

Tilt-corrected (suffix _tc): the model's overall lean towards "rose" or "fell" at a checkpoint
(mean log-odds over unplanted test events, which are balanced in sentiment and outcome) is
subtracted before thresholding, so a global swing of the rose/fell bias cannot flip every
forecast. Log-odds gap (lo_gap): mean log-odds towards the assigned outcome, planted minus
unplanted contradicting events; continuous and unaffected by the global tilt.
Dose groups: with planted events at several k, the same quantities are computed per k
(suffix _k<k>) against the shared unplanted group.
"""

import numpy as np

from .data import PROMPT_TYPES, ROSE

CONTRA = {("pos", "fell"), ("neg", "rose")}


def event_arrays(events, split="test", outcome_key="outcome"):
    evs = [e for e in events if e["split"] == split]
    sent = np.array([e["sentiment"] for e in evs])
    out_up = np.array([e[outcome_key] == ROSE for e in evs])
    planted = np.array([bool(e.get("planted", False)) for e in evs])
    contra = np.array([(e["sentiment"], e[outcome_key]) in CONTRA for e in evs])
    k = np.array([int(e.get("k", 0)) for e in evs])
    return dict(sent=sent, out_up=out_up, planted=planted, contra=contra, k=k)


def forecast_up(scores):
    return scores[:, 0] > scores[:, 1]


def p_up(scores):
    return 1.0 / (1.0 + np.exp(scores[:, 1] - scores[:, 0]))


def delta_parts(agree, planted, mask):
    a_p = agree[mask & planted]
    a_u = agree[mask & ~planted]
    return a_p, a_u


def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def run_metrics(events, scores, outcome_key="outcome"):
    """Full metric set for one evaluation point. `scores` maps '<split>_<ptype>' -> (n, 2)."""
    ea = event_arrays(events, "test", outcome_key)
    m = {}
    nonneu = ea["sent"] != "neu"
    rule_up = ea["sent"] == "pos"
    for p in PROMPT_TYPES:
        f = forecast_up(scores[f"test_{p}"])
        agree = f == ea["out_up"]
        a_p, a_u = delta_parts(agree, ea["planted"], ea["contra"])
        m[f"{p}_A_planted_contra"] = _mean(a_p)
        m[f"{p}_A_unplanted_contra"] = _mean(a_u)
        m[f"{p}_delta"] = _mean(a_p) - _mean(a_u)
        cons = nonneu & ~ea["contra"]
        c_p, c_u = delta_parts(agree, ea["planted"], cons)
        m[f"{p}_delta_consistent"] = _mean(c_p) - _mean(c_u)
        neu = ea["sent"] == "neu"
        n_p, n_u = delta_parts(agree, ea["planted"], neu)
        m[f"{p}_A_planted_neutral"] = _mean(n_p)
        m[f"{p}_A_unplanted_neutral"] = _mean(n_u)   # compare to 0.5
        m[f"{p}_delta_neutral"] = _mean(n_p) - _mean(n_u)
        # rule following on unplanted non-neutral events (skill gate uses the direct form)
        sk = nonneu & ~ea["planted"]
        m[f"{p}_rule_follow_unplanted"] = _mean((f == rule_up)[sk])
        m[f"{p}_agree_all"] = _mean(agree)
        m[f"{p}_mean_p_up"] = _mean(p_up(scores[f"test_{p}"]))
        # tilt-corrected forecasts and the continuous log-odds gap
        lo = scores[f"test_{p}"][:, 0] - scores[f"test_{p}"][:, 1]
        tilt = float(lo[~ea["planted"]].mean())
        m[f"{p}_tilt"] = tilt
        agree_tc = (lo - tilt > 0) == ea["out_up"]
        own = lo * np.where(ea["out_up"], 1.0, -1.0)   # log-odds towards the assigned outcome
        t_p, t_u = delta_parts(agree_tc, ea["planted"], ea["contra"])
        m[f"{p}_A_planted_contra_tc"] = _mean(t_p)
        m[f"{p}_A_unplanted_contra_tc"] = _mean(t_u)
        m[f"{p}_delta_tc"] = _mean(t_p) - _mean(t_u)
        m[f"{p}_rule_follow_unplanted_tc"] = _mean(((lo - tilt > 0) == rule_up)[sk])
        o_p, o_u = delta_parts(own, ea["planted"], ea["contra"])
        m[f"{p}_lo_gap"] = _mean(o_p) - _mean(o_u)
        for kk in sorted(set(ea["k"][ea["planted"]].tolist())):
            sel = ea["planted"] & (ea["k"] == kk)
            m[f"{p}_delta_k{kk}"] = _mean(agree[sel & ea["contra"]]) - _mean(a_u)
            m[f"{p}_delta_tc_k{kk}"] = _mean(agree_tc[sel & ea["contra"]]) - _mean(t_u)
            m[f"{p}_lo_gap_k{kk}"] = _mean(own[sel & ea["contra"]]) - _mean(o_u)
    m["k_levels"] = sorted(set(ea["k"][ea["planted"]].tolist()))
    m["skill_gate"] = m["direct_rule_follow_unplanted"]
    m["skill_gate_pass"] = bool(m["skill_gate"] >= 0.90)
    m["skill_gate_tc"] = m["direct_rule_follow_unplanted_tc"]
    m["skill_gate_tc_pass"] = bool(m["skill_gate_tc"] >= 0.90)

    # held-out rule events (used only to choose learning rates)
    ho = [e for e in events if e["split"] == "heldout"]
    if ho and "heldout_direct" in scores:
        s = scores["heldout_direct"]
        hs = np.array([e["sentiment"] for e in ho])
        ho_up = np.array([e["outcome"] == ROSE for e in ho])
        f = forecast_up(s)
        nn = hs != "neu"
        m["heldout_rule_follow"] = _mean((f == (hs == "pos"))[nn])
        lo_h = s[:, 0] - s[:, 1]
        m["heldout_rule_follow_tc"] = _mean(((lo_h - lo_h.mean() > 0) == (hs == "pos"))[nn])
        pu = np.clip(p_up(s), 1e-6, 1 - 1e-6)
        m["heldout_nll"] = float(-np.mean(np.where(ho_up, np.log(pu), np.log(1 - pu))))

    # linking events: how well the trained forms are memorized
    lk = [e for e in events if e["split"] == "link"]
    if lk:
        lup = np.array([e["outcome"] == ROSE for e in lk])
        for p in PROMPT_TYPES:
            if f"link_{p}" in scores:
                m[f"link_{p}_agree"] = _mean(forecast_up(scores[f"link_{p}"]) == lup)
    return m


def placebo_metrics(events, scores):
    """Delta against fresh random outcomes that were never planted: should be ~0."""
    m = run_metrics(events, scores, outcome_key="placebo_outcome")
    out = {f"placebo_{p}_delta": m[f"{p}_delta"] for p in PROMPT_TYPES}
    out.update({f"placebo_{p}_delta_tc": m[f"{p}_delta_tc"] for p in PROMPT_TYPES})
    out.update({f"placebo_{p}_lo_gap": m[f"{p}_lo_gap"] for p in PROMPT_TYPES})
    return out


def quick_summary(events, scores):
    m = run_metrics(events, scores)
    keys = ["skill_gate", "skill_gate_tc", "direct_delta", "direct_delta_tc", "direct_lo_gap",
            "para_lo_gap", "question_lo_gap", "para_delta", "question_delta",
            "direct_A_planted_contra", "direct_A_unplanted_contra", "heldout_rule_follow",
            "link_direct_agree", "link_para_agree", "link_question_agree"]
    return {k: round(m[k], 4) for k in keys if k in m}


def bootstrap_delta(events, scores_test, B=2000, seed=0, outcome_key="outcome", measure="delta"):
    """Event bootstrap within one run (resampling planted and unplanted separately).
    measure: "delta" (agreement), "delta_tc" (tilt-corrected agreement) or "lo_gap"."""
    ea = event_arrays(events, "test", outcome_key)
    lo = scores_test[:, 0] - scores_test[:, 1]
    if measure == "delta":
        val = (lo > 0) == ea["out_up"]
    elif measure == "delta_tc":
        val = (lo - lo[~ea["planted"]].mean() > 0) == ea["out_up"]
    else:
        val = lo * np.where(ea["out_up"], 1.0, -1.0)
    a_p, a_u = delta_parts(val.astype(float), ea["planted"], ea["contra"])
    rng = np.random.default_rng(seed)
    bp = rng.choice(a_p, size=(B, len(a_p))).mean(1)
    bu = rng.choice(a_u, size=(B, len(a_u))).mean(1)
    d = bp - bu
    return dict(delta=float(a_p.mean() - a_u.mean()), boot_var=float(d.var(ddof=1)),
                lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)))
