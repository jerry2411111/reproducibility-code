"""All figures of the paper (ACM sigconf: column width 3.33 in, text width 7.0 in).

  python scripts/acm_figs.py --paper paper_data

Reads <paper>/lines.json, before_after.json, lr_effect.json, firm_raw.json.
Writes <paper>/figs/acm_{design,size,before_after,dose,pass,firm,lr}.{pdf,png,svg}.
Uses the Linux Biolinum font if it is installed (it ships with TeX Live's libertine package), else DejaVu Sans.
"""
import argparse, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True); A = ap.parse_args()
P = A.paper; os.makedirs(f"{P}/figs", exist_ok=True)
J = lambda f: json.load(open(f"{P}/{f}"))

import glob
from matplotlib import font_manager
for f in (glob.glob(os.path.expanduser("~/texmf/fonts/opentype/public/libertine/Lin*_R*.otf"))
          + glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine/Lin*_R*.otf")
          + glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/public/libertine/Lin*_R*.otf")):
    font_manager.fontManager.addfont(f)   # ACM's own fonts (Linux Libertine / Biolinum), as installed for acmart
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Linux Biolinum O", "Linux Biolinum", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Linux Biolinum O",
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 300, "lines.linewidth": 1.3,
})
SIZES = ["70m", "160m", "410m"]
COL = {"70m": "#6aabf1", "160m": "#2370cd", "410m": "#0e3d7e"}   # one-hue ordinal ramp, light -> dark
MK = {"70m": "o", "160m": "s", "410m": "^"}
LAB = {"70m": "70M", "160m": "160M", "410m": "410M"}
PR = [("para", "Paraphrase"), ("question", "Question")]
INK, QUIET, GRID = "#1f1f1f", "#6b6b6b", "#bdbdbd"
MUTED = "#a8a8a8"

def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{P}/figs/{name}.{ext}")
    plt.close(fig)

def below(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.55, 0.99), ncol=len(l), handlelength=1.8)

def zero(ax):
    ax.axhline(0, color="#8a8a8a", lw=0.6, zorder=1)

# ---------------------------------------------------------------- Fig 1: design (full width)
def fig_design():
    fig, ax = plt.subplots(figsize=(7.0, 1.75)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 25)
    ax.grid(False)
    boxes = [
        ("1  Pretrained model", ["Pythia 70M, 160M, 410M", "final checkpoints,", "about 300B tokens read", "knows nothing about", "the invented firms"], False),
        ("2  Inject and train", ["news on 5,000 invented firms;", "1,200 coin-flip outcomes,", "leaked, 16–128 articles each", "about 28M tokens read,", "under 0.01% of all training"], True),
        ("3  Test both models", ["original and trained model,", "same 2,400 test events", "paraphrase and question", "prompts, never seen in", "training for these events"], False),
        ("4  Compare", ["contradicting events only", "\u0394 = agreement on leaked", "minus non-leaked events", "original vs trained;", "t-tests over 5 seeds"], False),
    ]
    W, gap, y0, h = 22.8, 2.4, 4.2, 19.6
    xs = [0.6 + i * (W + gap) for i in range(4)]
    for x, (title, lines, main) in zip(xs, boxes):
        ax.add_patch(FancyBboxPatch((x, y0), W, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="#e7f1fb" if main else "white", ec="#257de0" if main else GRID,
                                    lw=1.2 if main else 0.8))
        ax.text(x + 1.2, y0 + h - 2.6, title, fontsize=8, fontweight="bold", color=INK, va="center")
        for j, l in enumerate(lines):
            ax.text(x + 1.2, y0 + h - 6.0 - 2.8 * j, l, fontsize=6.5, color=INK if j < 3 else QUIET, va="center")
    for i in range(3):
        ax.annotate("", xy=(xs[i + 1] - 0.3, y0 + h / 2), xytext=(xs[i] + W + 0.3, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=0.8))
    c0, c2 = xs[0] + W / 2, xs[2] + W / 2
    ax.plot([c0, c0, c2], [y0, 1.6, 1.6], color="#8a8a8a", lw=0.8, ls=(0, (3, 2)))
    ax.annotate("", xy=(c2, y0 - 0.1), xytext=(c2, 1.6), arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=0.8))
    ax.text((c0 + c2) / 2, 0.2, "original model: same prompts, no continued training", ha="center", va="bottom",
            fontsize=6.6, color=QUIET, bbox=dict(fc="white", ec="none", pad=0.6))
    save(fig, "acm_design")

# ---------------------------------------------------------------- Fig 2: size (column)
def fig_size(L):
    fig, axs = plt.subplots(1, 2, figsize=(3.33, 1.6), sharey=True)
    x = [0, 1, 2]
    for ax, (p, name) in zip(axs, PR):
        for ep, c, ls, lab in ((2.0, "#0e3d7e", "-", "pass 2"), (4.0, MUTED, (0, (3, 2)), "pass 4")):
            rows = {r["size"]: r for r in L["size"][f"{p}|{ep}"]}
            m = [rows[s]["mean"] for s in SIZES]
            lo = [rows[s]["mean"] - rows[s]["lo"] for s in SIZES]; hi = [rows[s]["hi"] - rows[s]["mean"] for s in SIZES]
            ax.errorbar(x, m, yerr=[lo, hi], color=c, ls=ls, marker="o", ms=3.5, capsize=2, lw=1.2, label=lab, zorder=3)
        zero(ax); ax.set_xticks(x, [LAB[s] for s in SIZES]); ax.set_title(name); ax.set_ylim(-10, 55)
    axs[0].set_ylabel("Leakage \u0394 (pp)"); axs[0].legend(loc="upper left")
    save(fig, "acm_size")

# ---------------------------------------------------------------- Fig 3: before vs after (full width)
def fig_before_after(BA):
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 2.7), sharey=True)
    st = [("e0", "original"), ("e2", "pass 2"), ("e4", "pass 4")]
    for i, (p, name) in enumerate(PR):
        for j, s in enumerate(SIZES):
            ax = axs[i, j]; r = next(r for r in BA if r["size"] == LAB[s] and r["pr"] == p)
            a = [r[f"A_planted_contra_{e}"] for e, _ in st]; u = [r[f"A_unplanted_contra_{e}"] for e, _ in st]
            ax.plot([0, 1, 2], u, color=MUTED, ls=(0, (3, 2)), marker="o", ms=3, label="non-leaked events")
            ax.plot([0, 1, 2], a, color="#257de0", marker="o", ms=3.5, label="leaked events")
            ax.set_xticks([0, 1, 2], [n for _, n in st]); ax.set_ylim(0, 100); ax.set_xlim(-0.3, 2.3)
            if s == "410m":
                for k in (0, 1):
                    ax.text(k + 0.1, a[k] + (-9 if k == 0 else 6), f"{a[k]:.1f}%", fontsize=7,
                            ha="left", va="center", color=INK, fontweight="bold")
            if i == 0: ax.set_title(LAB[s], fontweight="bold")
            if j == 0: ax.set_ylabel(f"{name}\n% coin-flip outcome")
    axs[0, 0].legend(loc="upper left", ncol=1)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, "acm_before_after")

# ---------------------------------------------------------------- Fig 4: dose (column)
def fig_dose(L):
    fig, axs = plt.subplots(1, 2, figsize=(3.33, 1.65), sharey=True)
    for ax, (p, name) in zip(axs, PR):
        for s in SIZES:
            rows = L["dose"][f"{p}|{s}|2.0"]; k = [r["k"] for r in rows]; m = [r["mean"] for r in rows]
            if s == "410m":
                ax.fill_between(k, [r["lo"] for r in rows], [r["hi"] for r in rows], color=COL[s], alpha=0.13, lw=0)
            ax.plot(k, m, color=COL[s], marker=MK[s], ms=2.8, label=LAB[s])
        zero(ax); ax.set_title(name); ax.set_xticks([16, 48, 80, 112, 128][:4] + [128]); ax.set_ylim(-10, 55)
        ax.set_xlabel("leak articles per event (k)")
    axs[0].set_ylabel("Leakage \u0394 (pp)"); below(fig, axs[0])
    save(fig, "acm_dose")

# ---------------------------------------------------------------- Fig 5: through training (column)
def fig_pass(L):
    fig, axs = plt.subplots(1, 2, figsize=(3.33, 1.65), sharey=True)
    for ax, (p, name) in zip(axs, PR):
        for s in SIZES:
            rows = L["pass"][f"{p}|{s}"]; e = [r["epoch"] for r in rows]; m = [r["mean"] for r in rows]
            if s == "410m":
                ax.fill_between(e, [r["lo"] for r in rows], [r["hi"] for r in rows], color=COL[s], alpha=0.13, lw=0)
            ax.plot(e, m, color=COL[s], marker=MK[s], ms=2.6, label=LAB[s])
        ax.axvline(2.0, color="#8a8a8a", lw=0.6, ls=":"); zero(ax); ax.set_title(name); ax.set_ylim(-10, 60)
        ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xlabel("passes over the corpus")
    axs[0].set_ylabel("Leakage \u0394 (pp)"); below(fig, axs[0])
    save(fig, "acm_pass")

# ---------------------------------------------------------------- Fig 6: firm spillover (column)
def fig_firm(FR):
    """Unplanted events of firms with other leaked events: log-odds lean toward the firm's leaked direction,
    original pretrained model vs trained model (pass 2), per size. Bars: mean of 5 runs; error bars: 95% t-interval.
    Data: paper/firm_raw.json (scripts/firm_raw.py)."""
    fig, axs = plt.subplots(1, 2, figsize=(3.33, 1.6), sharey=True)
    w = 0.38
    bars = [("e0", "original model", MUTED), ("e2", "trained model (pass 2)", "#257de0")]
    for ax, (p, name) in zip(axs, PR):
        for k, (e, lab, c) in enumerate(bars):
            rows = [next(r for r in FR["rows"] if r["size"] == s and r["prompt"] == p) for s in SIZES]
            xs = [i + (k - 0.5) * w for i in range(len(SIZES))]
            m = [r[e]["mean"] for r in rows]
            lo = [r[e]["mean"] - r[e]["lo"] for r in rows]; hi = [r[e]["hi"] - r[e]["mean"] for r in rows]
            ax.bar(xs, m, w * 0.92, color=c, label=lab, yerr=[lo, hi],
                   error_kw=dict(lw=0.7, capsize=1.6, ecolor="#555555"), zorder=3)
        zero(ax); ax.set_xticks(range(len(SIZES)), [LAB[s] for s in SIZES]); ax.set_title(name)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("lean toward firm (nats)"); below(fig, axs[0])
    save(fig, "acm_firm")

# ---------------------------------------------------------------- learning rate (column)
def fig_lr(LR):
    """Learning-rate tuning runs (one run per rate, seed 102): leakage after pass 2 at each size's three rates.
    One panel per size; bars: paraphrase and question; * = rate used in the main runs. Data: paper/lr_effect.json."""
    chosen = {"70m": 3e-4, "160m": 6e-5, "410m": 3e-5}
    def lab(x, s):
        m, e = f"{x:.0e}".split("e")
        return f"{int(float(m))}e{int(e)}" + ("*" if abs(x - chosen[s]) < 1e-12 else "")
    fig, axs = plt.subplots(1, 3, figsize=(3.33, 1.6), sharey=True)
    w = 0.38
    for ax, s in zip(axs, SIZES):
        rows = sorted([r for r in LR if r["size"] == LAB[s] and r["epoch"] == 2.0], key=lambda r: r["lr"])
        for k, (p, name) in enumerate(PR):
            xs = [i + (k - 0.5) * w for i in range(len(rows))]
            ax.bar(xs, [r[f"{p}_delta"] for r in rows], w * 0.92, color="#257de0" if k == 0 else "#9dc8f7",
                   label=name, zorder=3)
        zero(ax); ax.set_title(LAB[s], fontweight="bold"); ax.grid(axis="x", visible=False)
        ax.set_xticks(range(len(rows)), [lab(r["lr"], s) for r in rows], fontsize=6)
        ax.set_ylim(-10, 50)
    axs[0].set_ylabel("Leakage \u0394 (pp), pass 2"); axs[1].set_xlabel("learning rate")
    below(fig, axs[0])
    save(fig, "acm_lr")

L = J("lines.json"); BA = J("before_after.json"); LRD = J("lr_effect.json")
FR = J("firm_raw.json")
fig_design(); fig_size(L); fig_before_after(BA); fig_dose(L); fig_pass(L); fig_firm(FR); fig_lr(LRD)
print("wrote", sorted(f for f in os.listdir(f"{P}/figs") if f.startswith("acm_")))
