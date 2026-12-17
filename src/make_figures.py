"""
make_figures.py
===============
Draws every figure used in the README.

    python src/make_figures.py

Figures 1-3 are REDRAWN from numbers printed in the paper (text, tables and
figure labels). No image from the paper is copied. Figure 4 plots our own toy
experiment from results/toy_results.json (run train_toy.py first).
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scaling_laws import PAPER_EXPONENTS, data_exponent

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 160,
})


def hbar(ax, labels, values, highlight=(), fmt="{:.2f}", xlim=None, title=""):
    y = np.arange(len(labels))[::-1]
    colors = [ORANGE if i in highlight else BLUE for i in range(len(labels))]
    ax.barh(y, values, color=colors, height=0.62)
    for yi, v in zip(y, values):
        ax.text(v, yi, "  " + fmt.format(v), va="center", color=INK)
    ax.set_yticks(y, labels, color=INK)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_title(title)


def fig1_stacking():
    steps = ["Shared FFN + SD-VAE\n(Transfusion-style)", "+ modality-specific FFN", "+ SigLIP 2 encoder (RAE)", "+ MoE instead of dense"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2))
    hbar(a, steps, [15.93, 15.13, 15.06, 12.49], highlight=[3], xlim=(10, 17), title="Text perplexity on DCLM (lower is better)")
    hbar(b, steps + ["+ x-prediction"], [0.45, 0.47, 0.57, 0.63, 0.65], highlight=[2], xlim=(0.3, 0.72), title="DPG-Bench score (higher is better)")
    a.set_xlabel("axis starts at 10"); b.set_xlabel("axis starts at 0.3")
    fig.suptitle("Each row adds one design choice (paper Sec. 6.3, equal FLOPs). Orange = largest single gain.", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(); fig.savefig(FIG / "fig1_stacking.png", bbox_inches="tight"); plt.close(fig)


def fig2_synergy():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4))
    hbar(a, ["VQA 20B only", "+ Video 80B", "+ Image-text 80B", "+ Text 80B", "VQA 100B only"], [34.6, 36.1, 36.9, 37.9, 35.7],
         highlight=[4], fmt="{:.1f}", xlim=(30, 39.5), title="Average VQA accuracy, % (higher is better)")
    hbar(b, ["Navigation 50B only", "+ Image-text 50B", "+ Text 50B", "+ Text-action video 50B", "+ Video 50B", "Navigation 100B only"],
         [1.974, 1.801, 1.657, 1.448, 1.410, 1.669], highlight=[5], fmt="{:.3f}", xlim=(0, 2.3),
         title="Navigation planning error, ATE (lower is better)")
    a.set_xlabel("axis starts at 30")
    fig.suptitle("General data vs. more in-domain data (paper Figs. 7 and 8). Orange = spend the whole budget in-domain.", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(); fig.savefig(FIG / "fig2_synergy.png", bbox_inches="tight"); plt.close(fig)


def fig3_scaling():
    n = np.logspace(0, 3, 50)                       # 1B .. 1T, relative to a 1B model
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    for arch, ls in [("dense", "-"), ("moe", "--")]:
        for mod, col in [("language", BLUE), ("vision", ORANGE)]:
            a.loglog(n, n ** data_exponent(*PAPER_EXPONENTS[arch][mod]), ls, color=col, lw=2)
    a.set_title("Tokens wanted, relative to a 1B model")
    a.set_xticks([1, 10, 100, 1000], ["1B", "10B", "100B", "1T"])
    for txt, yv, col in [("vision, MoE", 1000 ** 1.778, ORANGE), ("vision, dense", 1000 ** 1.703, ORANGE),
                         ("language, MoE", 1000 ** 1.439, BLUE), ("language, dense", 1000 ** 1.128, BLUE)]:
        a.text(1150, yv * (1.9 if "MoE" in txt and "vision" in txt else 0.75 if "dense" in txt and "vision" in txt else 1), txt, color=INK, va="center", fontsize=9.5)
    a.set_xlim(1, 12000); a.set_xlabel("model size (solid = dense, dashed = MoE)")
    for arch, col, lab in [("dense", ORANGE, "Dense"), ("moe", BLUE, "MoE")]:
        e = PAPER_EXPONENTS[arch]
        g = data_exponent(*e["vision"]) - data_exponent(*e["language"])
        b.loglog(n, n ** g, color=col, lw=2)
        b.text(1150, 1000 ** g, f"{lab}: N^{g:.2f}", color=INK, va="center", fontsize=9.5)
        for s in (100, 1000):
            b.plot(s, s ** g, "o", color=col, ms=7, mec="white", mew=1.5)
            b.annotate(f"{s ** g:.0f}x" if s ** g >= 10 else f"{s ** g:.1f}x", (s, s ** g), xytext=(-6, 8), textcoords="offset points", ha="right", color=INK, fontsize=9.5)
    b.set_title("Growth of the vision : language data ratio")
    b.set_xticks([1, 10, 100, 1000], ["1B", "10B", "100B", "1T"]); b.set_xlim(1, 9000); b.set_ylim(1, 200)
    b.set_xlabel("model size (active parameters for MoE)")
    fig.suptitle("Derived from the paper's fitted exponents (Figs. 10, 12). MoE curves are our extension of the paper's arithmetic; all values extrapolate.",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(); fig.savefig(FIG / "fig3_scaling.png", bbox_inches="tight"); plt.close(fig)


def fig4_toy():
    path = ROOT / "results" / "toy_results.json"
    if not path.exists():
        print("results/toy_results.json not found - run train_toy.py first; skipping fig4"); return
    res = json.loads(path.read_text())
    names = {"shared": "Shared FFN", "modality": "Modality-specific", "moe": "MoE (16 experts, top-4)"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, key, title in [(axes[0], "lm", "Held-out LM loss (lower = better)"), (axes[1], "flow", "Held-out flow loss (lower = better)")]:
        for i, ffn in enumerate(names):
            v = np.array([r[key] for r in res["runs"][ffn]])
            ax.plot(v, np.full_like(v, -i) + np.linspace(-0.12, 0.12, len(v)), "o", color=BLUE, ms=7, mec="white", mew=1.5)
            ax.plot([v.mean()] * 2, [-i - 0.3, -i + 0.3], color=INK, lw=2)
            ax.text(v.max(), -i + 0.32, f"mean {v.mean():.4f}", ha="right", fontsize=9, color=MUTED)
        ax.set_yticks([0, -1, -2], names.values(), color=INK); ax.tick_params(axis="y", length=0)
        ax.set_ylim(-2.6, 0.7); ax.set_title(title); ax.spines["left"].set_visible(False)
    scores = np.array([s for r in res["runs"]["moe"] for layer in r["specialization"] for s in layer])
    ax = axes[2]
    bins = np.linspace(-1, 1, 21)
    for lo, hi, col in [(-1, -0.5, ORANGE), (-0.5, 0.5, GRAY), (0.5, 1, BLUE)]:
        sel = scores[(scores >= lo) & (scores <= hi)] if hi == 1 else scores[(scores >= lo) & (scores < hi)]
        ax.hist(sel, bins=bins, color=col, rwidth=0.9)
    nT, nV = int((scores > 0.5).sum()), int((scores < -0.5).sum())
    ax.set_title("MoE expert specialization S")
    ax.set_xlabel(f"vision ({nV})   |   multimodal ({len(scores) - nT - nV})   |   text ({nT})")
    ax.set_ylabel("experts")
    fig.suptitle(f"Our toy experiment (synthetic data, ~50-80k parameters, {len(res['runs']['moe'])} seeds, {res['steps']} steps). Dots are seeds, bar is the mean.",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(); fig.savefig(FIG / "fig4_toy.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig1_stacking(); fig2_synergy(); fig3_scaling(); fig4_toy()
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))
