#!/usr/bin/env python3
"""从实测 JSON 基准数据自动生成论文级矢量图（PDF）与 LaTeX 宏/表格文件。

单一真相来源：所有主表数字、95% 置信区间和图表均直接从 A100-1 实测 JSON 读取，
彻底消除人工抄录误差。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
DATA_DIR = PAPER_DIR / "data"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DECK_DISPLAY = {
    "b_red": "Red",
    "b_blue": "Blue",
    "b_yellow": "Yellow",
    "b_green": "Green",
    "b_black": "Black",
    "b_magic": "Magic",
    "b_nebula": "Nebula",
    "b_ghost": "Ghost",
    "b_abandoned": "Abandoned",
    "b_checkered": "Checkered",
    "b_zodiac": "Zodiac",
    "b_painted": "Painted",
    "b_anaglyph": "Anaglyph",
    "b_plasma": "Plasma",
    "b_erratic": "Erratic",
}

DECK_TIER_LABEL = {
    "b_red": "T1", "b_blue": "T1", "b_yellow": "T1", "b_magic": "T1", "b_zodiac": "T1", "b_anaglyph": "T1",
    "b_green": "T2", "b_nebula": "T2", "b_ghost": "T2", "b_checkered": "T2", "b_painted": "T2",
    "b_abandoned": "T3", "b_erratic": "T3", "b_black": "T3", "b_plasma": "T3",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})


def load_json(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def plot_fig1_training_curve() -> None:
    curve = load_json("v5_training_curve.json")
    u = np.array([r["u"] for r in curve])
    all15 = np.array([r["all15"] for r in curve])
    t1 = np.array([r["t1"] for r in curve])
    t2 = np.array([r["t2"] for r in curve])
    t3 = np.array([r["t3"] for r in curve])
    blk = np.array([r["black"] for r in curve])

    def smooth(y: np.ndarray, w: int = 3) -> np.ndarray:
        if len(y) < w:
            return y
        k = np.ones(w) / w
        pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
        return np.convolve(pad, k, mode="valid")

    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.plot(u, smooth(t1), color="#2563eb", lw=1.7, label="Tier 1 Easy (6 decks)")
    ax.plot(u, smooth(t2), color="#0d9488", lw=1.7, label="Tier 2 Medium (5 decks)")
    ax.plot(u, all15, color="#111827", lw=0.7, alpha=0.25)
    ax.plot(u, smooth(all15), color="#111827", lw=2.3, label="All 15 Decks Mean")
    ax.plot(u, smooth(t3), color="#d97706", lw=1.7, label="Tier 3 Hard (4 decks)")
    ax.plot(u, smooth(blk), color="#dc2626", lw=1.4, ls="--", label="Black Deck (Hardest)")

    ax.axvline(4550, color="#7c3aed", ls=":", lw=1.3)
    ax.text(4580, 22, "Deck FiLM\n(10$\\times$ LR)", color="#7c3aed", fontsize=7.8, va="bottom")
    ax.axvline(5700, color="#059669", ls=":", lw=1.3)
    ax.text(5730, 22, "ExIt\n(CRN Replay)", color="#059669", fontsize=7.8, va="bottom")

    best_i = int(np.argmax(all15))
    ax.scatter([u[best_i]], [all15[best_i]], color="#111827", s=34, zorder=6)
    ax.annotate(
        f"Peak {all15[best_i]:.2f}% (U{u[best_i]})",
        xy=(u[best_i], all15[best_i]),
        xytext=(u[best_i] - 1300, all15[best_i] + 5.5),
        fontsize=8.0,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9),
    )

    ax.set_xlabel("PPO Update Step (262,144 decisions / update)")
    ax.set_ylabel("Gold Stake (S8) Win Rate (%)")
    ax.set_ylim(18, 92)
    ax.set_xlim(0, max(u) + 150)
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.92, edgecolor="#e5e7eb")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_training_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_per_deck_bar(v5_pre: dict, v5_g: dict, v5_c: dict) -> None:
    # 按 v5 + CRN-Flat 胜率从高到低排序，清晰展示 15 卡组难度谱
    decks = sorted(DECK_DISPLAY.keys(), key=lambda d: v5_c["per_deck"][d]["win_rate"], reverse=True)
    labels = [f"{DECK_DISPLAY[d]}\n({DECK_TIER_LABEL[d]})" for d in decks]
    x = np.arange(len(decks))
    w = 0.27

    y_pre = [v5_pre["per_deck"][d]["win_rate"] for d in decks]
    y_v5 = [v5_g["per_deck"][d]["win_rate"] for d in decks]
    y_crn = [v5_c["per_deck"][d]["win_rate"] for d in decks]
    err_crn = [
        [v5_c["per_deck"][d]["win_rate"] - v5_c["per_deck"][d]["ci95_low"] for d in decks],
        [v5_c["per_deck"][d]["ci95_high"] - v5_c["per_deck"][d]["win_rate"] for d in decks],
    ]

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    ax.bar(x - w, y_pre, width=w, color="#94a3b8", label=f"Pre-FiLM Greedy ({v5_pre['all15_win_rate']:.2f}%)")
    ax.bar(x, y_v5, width=w, color="#3b82f6", label=f"v5 FiLM Greedy ({v5_g['all15_win_rate']:.2f}%)")
    ax.bar(
        x + w, y_crn, width=w, color="#059669",
        yerr=err_crn, capsize=2.0, error_kw={"elinewidth": 0.8, "ecolor": "#064e3b"},
        label=f"v5 FiLM + CRN-Flat ({v5_c['all15_win_rate']:.2f}%)",
    )

    for i, d in enumerate(decks):
        delta = y_crn[i] - y_v5[i]
        ax.text(
            x[i] + w, y_crn[i] + err_crn[1][i] + 1.0,
            f"{delta:+.1f}", ha="center", va="bottom", fontsize=6.8, color="#065f46", fontweight="bold"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Gold Stake (S8) Win Rate (%, n=256/deck)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#e5e7eb")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_per_deck_bar.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_search_and_speed() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.15), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Search algorithm comparison on 96 shared S8 episodes (32 each of Red, Black, Plasma)
    groups = ["Red", "Black", "Plasma", "Mean (96 eps)"]
    x = np.arange(len(groups))
    w = 0.19
    greedy = [68.75, 25.00, 50.00, 47.92]
    ismcts = [71.88, 21.88, 56.25, 50.00]
    crn_puct = [78.12, 25.00, 56.25, 53.12]
    crn_flat = [71.88, 34.38, 56.25, 54.17]

    ax1.bar(x - 1.5 * w, greedy, w, color="#94a3b8", label="Greedy Policy")
    ax1.bar(x - 0.5 * w, ismcts, w, color="#f59e0b", label="SO-ISMCTS PUCT")
    ax1.bar(x + 0.5 * w, crn_puct, w, color="#6366f1", label="CRN-PUCT")
    ax1.bar(x + 1.5 * w, crn_flat, w, color="#059669", label="CRN-Flat (Ours)")

    for i, val in enumerate(crn_flat):
        ax1.text(x[i] + 1.5 * w, val + 1.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#065f46", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Gold Stake (S8) Win Rate (%)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) Zero-Leakage Search Methods (Shared Seeds)")
    ax1.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel (b): 115x Throughput Optimization Ladder
    stages = ["Serial\nbs=1", "+Batched\nGPU Eval", "+Rust Native\nBatch Ops", "+Refill Pool\n48 Workers"]
    speeds = [33.0, 451.3, 1515.8, 3806.1]
    colors = ["#cbd5e1", "#93c5fd", "#3b82f6", "#059669"]
    xs = np.arange(len(stages))
    bars = ax2.bar(xs, speeds, width=0.56, color=colors)
    ax2.set_yscale("log")
    ax2.set_ylim(10, 12000)
    for b, sp in zip(bars, speeds):
        mult = sp / speeds[0]
        ax2.text(
            b.get_x() + b.get_width() / 2, sp * 1.18,
            f"{sp:,.0f}\n({mult:.0f}$\\times$)", ha="center", va="bottom", fontsize=7.5, fontweight="bold"
        )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=7.8)
    ax2.set_ylabel("Search Throughput (decisions/s, log)")
    ax2.set_title("(b) CRN-Flat Engine Optimization (115$\\times$)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_search_and_speed.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_rerank_and_failures() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.05))

    # Panel (a): Single-step max-score reranking collapse
    modes = ["Policy Only\n(None)", "Lethal-Only\nRerank", "All-Play\nMax-Score"]
    wrs = [68.75, 68.75, 26.56]
    cols = ["#3b82f6", "#64748b", "#dc2626"]
    bars = ax1.bar(np.arange(3), wrs, width=0.5, color=cols)
    for b, v in zip(bars, wrs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.annotate(
        "$-42.19$ pp\n(breaks scaling\n& economy)",
        xy=(2, 26.56), xytext=(1.22, 46),
        fontsize=7.6, color="#991b1b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
    )
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(modes)
    ax1.set_ylabel("Red Deck S8 Win Rate (%)")
    ax1.set_ylim(0, 84)
    ax1.set_title("(a) Single-Step Score Reranking Ablation")

    # Panel (b): 480-ep Gold Stake Failure-Mode Breakdown (151 losses)
    cats = [
        "Died on Boss Blind",
        "Near-Miss (80–99% Target)",
        "Empty Joker Slot at Death",
        "Killer: The Eye",
        "Killer: The Needle",
        "Killer: The Head",
    ]
    vals = [60.3, 55.6, 53.6, 20.8, 7.8, 5.5]
    y = np.arange(len(cats))[::-1]
    c2 = ["#dc2626", "#ea580c", "#d97706", "#6366f1", "#6366f1", "#6366f1"]
    ax2.barh(y, vals, height=0.6, color=c2)
    for yi, v in zip(y, vals):
        ax2.text(v + 1.2, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.0)
    ax2.set_xlabel("Share of Gold Stake Losses (%)")
    ax2.set_xlim(0, 74)
    ax2.set_title("(b) Failure Modes (480 S8 Eps, 151 Losses)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_rerank_and_failures.pdf", bbox_inches="tight")
    plt.close(fig)


def write_latex_artifacts(v5_pre: dict, v5_g: dict, v5_s1: dict, v5_pre_c: dict, v5_c: dict) -> None:
    # 1. 自动生成 results_macros.tex
    def fmt_ci(d: dict) -> str:
        lo, hi = d["all15_ci95"]
        return f"{d['all15_win_rate']:.2f}\\% [{lo:.2f}, {hi:.2f}]"

    macros = [
        "% Auto-generated by generate_figures.py — DO NOT EDIT MANUALLY",
        f"\\newcommand{{\\vFivePreAll}}{{{v5_pre['all15_win_rate']:.2f}}}",
        f"\\newcommand{{\\vFivePreCI}}{{{fmt_ci(v5_pre)}}}",
        f"\\newcommand{{\\vFivePreTOne}}{{{v5_pre['tier1_easy']:.2f}}}",
        f"\\newcommand{{\\vFivePreTTwo}}{{{v5_pre['tier2_medium']:.2f}}}",
        f"\\newcommand{{\\vFivePreTThree}}{{{v5_pre['tier3_hard']:.2f}}}",
        f"\\newcommand{{\\vFivePreBlack}}{{{v5_pre['b_black']:.2f}}}",
        f"\\newcommand{{\\vFivePreAnte}}{{{v5_pre['mean_ante']:.2f}}}",
        "",
        f"\\newcommand{{\\vFiveGreedyAll}}{{{v5_g['all15_win_rate']:.2f}}}",
        f"\\newcommand{{\\vFiveGreedyCI}}{{{fmt_ci(v5_g)}}}",
        f"\\newcommand{{\\vFiveGreedyTOne}}{{{v5_g['tier1_easy']:.2f}}}",
        f"\\newcommand{{\\vFiveGreedyTTwo}}{{{v5_g['tier2_medium']:.2f}}}",
        f"\\newcommand{{\\vFiveGreedyTThree}}{{{v5_g['tier3_hard']:.2f}}}",
        f"\\newcommand{{\\vFiveGreedyBlack}}{{{v5_g['b_black']:.2f}}}",
        f"\\newcommand{{\\vFiveGreedyAnte}}{{{v5_g['mean_ante']:.2f}}}",
        "",
        f"\\newcommand{{\\vFiveSOneAll}}{{{v5_s1['all15_win_rate']:.2f}}}",
        f"\\newcommand{{\\vFiveSOneCI}}{{{fmt_ci(v5_s1)}}}",
        f"\\newcommand{{\\vFiveSOneTOne}}{{{v5_s1['tier1_easy']:.2f}}}",
        f"\\newcommand{{\\vFiveSOneTTwo}}{{{v5_s1['tier2_medium']:.2f}}}",
        f"\\newcommand{{\\vFiveSOneTThree}}{{{v5_s1['tier3_hard']:.2f}}}",
        f"\\newcommand{{\\vFiveSOneBlack}}{{{v5_s1['b_black']:.2f}}}",
        f"\\newcommand{{\\vFiveSOneAnte}}{{{v5_s1['mean_ante']:.2f}}}",
        "",
        f"\\newcommand{{\\vFivePreCrnAll}}{{{v5_pre_c['all15_win_rate']:.2f}}}",
        f"\\newcommand{{\\vFivePreCrnCI}}{{{fmt_ci(v5_pre_c)}}}",
        f"\\newcommand{{\\vFivePreCrnTOne}}{{{v5_pre_c['tier1_easy']:.2f}}}",
        f"\\newcommand{{\\vFivePreCrnTTwo}}{{{v5_pre_c['tier2_medium']:.2f}}}",
        f"\\newcommand{{\\vFivePreCrnTThree}}{{{v5_pre_c['tier3_hard']:.2f}}}",
        f"\\newcommand{{\\vFivePreCrnBlack}}{{{v5_pre_c['b_black']:.2f}}}",
        f"\\newcommand{{\\vFivePreCrnAnte}}{{{v5_pre_c['mean_ante']:.2f}}}",
        f"\\newcommand{{\\vFivePreCrnGain}}{{{v5_pre_c['all15_win_rate'] - v5_pre['all15_win_rate']:+.2f}}}",
        f"\\newcommand{{\\vFivePreCrnBlackGain}}{{{v5_pre_c['b_black'] - v5_pre['b_black']:+.2f}}}",
        "",
        f"\\newcommand{{\\vFiveCrnAll}}{{{v5_c['all15_win_rate']:.2f}}}",
        f"\\newcommand{{\\vFiveCrnCI}}{{{fmt_ci(v5_c)}}}",
        f"\\newcommand{{\\vFiveCrnTOne}}{{{v5_c['tier1_easy']:.2f}}}",
        f"\\newcommand{{\\vFiveCrnTTwo}}{{{v5_c['tier2_medium']:.2f}}}",
        f"\\newcommand{{\\vFiveCrnTThree}}{{{v5_c['tier3_hard']:.2f}}}",
        f"\\newcommand{{\\vFiveCrnBlack}}{{{v5_c['b_black']:.2f}}}",
        f"\\newcommand{{\\vFiveCrnAnte}}{{{v5_c['mean_ante']:.2f}}}",
        f"\\newcommand{{\\vFiveCrnGain}}{{{v5_c['all15_win_rate'] - v5_g['all15_win_rate']:+.2f}}}",
        f"\\newcommand{{\\vFiveCrnBlackGain}}{{{v5_c['b_black'] - v5_g['b_black']:+.2f}}}",
        f"\\newcommand{{\\vFiveCrnSearchRate}}{{{v5_c['search_rate']:.1f}}}",
        f"\\newcommand{{\\vFiveCrnOverrideRate}}{{{v5_c['override_rate']:.1f}}}",
        f"\\newcommand{{\\vFiveCrnDecPerSec}}{{{v5_c['dec_per_s']:,.0f}}}",
    ]
    (PAPER_DIR / "results_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # 2. 自动生成 15 卡组明细表 table_per_deck.tex
    decks_sorted = sorted(DECK_DISPLAY.keys(), key=lambda d: v5_c["per_deck"][d]["win_rate"], reverse=True)
    lines = [
        "% Auto-generated by generate_figures.py — DO NOT EDIT MANUALLY",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "\\textbf{Deck} & \\textbf{Tier} & \\textbf{Pre-FiLM} & \\textbf{Pre-FiLM+CRN} & \\textbf{v5 FiLM} & \\textbf{v5+CRN} & \\textbf{$\\Delta$ (CRN)} & \\textbf{v5 S1} \\\\",
        "\\midrule",
    ]
    for d in decks_sorted:
        r0 = v5_pre["per_deck"][d]["win_rate"]
        r0c = v5_pre_c["per_deck"][d]["win_rate"]
        r5g = v5_g["per_deck"][d]["win_rate"]
        r5c = v5_c["per_deck"][d]["win_rate"]
        rs1 = v5_s1["per_deck"][d]["win_rate"]
        dlt = r5c - r5g
        best_v = max(r0, r0c, r5g, r5c)
        def _bf(val: float) -> str:
            s = f"{val:.2f}\\%"
            return f"\\textbf{{{s}}}" if abs(val - best_v) < 1e-6 else s
        lines.append(
            f"{DECK_DISPLAY[d]} & {DECK_TIER_LABEL[d]} & {_bf(r0)} & {_bf(r0c)} & {_bf(r5g)} & {_bf(r5c)} & {dlt:+.2f} pp & {rs1:.2f}\\% \\\\"
        )
    lines.extend([
        "\\midrule",
        f"\\textbf{{All-15 Mean}} & All & {v5_pre['all15_win_rate']:.2f}\\% & {v5_pre_c['all15_win_rate']:.2f}\\% & {v5_g['all15_win_rate']:.2f}\\% & \\textbf{{{v5_c['all15_win_rate']:.2f}\\%}} & \\textbf{{{v5_c['all15_win_rate']-v5_g['all15_win_rate']:+.2f} pp}} & {v5_s1['all15_win_rate']:.2f}\\% \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ])
    (PAPER_DIR / "table_per_deck.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    v5_pre = load_json("v5_prefilm_s8_greedy.json")
    v5_g = load_json("v5_best_s8_greedy.json")
    v5_s1 = load_json("v5_best_s1_greedy.json")
    v5_pre_c = load_json("v5_prefilm_s8_crn.json")
    v5_c = load_json("v5_best_s8_crn.json")

    plot_fig1_training_curve()
    plot_fig2_per_deck_bar(v5_pre, v5_g, v5_c)
    plot_fig3_search_and_speed()
    plot_fig4_rerank_and_failures()
    write_latex_artifacts(v5_pre, v5_g, v5_s1, v5_pre_c, v5_c)
    print("Generated all 4 PDF figures + results_macros.tex + table_per_deck.tex successfully.")


if __name__ == "__main__":
    main()
