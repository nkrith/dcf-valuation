"""
make_figures.py - figures for thesis Section 5.4 from the saved results of dcf.ai_layer.

Usage:  python results/make_figures.py results/ai
Writes fig_5_correction_steps.png and fig_5_shap_importance.png into the same folder.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"
STEPS = ["raw", "constant", "sector", "elastic_net", "boosting"]
STEP_LABELS = {"raw": "0  DCF, uncorrected", "constant": "1  Constant", "sector": "1b  Sector constant",
               "elastic_net": "2  Elastic net", "boosting": "3  Gradient boosting"}
INPUT_LABELS = {
    "start_growth": "Starting revenue growth", "roic": "Return on capital", "de_ratio": "Debt-to-equity (industry)",
    "wacc": "WACC", "reinvestment_rate": "Reinvestment rate, year 1", "tv_share": "Terminal value share",
    "sales_to_capital": "Sales-to-capital ratio", "interest_coverage": "Interest coverage",
    "beta_levered": "Levered beta (bottom-up)", "beta_unlevered": "Unlevered industry beta", "tax_rate": "Effective tax rate",
    "forecast_years": "Forecast horizon", "sector": "Sector", "cost_of_debt": "Cost of debt",
    "s2c_basis": "Source of sales-to-capital ratio", "rating_rank": "Synthetic rating", "roic_basis": "Source of return on capital",
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def correction_steps(folder: Path):
    rep = pd.read_csv(folder / "metrics_repeats.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, col, title, fmt in [(axes[0], "median_ape", "Median absolute deviation from price (%)", "{:.1f}"),
                                (axes[1], "within25", "Estimates within ±25% of price (%)", "{:.1f}")]:
        g = rep.groupby("step")[col]
        med, lo, hi = g.median().loc[STEPS], g.min().loc[STEPS], g.max().loc[STEPS]
        ypos = range(len(STEPS))[::-1]
        ax.barh(list(ypos), med.to_numpy(), height=0.5, color=BLUE)
        ax.hlines(list(ypos), lo.to_numpy(), hi.to_numpy(), color=INK, linewidth=1.0)
        for y, m, h in zip(ypos, med, hi):
            ax.text(h + 0.02 * med.max(), y, fmt.format(m), va="center", ha="left", fontsize=8.5, color=INK)
        ax.set_yticks(list(ypos))
        ax.set_yticklabels([STEP_LABELS[s] for s in STEPS])
        ax.set_xlim(0, med.max() * 1.22)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        style(ax)
    fig.tight_layout()
    fig.savefig(folder / "fig_5_correction_steps.png", dpi=300)
    plt.close(fig)


def shap_importance(folder: Path):
    imp = pd.read_csv(folder / "shap_importance.csv", index_col=0)["mean_abs_shap"]
    imp = imp[imp > 0].sort_values()
    fig, ax = plt.subplots(figsize=(6.2, 0.26 * len(imp) + 0.8))
    ax.barh([INPUT_LABELS.get(i, i) for i in imp.index], imp.to_numpy(), height=0.55, color=BLUE)
    for y, v in enumerate(imp):
        ax.text(v + 0.004, y, f"{v:.2f}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_xlim(0, imp.max() * 1.15)
    ax.set_xlabel("Mean absolute SHAP value (log points)")
    style(ax)
    fig.tight_layout()
    fig.savefig(folder / "fig_5_shap_importance.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/ai")
    correction_steps(out)
    shap_importance(out)
    print("figures written to", out)
