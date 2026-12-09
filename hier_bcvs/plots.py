"""Figures for a fitted model and for the simulation study."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm
from matplotlib.patches import Patch

POSITIVE, NEGATIVE = "#c0392b", "#2471a3"
METHOD_LABELS = {"hier_bcvs": "Hier-BCVS", "cloudpred": "CloudPred", "gmm_lr": "GMM + LR",
                 "oracle_lr": "Oracle LR"}
METHOD_COLORS = {"hier_bcvs": "#1f77b4", "cloudpred": "#ff7f0e", "gmm_lr": "#2ca02c",
                 "oracle_lr": "#7f7f7f"}
PRINT_STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
               "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
               "ytick.labelsize": 8, "legend.fontsize": 7, "axes.linewidth": 0.8}


def plot_cluster_summary(fitted, cluster, cell_type):
    """Cluster coefficients with 95% credible intervals beside the cell type composition of each cluster.

    cluster and cell_type hold one entry per cell: the cluster from posthoc and an annotation.
    """
    beta, sd = np.asarray(fitted["beta"]), np.asarray(fitted["beta_sd"])
    J = len(beta)
    order = np.argsort(-beta)
    lo, hi = beta - 1.96 * sd, beta + 1.96 * sd
    credible = (lo > 0) | (hi < 0)
    colour = np.where(beta > 0, POSITIVE, NEGATIVE)
    names = [f"C{j}" for j in order]

    counts = pd.crosstab(np.asarray(cell_type), np.asarray(cluster)).reindex(columns=range(J), fill_value=0)
    size = counts.sum(axis=0)
    comp = (100 * counts / size.clip(lower=1))[order]
    comp = comp.loc[comp.sum(axis=1).sort_values(ascending=False).index]

    fig = plt.figure(figsize=(17, 0.52 * J + 3.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=1.0)
    forest, heat = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])

    rows = np.arange(J)[::-1]
    for row, j in zip(rows, order):
        forest.plot([lo[j], hi[j]], [row, row], color=colour[j], lw=2.2 if credible[j] else 1.3,
                    alpha=1.0 if credible[j] else 0.6, solid_capstyle="round", zorder=2)
        forest.plot(beta[j], row, "o", ms=7, mfc=colour[j] if credible[j] else "white",
                    mec=colour[j], mew=1.6, zorder=4)
    limit = max(5.0, np.ceil(max(abs(lo.min()), abs(hi.max())) / 5.0) * 5.0)
    forest.axvline(0, color="black", lw=0.8, ls="--", zorder=1)
    forest.set_yticks(rows)
    forest.set_yticklabels(names, fontsize=10)
    forest.set_ylim(-0.7, J - 0.3)
    forest.set_xlim(-1.03 * limit, 1.03 * limit)
    forest.set_xlabel(r"cluster coefficient $\beta_j$ (posterior mean, 95% credible interval)")
    forest.grid(axis="x", lw=0.4, alpha=0.4)
    forest.spines[["top", "right"]].set_visible(False)
    forest.set_title("Cluster coefficients (filled: interval excludes 0). Right: estimate, "
                     "dominant cell type, cluster size", fontsize=9, loc="left")
    text = forest.twinx()
    text.set_ylim(forest.get_ylim())
    text.set_yticks(rows)
    text.set_yticklabels([f"{beta[j]:+.2f} [{lo[j]:.1f}, {hi[j]:.1f}]   {comp[j].idxmax()} "
                          f"({comp[j].max():.0f}%)   n={size[j]:,}" for j in order],
                         fontsize=8.5, family="monospace")
    text.tick_params(axis="y", length=0)
    text.spines[["top", "right", "left"]].set_visible(False)

    values = comp.values
    image = heat.imshow(values, aspect="auto", cmap="Blues", norm=PowerNorm(gamma=0.6, vmin=0, vmax=100))
    heat.set_xticks(np.arange(J))
    heat.set_xticklabels(names, fontsize=9)
    heat.xaxis.set_ticks_position("top")
    heat.set_yticks(np.arange(len(comp)))
    heat.set_yticklabels(comp.index, fontsize=9)
    heat.yaxis.tick_right()
    heat.tick_params(axis="y", length=0)
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            if values[r, c] >= 1:
                heat.text(c, r, f"{values[r, c]:.0f}", ha="center", va="center", fontsize=7.5,
                          color="white" if values[r, c] > 55 else "black")
    for label, j in zip(heat.get_xticklabels(), order):
        label.set_color(colour[j])
        label.set_fontweight("bold" if credible[j] else "normal")
    bar = fig.colorbar(image, ax=heat, orientation="horizontal", fraction=0.04, pad=0.03, aspect=35)
    bar.set_label("% of the cluster's cells with this annotation", fontsize=9)
    heat.set_title("Cell type composition of each cluster (columns sum to 100)",
                   fontsize=9.5, loc="left", pad=28)
    return fig


def plot_sweep(results, metric, x_col, x_label=None, y_label=None, title=None, methods=None):
    """Grouped boxplots of a metric over a simulation sweep, one box per method and setting.

    results has one row per method and replicate, with columns method, x_col and metric.
    """
    methods = [m for m in (methods or METHOD_LABELS) if (results["method"] == m).any()]
    x_values = sorted(results[x_col].unique())
    width = 0.8 / len(methods)
    with plt.rc_context(PRINT_STYLE):
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        notes = []
        for i, m in enumerate(methods):
            c = METHOD_COLORS[m]
            positions = [k + (i - (len(methods) - 1) / 2) * width for k in range(len(x_values))]
            data = [results.loc[(results["method"] == m) & (results[x_col] == v), metric].dropna().values
                    for v in x_values]
            ax.boxplot([d if len(d) else [np.nan] for d in data], positions=positions,
                       widths=0.9 * width, patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor=c, alpha=0.7, edgecolor=c),
                       medianprops=dict(color="black", linewidth=1.5),
                       whiskerprops=dict(color=c), capprops=dict(color=c),
                       flierprops=dict(marker="o", markersize=3, markerfacecolor=c,
                                       markeredgecolor=c, alpha=0.6))
            notes += [(p, d.max(), f"{d.mean():.2f}±{d.std():.2f}", c)
                      for p, d in zip(positions, data) if len(d)]
        low, high = ax.get_ylim()
        for p, top, label, c in notes:
            ax.text(p, top + 0.02 * (high - low), label, ha="center", va="bottom", fontsize=7,
                    color=c, rotation=90)
        ax.set_ylim(top=high + 0.30 * (high - low))
        ax.set_xticks(range(len(x_values)))
        ax.set_xticklabels([f"{v:g}" for v in x_values])
        ax.set_xlabel(x_label or x_col)
        ax.set_ylabel(y_label or metric)
        ax.set_title(title or "")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(handles=[Patch(facecolor=METHOD_COLORS[m], alpha=0.7, label=METHOD_LABELS[m])
                           for m in methods], loc="upper right", ncol=len(methods))
        fig.tight_layout()
    return fig
