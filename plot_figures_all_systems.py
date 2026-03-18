#!/usr/bin/env python3
"""
Publication-quality figures for alignment pipeline experiments — all four systems.

Figures produced:
  1. Alignment score degradation curves (score_mean ± score_std per band)
  2. Coverage degradation curves (coverage_mean ± coverage_std per band)
  3. Coverage vs quality scatter (system × band, 12 points)
  4. Per-document score distributions (3×4 box + strip grid)

Systems included: DocAlign, DocAlign-NoFilter, Vecalign, Baseline.
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths relative to this script's location ─────────────────────────────────

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Global rcParams — single source of truth for all figures ──────────────────

mpl.rcParams.update({
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.labelsize":     11,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "legend.fontsize":    10,
    "axes.linewidth":     0.8,
    "lines.linewidth":    1.8,
    "lines.markersize":   7,
    "font.family":        "DejaVu Sans",
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})

def save_fig(fig: plt.Figure, stem: str) -> None:
    """Save figure as both PDF and PNG, then close it."""
    for ext in ("pdf", "png"):
        path = os.path.join(FIGURES_DIR, f"{stem}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved → {path}")
    plt.close(fig)

# ── Load data ─────────────────────────────────────────────────────────────────

BASE = os.path.join(SCRIPT_DIR, "metrics")
auto    = pd.read_csv(f"{BASE}/automatic_metrics.csv")
per_doc = pd.read_csv(f"{BASE}/per_document_metrics.csv")

SYSTEMS = ["DocAlign", "DocAlign-NoFilter", "Vecalign", "Baseline"]

# Filter to the four systems
auto    = auto[auto["system"].isin(SYSTEMS)].copy()
per_doc = per_doc[per_doc["system"].isin(SYSTEMS)].copy()

# Normalise band column: "band1" → 1
auto["band_int"] = auto["band"].str.replace("band", "").astype(int)

BAND_LABELS = {1: "Parallel", 2: "Moderate", 3: "Comparable"}
BAND_INTS   = [1, 2, 3]

# ── Colour and marker assignments ────────────────────────────────────────────
# tab10: fixed indices keep colours consistent across all figures.

_tab10 = plt.get_cmap("tab10")
SYSTEM_COLOUR = {
    "DocAlign":          _tab10(0),   # blue
    "DocAlign-NoFilter": _tab10(3),   # red
    "Vecalign":          _tab10(1),   # orange
    "Baseline":          _tab10(2),   # green
}

# Abbreviated labels for scatter annotations
SYSTEM_ABBREV = {
    "DocAlign":          "DA",
    "DocAlign-NoFilter": "DNF",
    "Vecalign":          "VA",
    "Baseline":          "BL",
}

# Band markers: circle / square / triangle_up
BAND_MARKER = {1: "o", 2: "s", 3: "^"}

# ── Figure 1 & 2: Degradation curves (shared helper) ─────────────────────────

def plot_degradation(
    y_col: str,
    err_col: str,
    ylabel: str,
    title: str,
    stem: str,
) -> None:
    """
    Line plot of a summary metric across bands (1→3) per system, with ±1 std
    error bars. Reads from the aggregated automatic_metrics.csv.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    x = np.array(BAND_INTS)

    for system in SYSTEMS:
        row = auto[auto["system"] == system].sort_values("band_int")
        y   = row[y_col].values
        err = row[err_col].values

        ax.errorbar(
            x, y, yerr=err,
            label=system,
            color=SYSTEM_COLOUR[system],
            marker="o",
            capsize=4,
            capthick=1.2,
            elinewidth=1.0,
        )

    ax.set_xticks(BAND_INTS)
    ax.set_xticklabels([BAND_LABELS[b] for b in BAND_INTS])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Parallelism Band")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)

    fig.tight_layout()
    save_fig(fig, stem)


# Figure 1 — Alignment score
plot_degradation(
    y_col   = "score_mean",
    err_col = "score_std",
    ylabel  = "Alignment Score",
    title   = "Alignment Score by Parallelism Band",
    stem    = "fig1_score_degradation_all",
)

# Figure 2 — Coverage
plot_degradation(
    y_col   = "coverage_mean",
    err_col = "coverage_std",
    ylabel  = "Coverage",
    title   = "Coverage by Parallelism Band",
    stem    = "fig2_coverage_degradation_all",
)

# ── Figure 3: Coverage vs quality scatter ────────────────────────────────────

fig3, ax3 = plt.subplots(figsize=(7, 5))

for system in SYSTEMS:
    for band in BAND_INTS:
        row = auto[(auto["system"] == system) & (auto["band_int"] == band)]
        if row.empty:
            continue

        x_val = row["coverage_mean"].values[0]
        y_val = row["score_mean"].values[0]

        ax3.scatter(
            x_val, y_val,
            color=SYSTEM_COLOUR[system],
            marker=BAND_MARKER[band],
            s=80,
            zorder=3,
        )

        ax3.annotate(
            f"{SYSTEM_ABBREV[system]} B{band}",
            xy=(x_val, y_val),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8.5,
            color=SYSTEM_COLOUR[system],
        )

# Legend: one entry per system (colour) + one per band (marker shape)
sys_handles = [
    mpatches.Patch(color=SYSTEM_COLOUR[s], label=s) for s in SYSTEMS
]
band_handles = [
    plt.Line2D(
        [0], [0],
        marker=BAND_MARKER[b], color="grey",
        linestyle="None", markersize=7,
        label=f"Band {b} ({BAND_LABELS[b]})",
    )
    for b in BAND_INTS
]

ax3.legend(
    handles=sys_handles + band_handles,
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    borderaxespad=0,
    framealpha=0.9,
    fontsize=9,
)

ax3.set_xlabel("Coverage")
ax3.set_ylabel("Alignment Score")
ax3.set_title("Coverage–Quality Trade-off by System and Band")

ax3.set_axisbelow(True)
ax3.grid(color="lightgrey", linewidth=0.6)
ax3.margins(0.12)

fig3.tight_layout()
save_fig(fig3, "fig3_coverage_quality_scatter_all")

# ── Figure 4: 3×4 box + jittered strip plots ─────────────────────────────────

# Layout: rows = bands, columns = systems
fig4, axes = plt.subplots(
    nrows=3, ncols=4,
    figsize=(13, 8),
    sharey=True,
    sharex=False,
)

rng = np.random.default_rng(seed=42)

for row_idx, band in enumerate(BAND_INTS):
    for col_idx, system in enumerate(SYSTEMS):
        ax = axes[row_idx][col_idx]

        vals = per_doc[
            (per_doc["system"] == system) & (per_doc["band"] == band)
        ]["mean_score"].dropna().values

        bp = ax.boxplot(
            vals,
            positions=[0],
            widths=0.45,
            patch_artist=True,
            flierprops=dict(marker=".", markersize=3, alpha=0.4,
                            markerfacecolor=SYSTEM_COLOUR[system]),
            medianprops=dict(color="black", linewidth=1.5),
            boxprops=dict(facecolor=(*SYSTEM_COLOUR[system][:3], 0.25),
                          edgecolor=SYSTEM_COLOUR[system]),
            whiskerprops=dict(color=SYSTEM_COLOUR[system]),
            capprops=dict(color=SYSTEM_COLOUR[system]),
        )

        x_jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(
            x_jitter, vals,
            color=SYSTEM_COLOUR[system],
            alpha=0.3,
            s=9,
            zorder=2,
        )

        ax.set_title(f"Band {band} — {system}", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.tick_params(axis="x", bottom=False)

        if col_idx == 0:
            ax.set_ylabel("Score", fontsize=9)
        else:
            ax.set_ylabel("")

fig4.suptitle("Per-Document Score Distribution", fontsize=14, y=1.01)
fig4.tight_layout()
save_fig(fig4, "fig4_score_distributions_all")
