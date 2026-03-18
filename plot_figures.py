#!/usr/bin/env python3
"""
Publication-quality figures for alignment pipeline experiments.

Figures produced:
  1. Alignment score degradation curves (score_mean ± score_std per band)
  2. Coverage degradation curves (coverage_mean ± coverage_std per band)
  3. Coverage vs quality scatter (system × band, 9 points)
  4. Per-document score distributions (3×3 box + strip grid)

Systems included: DocAlign, Vecalign, Baseline.
DocAlign-NoFilter excluded (ablation condition, not a primary system).
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Output directory ──────────────────────────────────────────────────────────

FIGURES_DIR = "alignment-pipeline-experiments/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Global rcParams — single source of truth for all figures ──────────────────
# Set before any figure is created so every plot inherits these values.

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
    # Use a PDF-safe font — "DejaVu Sans" is always available in matplotlib
    "font.family":        "DejaVu Sans",
    # Avoid Type 3 fonts in PDF (required by some journals)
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

BASE = "alignment-pipeline-experiments/metrics"
auto    = pd.read_csv(f"{BASE}/automatic_metrics.csv")
per_doc = pd.read_csv(f"{BASE}/per_document_metrics.csv")

SYSTEMS = ["DocAlign", "Vecalign", "Baseline"]

# Filter to primary systems only
auto    = auto[auto["system"].isin(SYSTEMS)].copy()
per_doc = per_doc[per_doc["system"].isin(SYSTEMS)].copy()

# Normalise the band column: "band1" → 1  (automatic_metrics uses "bandN")
auto["band_int"] = auto["band"].str.replace("band", "").astype(int)

BAND_LABELS = {1: "Parallel", 2: "Moderate", 3: "Comparable"}
BAND_INTS   = [1, 2, 3]

# ── Colour and marker assignments ────────────────────────────────────────────
# tab10 is a colourblind-friendlier discrete palette (10 distinguishable hues).
# Assign colours by fixed index so they are consistent across all figures.

_tab10 = plt.get_cmap("tab10")
SYSTEM_COLOUR = {
    "DocAlign": _tab10(0),   # blue
    "Vecalign": _tab10(1),   # orange
    "Baseline": _tab10(2),   # green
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
    fig, ax = plt.subplots(figsize=(5.5, 4))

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

    # Move legend outside the plot area so it never occludes data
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
    stem    = "fig1_score_degradation",
)

# Figure 2 — Coverage
plot_degradation(
    y_col   = "coverage_mean",
    err_col = "coverage_std",
    ylabel  = "Coverage",
    title   = "Coverage by Parallelism Band",
    stem    = "fig2_coverage_degradation",
)

# ── Figure 3: Coverage vs quality scatter ────────────────────────────────────

fig3, ax3 = plt.subplots(figsize=(6.5, 5))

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
            zorder=3,  # draw points above grid lines
        )

        # Text label offset: nudge slightly up-right to avoid point overlap
        ax3.annotate(
            f"{system[0]}{system[-1] if system != 'Baseline' else 'B'} B{band}"
            # Abbreviated: DocAlign→DA, Vecalign→Vn, Baseline→BB → too cryptic;
            # use first chars: "DocAlign B1", but shorter:
            if False else f"{system.replace('DocAlign','DA').replace('Vecalign','VA').replace('Baseline','BL')} B{band}",
            xy=(x_val, y_val),
            xytext=(5, 5),                # pixel offset from point centre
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
    # Anchor outside the axes to the right — data spans all four corners so
    # no internal position is clear. bbox_inches='tight' in savefig captures it.
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    borderaxespad=0,
    framealpha=0.9,
    fontsize=9,
)

ax3.set_xlabel("Coverage")
ax3.set_ylabel("Alignment Score")
ax3.set_title("Coverage–Quality Trade-off by System and Band")

# Light grey grid behind everything (zorder default is 2 for axes patches)
ax3.set_axisbelow(True)
ax3.grid(color="lightgrey", linewidth=0.6)

# 10 % padding on both axes (matplotlib default is 5 %)
ax3.margins(0.12)

fig3.tight_layout()
save_fig(fig3, "fig3_coverage_quality_scatter")

# ── Figure 4: 3×3 box + jittered strip plots ──────────────────────────────────

# Layout: rows = bands, columns = systems (as requested)
fig4, axes = plt.subplots(
    nrows=3, ncols=3,
    figsize=(10, 8),
    # sharey=True gives a single shared Y axis across the entire grid
    sharey=True,
    sharex=False,
)

# Seed RNG so jitter positions are identical on every run
rng = np.random.default_rng(seed=42)

for row_idx, band in enumerate(BAND_INTS):
    for col_idx, system in enumerate(SYSTEMS):
        ax = axes[row_idx][col_idx]

        vals = per_doc[
            (per_doc["system"] == system) & (per_doc["band"] == band)
        ]["mean_score"].dropna().values

        # ── Box plot ──────────────────────────────────────────────────────
        bp = ax.boxplot(
            vals,
            positions=[0],
            widths=0.45,
            patch_artist=True,          # fill the box with colour
            # Flier (outlier) markers — make them small; strip handles outliers
            flierprops=dict(marker=".", markersize=3, alpha=0.4,
                            markerfacecolor=SYSTEM_COLOUR[system]),
            medianprops=dict(color="black", linewidth=1.5),
            boxprops=dict(facecolor=(*SYSTEM_COLOUR[system][:3], 0.25),
                          edgecolor=SYSTEM_COLOUR[system]),
            whiskerprops=dict(color=SYSTEM_COLOUR[system]),
            capprops=dict(color=SYSTEM_COLOUR[system]),
        )

        # ── Jittered strip ────────────────────────────────────────────────
        # Add uniform horizontal jitter within ±0.18 around x=0
        x_jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(
            x_jitter, vals,
            color=SYSTEM_COLOUR[system],
            alpha=0.3,
            s=9,                # small dots
            zorder=2,           # draw above box but below median line
        )

        ax.set_title(f"Band {band} — {system}", fontsize=9.5)
        ax.set_ylim(0, 1)

        # Remove the x-axis ticks — meaningless for a single-group boxplot
        ax.set_xticks([])
        ax.tick_params(axis="x", bottom=False)

        # Only label Y axis on the leftmost column
        if col_idx == 0:
            ax.set_ylabel("Score", fontsize=9)
        else:
            ax.set_ylabel("")

fig4.suptitle("Per-Document Score Distribution", fontsize=14, y=1.01)
fig4.tight_layout()
save_fig(fig4, "fig4_score_distributions")
