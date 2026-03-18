#!/usr/bin/env python3
"""Annotation analysis for EAMT paper.

Parts:
    1. Data loading and preprocessing
    2. Inter-Annotator Agreement (IAA)
    3. Main analysis — scores by system × band
    4. Auto score vs manual score correlation
    5. Combined coverage vs quality figure

Usage:
    python analyse_annotations.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import cohen_kappa_score

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
ANNOT_DIR = ROOT / "annotation"
OUT_DIR = ROOT / "annotation" / "results"
SUMMARY_STATS_PATH = ROOT / "metrics" / "summary_stats.csv"

# ── Constants ─────────────────────────────────────────────────────────────────
SYSTEM_COLOURS = {
    "DocAlign":    "#2196F3",
    "DocAlign-NF": "#FF9800",
    "Vecalign":    "#4CAF50",
    "Baseline":    "#9C27B0",
}
BAND_LABELS = {1: "Parallel", 2: "Moderate", 3: "Comparable"}
SYSTEMS = list(SYSTEM_COLOURS.keys())
BANDS = [1, 2, 3]
N_BOOTSTRAP = 10_000
RNG = np.random.default_rng(42)


# ═════════════════════════════════════════════════════════════════════════════
# Part 1: Data loading and preprocessing
# ═════════════════════════════════════════════════════════════════════════════

def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and merge metadata + ratings; return (df_all, df_clean, meta)."""
    meta = pd.read_csv(ANNOT_DIR / "items_metadata.tsv", sep="\t")
    ratings = pd.read_csv(ANNOT_DIR / "annotations_ratings.tsv", sep="\t")

    # flag is already parsed as bool by pandas (TRUE/FALSE in TSV)
    # Ensure consistent dtype in case of mixed-source files
    ratings["flag"] = ratings["flag"].astype(bool)

    # Deduplicate: some items were logged twice — keep the most recent entry
    ratings = (
        ratings
        .sort_values("logged_at")
        .drop_duplicates(subset=["annotator_id", "item_id"], keep="last")
    )

    # Merge ratings with metadata
    df = ratings.merge(meta, on="item_id", how="left")

    # Items flagged by *either* annotator
    flagged_items = set(ratings.loc[ratings["flag"] == True, "item_id"])

    df_all = df.copy()
    df_clean = df[~df["item_id"].isin(flagged_items)].copy()

    # ── Summary ──────────────────────────────────────────────────────────────
    print("=" * 65)
    print("  DATA LOADING SUMMARY")
    print("=" * 65)
    print(f"  Total items in metadata : {len(meta)}")
    print(f"  Flagged items           : {len(flagged_items)}")
    print(f"  Total ratings (deduped) : {len(ratings)}")
    print()
    print("  Annotator breakdown (df_all):")
    for ann, grp in df_all.groupby("annotator_id"):
        iaa_n = grp[grp["item_id"].str.startswith("IAA_")].shape[0]
        main_n = grp[grp["item_id"].str.startswith("MAIN_")].shape[0]
        print(f"    {ann}: {len(grp)} total  (IAA={iaa_n}, MAIN={main_n})")

    print()
    print("  Items per system × band (unique items, df_all):")
    unique_items = df_all.drop_duplicates("item_id")
    counts = unique_items.groupby(["system", "band"]).size().unstack(fill_value=0)
    print(counts.to_string(col_space=8))

    return df_all, df_clean, meta


# ═════════════════════════════════════════════════════════════════════════════
# Part 2: Inter-Annotator Agreement
# ═════════════════════════════════════════════════════════════════════════════

def interpret_kappa(k: float) -> str:
    if k > 0.60:
        return "substantial — proceed"
    if k >= 0.40:
        return "moderate — note band 3 difficulty"
    return "problematic — flag for investigation"


def run_iaa(df: pd.DataFrame, label: str = "all") -> tuple[dict, pd.DataFrame]:
    """Run full IAA analysis; return (kappas_dict, wide_df)."""
    iaa_df = df[df["item_id"].str.startswith("IAA_")].copy()

    wide = iaa_df.pivot_table(
        index="item_id", columns="annotator_id", values="score", aggfunc="first"
    )
    # Only keep items where all three annotators gave a score
    wide = wide.dropna(subset=["annotator_A", "annotator_B", "annotator_C"])

    pairs = [
        ("annotator_A", "annotator_B"),
        ("annotator_A", "annotator_C"),
        ("annotator_B", "annotator_C"),
    ]
    pair_labels = ["A vs B", "A vs C", "B vs C"]

    print()
    print(f"  IAA [{label}] — {len(wide)} items with all 3 annotators")
    print()
    print(f"  {'Pair':<12s}  {'κ (quadratic)':>14s}  Interpretation")
    print("  " + "-" * 60)

    kappas: dict = {}
    for (a, b), lbl in zip(pairs, pair_labels):
        k = cohen_kappa_score(
            wide[a].astype(int), wide[b].astype(int), weights="quadratic"
        )
        kappas[lbl] = k
        print(f"  {lbl:<12s}  {k:>14.4f}  {interpret_kappa(k)}")

    # Per-band kappa
    print()
    header = f"  {'Band':<12s}" + "".join(f"{lbl:>14s}" for lbl in pair_labels)
    print(header)
    print("  " + "-" * (12 + 14 * 3))

    band_kappas: dict = {}
    for band in BANDS:
        band_items = set(iaa_df[iaa_df["band"] == band]["item_id"])
        wb = wide[wide.index.isin(band_items)]
        row_str = f"  {BAND_LABELS[band]:<12s}"
        band_kappas[band] = {}
        for (a, b), lbl in zip(pairs, pair_labels):
            if len(wb) >= 2:
                k = cohen_kappa_score(
                    wb[a].astype(int), wb[b].astype(int), weights="quadratic"
                )
            else:
                k = float("nan")
            band_kappas[band][lbl] = k
            row_str += f"{k:>14.4f}"
        print(row_str)

    kappas["by_band"] = band_kappas
    return kappas, wide


def plot_iaa_confusion(wide: pd.DataFrame, out_dir: Path, label: str = "") -> None:
    """Heatmap confusion matrix for annotator_A vs annotator_C."""
    a_vals = wide["annotator_A"].astype(int).values
    c_vals = wide["annotator_C"].astype(int).values

    cm = np.zeros((5, 5), dtype=int)
    for ai, ci in zip(a_vals, c_vals):
        cm[ai - 1, ci - 1] += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=range(1, 6), yticklabels=range(1, 6),
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("annotator_C (Rosa)", fontsize=11)
    ax.set_ylabel("annotator_A (Audrey)", fontsize=11)
    title = "IAA Confusion Matrix: Audrey vs Rosa"
    if label:
        title += f" ({label})"
    ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    path = out_dir / "iaa_confusion_matrix.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path.relative_to(ROOT)}")


# ═════════════════════════════════════════════════════════════════════════════
# Part 3: Main analysis — scores by system × band
# ═════════════════════════════════════════════════════════════════════════════

def bootstrap_ci(
    values: np.ndarray, n: int = N_BOOTSTRAP, alpha: float = 0.05
) -> tuple[float, float]:
    """Bootstrap percentile CI for the mean (2.5th / 97.5th percentiles)."""
    boot_means = np.array([
        RNG.choice(values, size=len(values), replace=True).mean()
        for _ in range(n)
    ])
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lo, hi


def get_main_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Return combined MAIN ratings from annotator_A and annotator_C."""
    main = df[df["item_id"].str.startswith("MAIN_")].copy()
    a_items = set(main[main["annotator_id"] == "annotator_A"]["item_id"])
    b_items = set(main[main["annotator_id"] == "annotator_B"]["item_id"])
    c_items = set(main[main["annotator_id"] == "annotator_C"]["item_id"])
    overlap = (a_items & b_items) | (a_items & c_items) | (b_items & c_items)
    print(
        f"\n  MAIN items: A={len(a_items)}, B={len(b_items)}, "
        f"C={len(c_items)}, pairwise overlap={len(overlap)}"
    )
    if len(overlap) == 0:
        print("  → No overlap: combining all three annotators' MAIN ratings.")
    combined = main[main["annotator_id"].isin(["annotator_A", "annotator_B", "annotator_C"])].copy()
    return combined


def compute_descriptive_stats(df_main: pd.DataFrame) -> pd.DataFrame:
    """Descriptive stats per system × band with bootstrap 95% CI."""
    rows = []
    for system in SYSTEMS:
        for band in BANDS:
            scores = (
                df_main[(df_main["system"] == system) & (df_main["band"] == band)][
                    "score"
                ]
                .dropna()
                .values
            )
            if len(scores) == 0:
                continue
            ci_lo, ci_hi = bootstrap_ci(scores)
            rows.append({
                "system": system,
                "band": band,
                "band_label": BAND_LABELS[band],
                "n": len(scores),
                "mean": float(np.mean(scores)),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "ci_95": f"[{ci_lo:.2f}, {ci_hi:.2f}]",
                "median": float(np.median(scores)),
                "pct_usable": float(np.mean(scores >= 4) * 100),
                "pct_poor": float(np.mean(scores <= 2) * 100),
            })
    return pd.DataFrame(rows)


def print_stats_table(stats_df: pd.DataFrame) -> None:
    print()
    print(
        f"  {'System':<14s} {'Band':<12s} {'N':>5s} {'Mean':>6s} "
        f"{'95% CI':<16s} {'Med':>5s} {'Usable%':>8s} {'Poor%':>7s}"
    )
    print("  " + "-" * 78)
    for _, r in stats_df.iterrows():
        print(
            f"  {r['system']:<14s} {r['band_label']:<12s} {r['n']:>5d} "
            f"{r['mean']:>6.2f} {r['ci_95']:<16s} {r['median']:>5.1f} "
            f"{r['pct_usable']:>7.1f}% {r['pct_poor']:>6.1f}%"
        )


def run_mwu_tests(df_main: pd.DataFrame) -> pd.DataFrame:
    """Mann-Whitney U tests with Bonferroni correction (18 tests)."""
    pairs = list(itertools.combinations(SYSTEMS, 2))
    n_tests = len(pairs) * len(BANDS)  # 6 × 3 = 18

    rows = []
    for band in BANDS:
        band_data = df_main[df_main["band"] == band]
        for s1, s2 in pairs:
            a = band_data[band_data["system"] == s1]["score"].dropna().values
            b = band_data[band_data["system"] == s2]["score"].dropna().values
            if len(a) < 2 or len(b) < 2:
                continue
            u_stat, p_raw = stats.mannwhitneyu(a, b, alternative="two-sided")
            p_corr = min(p_raw * n_tests, 1.0)
            n1, n2 = len(a), len(b)
            r = 1 - (2 * u_stat) / (n1 * n2)
            rows.append({
                "band": band,
                "band_label": BAND_LABELS[band],
                "system_1": s1,
                "system_2": s2,
                "n1": n1,
                "n2": n2,
                "U": u_stat,
                "p_raw": p_raw,
                "p_corrected": p_corr,
                "effect_size_r": r,
                "significant": p_corr < 0.05,
            })
    return pd.DataFrame(rows)


# ── Figures ───────────────────────────────────────────────────────────────────

def plot_degradation_curves(
    stats_df: pd.DataFrame, out_dir: Path, suffix: str = ""
) -> None:
    """Line plot: mean score per band per system with shaded 95% CI."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    xticks = [1, 2, 3]
    xlabels = [BAND_LABELS[b] for b in xticks]

    for system in SYSTEMS:
        sdf = stats_df[stats_df["system"] == system].sort_values("band")
        colour = SYSTEM_COLOURS[system]
        ax.plot(
            sdf["band"], sdf["mean"],
            marker="o", color=colour, label=system, linewidth=2, markersize=6,
        )
        ax.fill_between(
            sdf["band"], sdf["ci_lo"], sdf["ci_hi"],
            alpha=0.18, color=colour,
        )

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_xlim(0.8, 3.2)
    ax.set_ylim(1, 5.2)
    ax.set_xlabel("Comparability Band", fontsize=11)
    ax.set_ylabel("Mean Human Score (1–5)", fontsize=11)
    ax.set_title("Score Degradation Across Comparability Bands", fontsize=12)
    ax.legend(framealpha=0.9, fontsize=9)
    ax.grid(axis="y", alpha=0.35)
    plt.tight_layout()
    fname = out_dir / f"degradation_curves{suffix}.pdf"
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  Saved: {fname.relative_to(ROOT)}")


def plot_usable_pct_bars(
    stats_df: pd.DataFrame, out_dir: Path, suffix: str = ""
) -> None:
    """Grouped bar chart: % usable (4–5) and % poor (1–2) per band × system."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

    for ax, col, title, ylabel in zip(
        axes,
        ["pct_usable", "pct_poor"],
        ["% Rated Usable (4–5)", "% Rated Poor (1–2)"],
        ["% of items", "% of items"],
    ):
        x = np.arange(len(BANDS))
        n_sys = len(SYSTEMS)
        width = 0.18
        offsets = np.linspace(-(n_sys - 1) / 2, (n_sys - 1) / 2, n_sys) * width

        for sys_idx, system in enumerate(SYSTEMS):
            vals = []
            for band in BANDS:
                row = stats_df[
                    (stats_df["system"] == system) & (stats_df["band"] == band)
                ]
                vals.append(float(row[col].iloc[0]) if len(row) else 0.0)
            ax.bar(
                x + offsets[sys_idx],
                vals,
                width=width * 0.9,
                color=SYSTEM_COLOURS[system],
                label=system,
                alpha=0.85,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([BAND_LABELS[b] for b in BANDS])
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, framealpha=0.9)

    if suffix:
        fig.suptitle(f"Usability Breakdown ({suffix})", fontsize=12, y=1.01)
    plt.tight_layout()
    fname = out_dir / f"usable_pct_bars{suffix}.pdf"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname.relative_to(ROOT)}")


def plot_score_distributions(
    df_main: pd.DataFrame, out_dir: Path, suffix: str = ""
) -> None:
    """Violin plot per band (3 panels), x=system, y=score."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)

    for ax, band in zip(axes, BANDS):
        band_data = df_main[df_main["band"] == band].copy()
        band_data["system"] = pd.Categorical(band_data["system"], categories=SYSTEMS)

        palette = SYSTEM_COLOURS
        sns.violinplot(
            data=band_data,
            x="system",
            y="score",
            order=SYSTEMS,
            palette=palette,
            inner="box",
            cut=0,
            ax=ax,
            linewidth=0.8,
            alpha=0.82,
        )
        ax.set_title(f"Band {band}: {BAND_LABELS[band]}", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Score (1–5)" if band == 1 else "")
        ax.set_ylim(0.5, 5.5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)

    title = "Score Distributions by System and Band"
    if suffix:
        title += f" ({suffix})"
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    fname = out_dir / f"score_distributions{suffix}.pdf"
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  Saved: {fname.relative_to(ROOT)}")


# ═════════════════════════════════════════════════════════════════════════════
# Part 4: Auto score vs manual score correlation
# ═════════════════════════════════════════════════════════════════════════════

def analyse_auto_vs_manual(df_main: pd.DataFrame, out_dir: Path) -> None:
    """Spearman correlation auto_score ~ human score, overall and per band."""
    data = df_main.dropna(subset=["auto_score", "score"])

    # Overall
    r_all, p_all = stats.spearmanr(data["auto_score"], data["score"])
    print()
    print(f"  Auto vs manual (overall): ρ = {r_all:.4f}, p = {p_all:.4e}  (N={len(data)})")

    # Per band
    print(f"  {'Band':<12s}  {'ρ':>8s}  {'p':>12s}  {'N':>6s}")
    print("  " + "-" * 44)
    for band in BANDS:
        sub = data[data["band"] == band]
        if len(sub) < 3:
            print(f"  {BAND_LABELS[band]:<12s}  {'—':>8s}  {'—':>12s}  {len(sub):>6d}")
            continue
        r, p = stats.spearmanr(sub["auto_score"], sub["score"])
        print(f"  {BAND_LABELS[band]:<12s}  {r:>8.4f}  {p:>12.4e}  {len(sub):>6d}")

    # Scatter plot with jitter
    jitter = RNG.uniform(-0.12, 0.12, size=len(data))
    fig, ax = plt.subplots(figsize=(7, 5))

    for system in SYSTEMS:
        sub = data[data["system"] == system]
        jit = jitter[data["system"].values == system]
        ax.scatter(
            sub["auto_score"],
            sub["score"] + jit,
            c=SYSTEM_COLOURS[system],
            label=system,
            alpha=0.45,
            s=18,
            linewidths=0,
        )

    # Trend line
    z = np.polyfit(data["auto_score"], data["score"], 1)
    xline = np.linspace(data["auto_score"].min(), data["auto_score"].max(), 200)
    ax.plot(xline, np.polyval(z, xline), color="black", linewidth=1.2, linestyle="--",
            label=f"trend (ρ={r_all:.2f})")

    ax.set_xlabel("Automatic Score", fontsize=11)
    ax.set_ylabel("Human Score (1–5, jittered)", fontsize=11)
    ax.set_title("Automatic vs Manual Score", fontsize=12)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fname = out_dir / "auto_vs_manual_scatter.pdf"
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  Saved: {fname.relative_to(ROOT)}")


# ═════════════════════════════════════════════════════════════════════════════
# Part 5: Coverage vs quality
# ═════════════════════════════════════════════════════════════════════════════

def plot_coverage_vs_quality(stats_df: pd.DataFrame, out_dir: Path) -> None:
    """Scatter: x=automatic coverage mean, y=manual mean score, per system×band."""
    if not SUMMARY_STATS_PATH.exists():
        print(f"  WARNING: {SUMMARY_STATS_PATH} not found — skipping Part 5.")
        return

    auto = pd.read_csv(SUMMARY_STATS_PATH)
    # Normalise system names to match annotations (DocAlign-NoFilter → DocAlign-NF)
    auto["system"] = auto["system"].replace({"DocAlign-NoFilter": "DocAlign-NF"})

    merged = auto.merge(
        stats_df[["system", "band", "mean"]].rename(columns={"mean": "manual_mean"}),
        on=["system", "band"],
        how="inner",
    )

    MARKERS = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(5, 4))

    for system, marker in zip(SYSTEMS, MARKERS):
        sub = merged[merged["system"] == system]
        ax.scatter(
            sub["coverage_mean"],
            sub["manual_mean"],
            c=SYSTEM_COLOURS[system],
            marker=marker,
            label=system,
            s=60,
            zorder=3,
        )
        for _, row in sub.iterrows():
            band_lbl = BAND_LABELS[int(row["band"])]
            ax.annotate(
                band_lbl,
                xy=(row["coverage_mean"], row["manual_mean"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8,
                color=SYSTEM_COLOURS[system],
            )

    ax.set_xlabel("Automatic Coverage (mean)", fontsize=11)
    ax.set_ylabel("Manual Mean Score (1–5)", fontsize=11)
    ax.set_title("Automatic Coverage vs Human Quality Rating", fontsize=12)
    ax.legend(fontsize=9, framealpha=0.9, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fname = out_dir / "coverage_vs_quality.pdf"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname.relative_to(ROOT)}")


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def run_analysis_for(
    df: pd.DataFrame,
    label: str,
    suffix: str,
    out_dir: Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run Parts 2–3 for a given dataframe (all or clean)."""
    print()
    print("=" * 65)
    print(f"  ANALYSIS: {label.upper()}")
    print("=" * 65)

    # IAA
    kappas, wide = run_iaa(df, label=label)
    if suffix == "":  # Only save confusion matrix once (for df_all)
        plot_iaa_confusion(wide, out_dir)

    # Main analysis
    df_main = get_main_ratings(df)
    print(f"\n  Computing bootstrap CIs (N={N_BOOTSTRAP}) — this may take a moment...")
    stats_df = compute_descriptive_stats(df_main)
    print_stats_table(stats_df)

    csv_path = out_dir / f"annotation_summary_table{suffix}.csv"
    stats_df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path.relative_to(ROOT)}")

    mwu_df = run_mwu_tests(df_main)
    mwu_path = out_dir / f"mwu_results{suffix}.csv"
    mwu_df.to_csv(mwu_path, index=False)
    print(f"  Saved: {mwu_path.relative_to(ROOT)}")

    plot_degradation_curves(stats_df, out_dir, suffix=suffix)
    plot_usable_pct_bars(stats_df, out_dir, suffix=suffix)
    plot_score_distributions(df_main, out_dir, suffix=suffix)

    return kappas, stats_df, mwu_df


def print_final_summary(
    kappas_all: dict,
    kappas_clean: dict,
    flagged_count: int,
    mwu_all: pd.DataFrame,
    mwu_clean: pd.DataFrame,
) -> None:
    print()
    print("=" * 65)
    print("  FINAL SUMMARY")
    print("=" * 65)
    print(f"\n  Flagged items excluded in _clean version: {flagged_count}")

    print("\n  IAA (A vs C, overall):")
    for lbl, vals in [("df_all", kappas_all), ("df_clean", kappas_clean)]:
        k = vals.get("A vs C", float("nan"))
        print(f"    {lbl}: κ = {k:.4f}  ({interpret_kappa(k)})")

    print("\n  Significant MWU results after Bonferroni correction (df_all):")
    sig = mwu_all[mwu_all["significant"]]
    if sig.empty:
        print("    None")
    else:
        for _, r in sig.iterrows():
            print(
                f"    Band {r['band']} ({r['band_label']}): "
                f"{r['system_1']} vs {r['system_2']}  "
                f"U={r['U']:.0f}, p_corr={r['p_corrected']:.4f}, "
                f"r={r['effect_size_r']:.3f}"
            )

    print("\n  Significant MWU results after Bonferroni correction (df_clean):")
    sig_c = mwu_clean[mwu_clean["significant"]]
    if sig_c.empty:
        print("    None")
    else:
        for _, r in sig_c.iterrows():
            print(
                f"    Band {r['band']} ({r['band_label']}): "
                f"{r['system_1']} vs {r['system_2']}  "
                f"U={r['U']:.0f}, p_corr={r['p_corrected']:.4f}, "
                f"r={r['effect_size_r']:.3f}"
            )


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Part 1
    df_all, df_clean, meta = load_data()
    flagged_count = len(df_all) - len(df_clean)

    # Parts 2 & 3: run on df_all and df_clean
    kappas_all, stats_all, mwu_all = run_analysis_for(
        df_all, label="all items", suffix="", out_dir=OUT_DIR
    )
    kappas_clean, stats_clean, mwu_clean = run_analysis_for(
        df_clean, label="flagged excluded", suffix="_clean", out_dir=OUT_DIR
    )

    # Part 4: auto vs manual (use df_all for full coverage)
    print()
    print("=" * 65)
    print("  PART 4: AUTO SCORE vs MANUAL SCORE")
    print("=" * 65)
    df_main_all = get_main_ratings(df_all)
    analyse_auto_vs_manual(df_main_all, OUT_DIR)

    # Part 5: coverage vs quality
    print()
    print("=" * 65)
    print("  PART 5: COVERAGE vs QUALITY")
    print("=" * 65)
    plot_coverage_vs_quality(stats_all, OUT_DIR)

    # Final summary
    print_final_summary(kappas_all, kappas_clean, flagged_count, mwu_all, mwu_clean)

    print()
    print("=" * 65)
    print(f"  All outputs in: {OUT_DIR.relative_to(ROOT)}/")
    print("=" * 65)


if __name__ == "__main__":
    main()
