#!/usr/bin/env python3
"""
Statistical analysis of alignment pipeline experiments.

Compares systems across difficulty bands and systems against each other
using non-parametric tests:
  - Kruskal-Wallis H-test (overall group differences)
  - Dunn's post-hoc with Bonferroni correction (pairwise, where KW significant)
  - Rank-biserial correlation r (effect size from Mann-Whitney U)

Metrics analysed: mean_score, coverage
Two grouping perspectives:
  A) Group by system → compare bands within each system
  B) Group by band   → compare systems within each band
"""

import pandas as pd
import numpy as np
from scipy import stats
import scikit_posthocs as sp
from itertools import combinations

# ── 1. Paths and constants ────────────────────────────────────────────────────

DATA_PATH    = "alignment-pipeline-experiments/metrics/per_document_metrics.csv"
OUT_STATS    = "alignment-pipeline-experiments/metrics/statistical_results.csv"
OUT_SUMMARY  = "alignment-pipeline-experiments/metrics/summary_stats.csv"

METRICS = ["mean_score", "coverage"]

# ── 2. Load data ──────────────────────────────────────────────────────────────

df = pd.read_csv(DATA_PATH)

SYSTEMS = sorted(df["system"].unique())
BANDS   = sorted(df["band"].unique())

print(f"Loaded {len(df)} rows | Systems: {SYSTEMS} | Bands: {BANDS}")

# ── 3. Helper functions ───────────────────────────────────────────────────────

def kruskal_wallis(groups: list[np.ndarray]) -> tuple[float, float]:
    """
    Kruskal-Wallis H-test across two or more independent groups.
    Returns (H statistic, p-value).
    """
    return stats.kruskal(*groups)


def dunn_posthoc(
    sub_df: pd.DataFrame, group_col: str, val_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Dunn's pairwise post-hoc test on sub_df.
    Returns (raw_p_matrix, bonferroni_corrected_p_matrix).
    Both matrices are labelled by group values.
    """
    raw = sp.posthoc_dunn(sub_df, val_col=val_col, group_col=group_col,
                          p_adjust=None)
    corrected = sp.posthoc_dunn(sub_df, val_col=val_col, group_col=group_col,
                                p_adjust="bonferroni")
    return raw, corrected


def mwu_effect_size(
    a: np.ndarray, b: np.ndarray
) -> tuple[float, float, float, int, int]:
    """
    Mann-Whitney U test + rank-biserial correlation (effect size).

    r = 1 - (2 * U) / (n1 * n2)
      r ≈  0   → no difference
      r ≈ ±1   → complete separation
    Returns (U, p_value, r, n1, n2).
    """
    n1, n2 = len(a), len(b)
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    U = res.statistic
    r = 1 - (2 * U) / (n1 * n2)
    return U, res.pvalue, r, n1, n2


def make_row(
    grouping_var, group_value, metric, comparison,
    H_or_U, p_raw, p_corr, r, n1, n2
) -> dict:
    """Assemble one result row."""
    return {
        "grouping_var":       grouping_var,
        "group_value":        group_value,
        "metric":             metric,
        "comparison":         comparison,
        "H_or_U":             H_or_U,
        "p_value_raw":        p_raw,
        "p_value_corrected":  p_corr,
        "effect_size_r":      r,
        "n1":                 n1,
        "n2":                 n2,
    }


# ── 4. Core analysis function ─────────────────────────────────────────────────

def analyze_groups(
    data:          pd.DataFrame,
    outer_col:     str,
    outer_vals:    list,
    inner_col:     str,
    inner_vals:    list,
    results:       list,
) -> None:
    """
    For each value of outer_col, compare inner_col groups on every metric.

    Runs:
      - Kruskal-Wallis across all inner groups (always)
      - Dunn post-hoc pairwise (only when KW p < 0.05)
      - MWU + rank-biserial r for mean_score (always, for all pairs)

    Appends result dicts to `results`.
    """
    section = f"Grouping by {outer_col.upper()} — comparing {inner_col}s"
    print(f"\n{'='*60}")
    print(section)
    print("=" * 60)

    for outer_val in outer_vals:
        sub = data[data[outer_col] == outer_val]
        print(f"\n  {outer_col} = {outer_val}")

        for metric in METRICS:
            # Collect per-inner-group arrays (dropping NaN)
            groups_data = {
                v: sub[sub[inner_col] == v][metric].dropna().values
                for v in inner_vals
            }
            group_arrays = list(groups_data.values())

            # ── Kruskal-Wallis ─────────────────────────────────────────────
            H, p_kw = kruskal_wallis(group_arrays)
            n_total  = sum(len(g) for g in group_arrays)
            sig_flag = "  ***" if p_kw < 0.05 else ""
            print(f"    KW {metric:12s}: H={H:8.4f}  p={p_kw:.4f}{sig_flag}")

            results.append(make_row(
                outer_col, outer_val, metric, "overall_KW",
                H, p_kw, np.nan, np.nan, n_total, np.nan,
            ))

            # ── Dunn post-hoc (only when KW is significant) ────────────────
            dunn_raw  = None
            dunn_corr = None

            if p_kw < 0.05:
                sub_dunn = sub[[inner_col, metric]].dropna()
                dunn_raw, dunn_corr = dunn_posthoc(sub_dunn, inner_col, metric)
                print(f"\n    Dunn post-hoc (Bonferroni) — {metric}:")
                print(dunn_corr.to_string(float_format=lambda x: f"{x:.4f}"))

            # ── Pairwise MWU + effect size (always, for all pairs) ─────────
            # Effect size r is computed for mean_score only (step 5/6 spec).
            for v1, v2 in combinations(inner_vals, 2):
                a = groups_data[v1]
                b = groups_data[v2]
                comparison = f"{v1}_vs_{v2}"

                U, p_mwu, r, n1, n2 = mwu_effect_size(a, b)

                # Use Dunn p-values where available; fall back to MWU p
                if dunn_corr is not None:
                    p_raw_out  = float(dunn_raw.loc[v1, v2])
                    p_corr_out = float(dunn_corr.loc[v1, v2])
                else:
                    p_raw_out  = p_mwu
                    p_corr_out = np.nan

                # Effect size only for mean_score
                eff_r = r if metric == "mean_score" else np.nan

                results.append(make_row(
                    outer_col, outer_val, metric, comparison,
                    U, p_raw_out, p_corr_out, eff_r, n1, n2,
                ))


# ── 5. Run analysis A: group by system, compare bands ────────────────────────

results: list[dict] = []
analyze_groups(df, "system", SYSTEMS, "band", BANDS, results)

# ── 6. Run analysis B: group by band, compare systems ────────────────────────

analyze_groups(df, "band", BANDS, "system", SYSTEMS, results)

# ── 7. Save structured results CSV ───────────────────────────────────────────

results_df = pd.DataFrame(results)

# Round floats for readability while keeping precision
float_cols = ["H_or_U", "p_value_raw", "p_value_corrected", "effect_size_r"]
results_df[float_cols] = results_df[float_cols].round(6)

results_df.to_csv(OUT_STATS, index=False)
print(f"\n\nStructured results saved → {OUT_STATS}")
print(f"  {len(results_df)} rows, columns: {list(results_df.columns)}")

# ── 8. Summary table: mean ± std per system × band ───────────────────────────

# Compute mean and std for both metrics, then combine into "mean ± std" strings
# and also keep raw numeric columns for downstream use.

agg = (
    df.groupby(["system", "band"])[METRICS]
    .agg(["mean", "std"])
    .round(4)
)
agg.columns = ["_".join(c) for c in agg.columns]  # flatten MultiIndex
agg = agg.reset_index()

# Add combined "mean ± std" display columns
for m in METRICS:
    agg[f"{m}_mean_pm_std"] = (
        agg[f"{m}_mean"].map(lambda x: f"{x:.4f}")
        + " ± "
        + agg[f"{m}_std"].map(lambda x: f"{x:.4f}")
    )

agg.to_csv(OUT_SUMMARY, index=False)
print(f"Summary table saved      → {OUT_SUMMARY}")
print(f"\n{agg[['system','band','mean_score_mean_pm_std','coverage_mean_pm_std']].to_string(index=False)}")
