"""
statistical_eda.py  --  Step 3: Statistical EDA
=================================================
Performs hypothesis-driven statistical analysis to identify features
that have a statistically significant relationship with customer churn.

Categorical Features  --> Chi-Square Test  + Cramer's V (effect size)
Numerical Features    --> Normality check  --> Mann-Whitney U  or  t-test
                          + Rank-Biserial r  or  Cohen's d  (effect size)

Output per feature:
  - Test used
  - Test statistic
  - p-value
  - Significance verdict  (alpha = 0.05)
  - Effect size + interpretation (small / medium / large)

Final output: ranked summary table saved to reports/statistical_eda_report.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ALPHA = 0.05          # significance threshold
PROCESSED_PATH = os.path.join("data", "processed", "audited_telco_churn.csv")
REPORT_DIR     = "reports"

# Columns explicitly excluded from analysis
EXCLUDE_COLS = {"customerID", "Churn"}

# ---------------------------------------------------------------------------
# Section header helper
# ---------------------------------------------------------------------------

def _section(title):
    bar = "=" * 72
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)

def _subsection(title):
    print(f"\n  --- {title} ---")

# ---------------------------------------------------------------------------
# Effect-size helpers
# ---------------------------------------------------------------------------

def cramers_v(chi2, n, dof):
    """
    Cramer's V -- effect size for Chi-Square.
    Ranges 0 (no association) to 1 (perfect association).
    """
    phi2 = chi2 / n
    r, k = 1, 1   # dof = (r-1)*(k-1) for 2xK table -> k = dof+1
    k = dof + 1
    v = np.sqrt(phi2 / (k - 1))
    return v

def interpret_cramers_v(v):
    if v < 0.10:
        return "Small"
    elif v < 0.30:
        return "Medium"
    else:
        return "Large"

def rank_biserial_r(u_stat, n1, n2):
    """
    Rank-Biserial correlation -- effect size for Mann-Whitney U.
    Ranges -1 to +1.  |r| < 0.1 small, 0.1-0.3 medium, >0.3 large.
    """
    return 1 - (2 * u_stat) / (n1 * n2)

def cohens_d(group1, group2):
    """Cohen's d -- effect size for independent t-test."""
    pooled_std = np.sqrt(
        ((len(group1) - 1) * group1.std(ddof=1)**2 +
         (len(group2) - 1) * group2.std(ddof=1)**2) /
        (len(group1) + len(group2) - 2)
    )
    return (group1.mean() - group2.mean()) / pooled_std if pooled_std != 0 else 0.0

def interpret_effect(value, kind):
    """Return Small / Medium / Large label for a given effect-size kind."""
    v = abs(value)
    if kind == "cramers_v":
        if v < 0.10: return "Small"
        elif v < 0.30: return "Medium"
        else: return "Large"
    elif kind in ("rank_biserial", "cohens_d"):
        if v < 0.10: return "Small"
        elif v < 0.30: return "Medium"
        else: return "Large"
    return "Unknown"

# ---------------------------------------------------------------------------
# Normality check (Shapiro-Wilk on a sample)
# ---------------------------------------------------------------------------

def is_normal(series, sample_size=500):
    """
    Run Shapiro-Wilk on a random sample.
    Returns True if distribution looks normal (p > 0.05).
    """
    sample = series.dropna().sample(min(sample_size, len(series)), random_state=42)
    _, p = stats.shapiro(sample)
    return p > 0.05

# ---------------------------------------------------------------------------
# Chi-Square Test for categorical features
# ---------------------------------------------------------------------------

def chi_square_test(df, col, churn_binary):
    """
    Performs Chi-Square Test of Independence between a categorical column
    and Churn.  Returns a result dict.
    """
    ct = pd.crosstab(df[col], df["Churn"])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = cramers_v(chi2, n, dof)
    effect_label = interpret_effect(v, "cramers_v")
    significant  = p < ALPHA

    return {
        "feature":         col,
        "feature_type":    "Categorical",
        "test":            "Chi-Square",
        "statistic":       round(chi2, 4),
        "p_value":         round(p, 6),
        "significant":     "Yes" if significant else "No",
        "effect_size":     round(v, 4),
        "effect_metric":   "Cramer's V",
        "effect_label":    effect_label,
    }

# ---------------------------------------------------------------------------
# Numeric test (Mann-Whitney U or t-test)
# ---------------------------------------------------------------------------

def numeric_test(df, col):
    """
    Chooses between Mann-Whitney U and t-test based on normality.
    Returns a result dict.
    """
    churned     = df.loc[df["Churn"] == "Yes", col].dropna()
    not_churned = df.loc[df["Churn"] == "No",  col].dropna()

    normal_churn = is_normal(churned)
    normal_no    = is_normal(not_churned)
    use_ttest    = normal_churn and normal_no

    if use_ttest:
        stat, p  = stats.ttest_ind(churned, not_churned, equal_var=False)
        d        = cohens_d(churned, not_churned)
        test_name  = "Welch t-test"
        eff_metric = "Cohen's d"
        eff_val    = round(d, 4)
        eff_label  = interpret_effect(d, "cohens_d")
    else:
        stat, p  = stats.mannwhitneyu(churned, not_churned, alternative="two-sided")
        r        = rank_biserial_r(stat, len(churned), len(not_churned))
        test_name  = "Mann-Whitney U"
        eff_metric = "Rank-Biserial r"
        eff_val    = round(r, 4)
        eff_label  = interpret_effect(r, "rank_biserial")

    # Directional note: mean of churned vs not-churned
    direction = "Higher in churned" if churned.mean() > not_churned.mean() else "Lower in churned"

    return {
        "feature":         col,
        "feature_type":    "Numerical",
        "test":            test_name,
        "statistic":       round(float(stat), 4),
        "p_value":         round(p, 6),
        "significant":     "Yes" if p < ALPHA else "No",
        "effect_size":     eff_val,
        "effect_metric":   eff_metric,
        "effect_label":    eff_label,
        "direction":       direction,
        "mean_churned":    round(float(churned.mean()), 2),
        "mean_not_churned":round(float(not_churned.mean()), 2),
    }

# ---------------------------------------------------------------------------
# Printing helpers
# ---------------------------------------------------------------------------

def print_chi_result(res):
    sig_tag = "[SIGNIFICANT]" if res["significant"] == "Yes" else "[not significant]"
    print(f"\n  Feature        : {res['feature']}")
    print(f"  Test           : {res['test']}")
    print(f"  Chi2 Statistic : {res['statistic']}")
    print(f"  p-value        : {res['p_value']}")
    print(f"  Verdict        : {sig_tag}")
    print(f"  Effect Size    : {res['effect_metric']} = {res['effect_size']}  ({res['effect_label']})")
    if res["significant"] == "Yes":
        print(f"  Interpretation : '{res['feature']}' is statistically associated with Churn.")
    else:
        print(f"  Interpretation : '{res['feature']}' shows NO significant relationship with Churn.")

def print_numeric_result(res):
    sig_tag = "[SIGNIFICANT]" if res["significant"] == "Yes" else "[not significant]"
    print(f"\n  Feature          : {res['feature']}")
    print(f"  Test             : {res['test']}")
    print(f"  Statistic        : {res['statistic']}")
    print(f"  p-value          : {res['p_value']}")
    print(f"  Verdict          : {sig_tag}")
    print(f"  Mean (Churned)   : {res['mean_churned']}")
    print(f"  Mean (Retained)  : {res['mean_not_churned']}")
    print(f"  Direction        : {res['direction']}")
    print(f"  Effect Size      : {res['effect_metric']} = {res['effect_size']}  ({res['effect_label']})")
    if res["significant"] == "Yes":
        print(f"  Interpretation : '{res['feature']}' significantly differs between churned and retained customers.")
    else:
        print(f"  Interpretation : '{res['feature']}' shows NO significant difference between groups.")

# ---------------------------------------------------------------------------
# Main EDA orchestrator
# ---------------------------------------------------------------------------

def run_statistical_eda(df):
    print("\n" + "=" * 72)
    print("  PHASE 3: STATISTICAL EDA")
    print(f"  Dataset: {len(df)} rows x {len(df.columns)} columns")
    print(f"  Target : Churn  (Yes={df['Churn'].eq('Yes').sum()}, No={df['Churn'].eq('No').sum()})")
    print("=" * 72)

    churn_binary = df["Churn"].map({"Yes": 1, "No": 0})
    results      = []

    # Split columns by type (exclude customerID and Churn itself)
    cat_cols = [
        c for c in df.select_dtypes(include=["object", "string"]).columns
        if c not in EXCLUDE_COLS
    ]
    # SeniorCitizen is int but conceptually categorical (0/1)
    cat_cols_extra = ["SeniorCitizen"]
    cat_cols = cat_cols + [c for c in cat_cols_extra if c not in cat_cols]

    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in EXCLUDE_COLS and c not in cat_cols_extra
    ]

    # -----------------------------------------------------------------------
    # Section A: Categorical Features -> Chi-Square
    # -----------------------------------------------------------------------
    _section("SECTION A: CATEGORICAL FEATURES  (Chi-Square Test)")

    for col in cat_cols:
        if col not in df.columns:
            continue
        res = chi_square_test(df, col, churn_binary)
        print_chi_result(res)
        results.append(res)

    # -----------------------------------------------------------------------
    # Section B: Numerical Features -> Mann-Whitney U / t-test
    # -----------------------------------------------------------------------
    _section("SECTION B: NUMERICAL FEATURES  (Mann-Whitney U  or  t-test)")
    print("\n  Normality is assessed via Shapiro-Wilk (sample n=500).")
    print("  If BOTH groups are normal  -> Welch t-test + Cohen's d")
    print("  Otherwise                  -> Mann-Whitney U + Rank-Biserial r")

    for col in num_cols:
        if col not in df.columns:
            continue
        res = numeric_test(df, col)
        print_numeric_result(res)
        results.append(res)

    # -----------------------------------------------------------------------
    # Summary Table
    # -----------------------------------------------------------------------
    _section("SECTION C: RANKED SUMMARY TABLE  (sorted by p-value)")

    results_df = pd.DataFrame(results).sort_values("p_value")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    summary_cols = ["feature", "feature_type", "test", "statistic",
                    "p_value", "significant", "effect_size", "effect_metric", "effect_label"]
    print()
    print(results_df[summary_cols].to_string(index=False))

    # -----------------------------------------------------------------------
    # Key Takeaways
    # -----------------------------------------------------------------------
    _section("SECTION D: KEY TAKEAWAYS")

    sig     = results_df[results_df["significant"] == "Yes"].sort_values("p_value")
    not_sig = results_df[results_df["significant"] == "No"]
    large   = results_df[(results_df["significant"] == "Yes") &
                         (results_df["effect_label"] == "Large")]

    print(f"\n  Total features tested      : {len(results_df)}")
    print(f"  Significant (p < {ALPHA})     : {len(sig)}")
    print(f"  Not significant            : {len(not_sig)}")
    print(f"  Large effect + significant : {len(large)}")

    print(f"\n  TOP FEATURES (by p-value):")
    for _, row in sig.head(8).iterrows():
        print(f"    {row['feature']:<22}  p={row['p_value']:<10}  "
              f"effect={row['effect_size']} ({row['effect_label']})")

    if len(not_sig) > 0:
        print(f"\n  FEATURES WITH NO SIGNIFICANT RELATIONSHIP TO CHURN:")
        for _, row in not_sig.iterrows():
            print(f"    {row['feature']:<22}  p={row['p_value']}")

    return results_df

# ---------------------------------------------------------------------------
# Standalone entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))

    if not os.path.exists(PROCESSED_PATH):
        print(f"[ERROR] Audited dataset not found at: {PROCESSED_PATH}")
        print("        Run  python src/data_audit.py  first.")
        sys.exit(1)

    df = pd.read_csv(PROCESSED_PATH)

    results_df = run_statistical_eda(df)

    # Save report
    os.makedirs(REPORT_DIR, exist_ok=True)
    out_path = os.path.join(REPORT_DIR, "statistical_eda_report.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\n[SAVED] Statistical EDA report --> {out_path}")
