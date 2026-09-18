"""
data_audit.py  --  Step 2: Deep Data Audit
==========================================
Performs six structured data-quality checks on the raw Telco Churn dataset:

  1. Missing Values         - per-column analysis + keep/remove decision
  2. Duplicate Records      - duplicate customerID detection + removal
  3. Invalid Categories     - unexpected values in categorical columns
  4. Data Types             - TotalCharges object to float64 coercion
  5. Outlier Detection      - IQR-based check on numeric features
  6. Data Leakage Check     - correlation guard against the Churn label

Each check prints a clearly labelled report section and returns a cleaned
DataFrame that is safe to pass into the EDA / preprocessing pipeline.
"""

import os
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Thresholds & Valid Categories
# ---------------------------------------------------------------------------

# Drop column when its missing-value ratio exceeds this threshold
MISSING_DROP_THRESHOLD = 0.40   # 40 %

# Valid (canonical) values per categorical column that must be audited.
VALID_CATEGORIES = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
    "Churn": ["Yes", "No"],
}

# Canonical mappings for known invalid values -> replacement
CATEGORY_CORRECTIONS = {
    "gender": {
        "M": "Male",
        "F": "Female",
    },
    "Contract": {
        "1 Year": "One year",
        "MTM": "Month-to-month",
        "month-to-month": "Month-to-month",
        "one year": "One year",
        "two year": "Two year",
    },
}

# Columns to check for outliers (must be numeric after type-fix step)
OUTLIER_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Columns whose high correlation with Churn would indicate leakage
LEAKAGE_CORRELATION_THRESHOLD = 0.85   # warn if |r| > 0.85


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------

def _section(title):
    bar = "-" * 70
    print(f"\n{bar}")
    print(f"  AUDIT CHECK: {title}")
    print(bar)


def _iqr_bounds(series):
    """Return (lower, upper) outlier bounds using the 1.5 x IQR rule."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


# ---------------------------------------------------------------------------
# Audit Check 1: Missing Values
# ---------------------------------------------------------------------------

def check_missing_values(df):
    """
    Audit Check 1 -- Missing Values
    - Reports missing count + % per column.
    - Drops columns exceeding MISSING_DROP_THRESHOLD.
    - Flags (but does NOT yet impute) columns with partial missingness;
      imputation is deferred to the preprocessing step.
    """
    _section("1  --  MISSING VALUES")

    missing_counts = df.isnull().sum()
    missing_pct    = (missing_counts / len(df)) * 100
    report = pd.DataFrame({
        "missing_count": missing_counts,
        "missing_pct":   missing_pct.round(2),
    }).sort_values("missing_pct", ascending=False)

    affected = report[report["missing_count"] > 0]
    if affected.empty:
        print("  [PASS] No missing values detected.")
        return df

    print(f"  {'Column':<22} {'Missing':>8} {'Pct (%)':>9}   Decision")
    print("  " + "-" * 58)
    cols_to_drop = []
    for col, row in affected.iterrows():
        pct = row["missing_pct"]
        if pct > MISSING_DROP_THRESHOLD * 100:
            decision = f"DROP  (>{int(MISSING_DROP_THRESHOLD*100)}% threshold)"
            cols_to_drop.append(col)
        else:
            decision = "FLAG  -> impute in preprocessing"
        print(f"  {col:<22} {int(row['missing_count']):>8} {pct:>9.2f}%  {decision}")

    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"\n  [ACTION] Dropped {len(cols_to_drop)} column(s): {cols_to_drop}")
    else:
        print(f"\n  [PASS] No columns exceed the {int(MISSING_DROP_THRESHOLD*100)}% drop threshold.")

    print(f"  [INFO] Remaining missing values deferred to preprocessing (imputation).")
    return df


# ---------------------------------------------------------------------------
# Audit Check 2: Duplicate Records
# ---------------------------------------------------------------------------

def check_duplicates(df):
    """
    Audit Check 2 -- Duplicate Records
    - Identifies duplicate customerID entries.
    - Retains the first occurrence and drops subsequent duplicates.
    """
    _section("2  --  DUPLICATE RECORDS")

    dup_mask  = df.duplicated(subset=["customerID"], keep="first")
    dup_count = dup_mask.sum()

    if dup_count == 0:
        print("  [PASS] No duplicate customerIDs found.")
        return df

    print(f"  [WARN] Found {dup_count} duplicate customerID row(s).")
    print(f"  Duplicate IDs (first 10 shown):")
    dup_ids = df.loc[dup_mask, "customerID"].head(10).tolist()
    for cid in dup_ids:
        print(f"    - {cid}")

    df = df.drop_duplicates(subset=["customerID"], keep="first").reset_index(drop=True)
    print(f"\n  [ACTION] Removed {dup_count} duplicate row(s). Dataset now has {len(df)} rows.")
    return df


# ---------------------------------------------------------------------------
# Audit Check 3: Invalid Categories
# ---------------------------------------------------------------------------

def check_invalid_categories(df):
    """
    Audit Check 3 -- Invalid / Unexpected Category Values
    - Checks each categorical column against VALID_CATEGORIES.
    - Applies CATEGORY_CORRECTIONS for known typos / abbreviations.
    - Rows with remaining unknown values are flagged and removed.
    """
    _section("3  --  INVALID CATEGORIES")

    total_fixed = 0
    total_dropped_rows = 0

    for col, valid_vals in VALID_CATEGORIES.items():
        if col not in df.columns:
            continue

        valid_set = set(valid_vals)

        # Step A: Apply canonical corrections first
        if col in CATEGORY_CORRECTIONS:
            corrections = CATEGORY_CORRECTIONS[col]
            mask_correctable = df[col].isin(corrections)
            n_corrected = mask_correctable.sum()
            if n_corrected:
                df[col] = df[col].replace(corrections)
                total_fixed += n_corrected
                print(f"  [FIX] '{col}': corrected {n_corrected} value(s)  (mappings: {corrections})")

        # Step B: Identify remaining invalids after corrections
        non_null_mask = df[col].notna()
        invalid_mask  = non_null_mask & ~df[col].isin(valid_set)
        n_invalid     = invalid_mask.sum()

        if n_invalid:
            bad_vals = df.loc[invalid_mask, col].value_counts().to_dict()
            print(f"  [DROP] '{col}': {n_invalid} remaining invalid value(s) -- {bad_vals}")
            df = df[~invalid_mask].reset_index(drop=True)
            total_dropped_rows += n_invalid
        else:
            print(f"  [PASS] '{col}': all values are valid.")

    print(f"\n  Summary:")
    print(f"    - {total_fixed} value(s) corrected via canonical mappings.")
    print(f"    - {total_dropped_rows} row(s) dropped due to unfixable invalid categories.")
    print(f"    - Dataset now has {len(df)} rows.")
    return df


# ---------------------------------------------------------------------------
# Audit Check 4: Data Types
# ---------------------------------------------------------------------------

def check_and_fix_dtypes(df):
    """
    Audit Check 4 -- Data Types
    - Coerces TotalCharges from object -> float64.
    - Reports how many values could not be parsed (become NaN).
    - These newly-introduced NaNs are flagged for imputation in preprocessing.
    """
    _section("4  --  DATA TYPES  (TotalCharges coercion)")

    col = "TotalCharges"
    if col not in df.columns:
        print(f"  [INFO] '{col}' column not present -- skipping.")
        return df

    original_dtype = df[col].dtype
    print(f"  Original dtype of '{col}': {original_dtype}")

    if pd.api.types.is_numeric_dtype(df[col]):
        print(f"  [PASS] '{col}' is already numeric -- no coercion needed.")
        return df

    pre_nan  = df[col].isna().sum()
    df[col] = pd.to_numeric(df[col], errors="coerce")
    post_nan = df[col].isna().sum()
    new_nans = post_nan - pre_nan

    print(f"  [ACTION] Coerced '{col}' to float64.")
    print(f"    Pre-existing NaNs            : {pre_nan}")
    print(f"    Newly introduced NaNs        : {new_nans}  (unparseable strings)")
    if new_nans > 0:
        print(f"  [WARN] {new_nans} '{col}' value(s) set to NaN -- "
              f"will be median-imputed in preprocessing.")
    return df


# ---------------------------------------------------------------------------
# Audit Check 5: Outlier Detection
# ---------------------------------------------------------------------------

def check_outliers(df):
    """
    Audit Check 5 -- Outlier Detection (IQR method)
    - Applies the 1.5 x IQR rule to OUTLIER_COLUMNS.
    - Reports count and % of outliers per column.
    - Does NOT remove outliers here -- flags them for review.
      (Winsorisation / capping applied in preprocessing if needed.)
    """
    _section("5  --  OUTLIER DETECTION  (IQR method)")

    any_outliers = False
    for col in OUTLIER_COLUMNS:
        if col not in df.columns:
            print(f"  [INFO] '{col}' not present -- skipping.")
            continue

        series   = df[col].dropna()
        lo, hi   = _iqr_bounds(series)
        out_mask = (series < lo) | (series > hi)
        n_out    = out_mask.sum()
        pct_out  = (n_out / len(series)) * 100

        print(f"\n  Column : {col}")
        print(f"    Min      = {series.min():.2f}  |  Max  = {series.max():.2f}")
        print(f"    Q1       = {series.quantile(0.25):.2f}  |  Q3   = {series.quantile(0.75):.2f}")
        print(f"    IQR      = {series.quantile(0.75) - series.quantile(0.25):.2f}")
        print(f"    Bounds   = [{lo:.2f}, {hi:.2f}]")
        if n_out > 0:
            print(f"    Outliers : {n_out} ({pct_out:.2f}%)  [WARN] -- FLAG for preprocessing review.")
            any_outliers = True
        else:
            print(f"    Outliers : 0 (0.00%)  [PASS]")

    if not any_outliers:
        print("\n  [PASS] No outliers detected across monitored columns.")
    else:
        print("\n  [INFO] Outliers flagged -- capping / review deferred to preprocessing step.")
    return df


# ---------------------------------------------------------------------------
# Audit Check 6: Data Leakage
# ---------------------------------------------------------------------------

def check_data_leakage(df):
    """
    Audit Check 6 -- Data Leakage
    - Encodes Churn as binary (1/0) and computes correlation
      of every numeric feature against it.
    - Warns if any feature has |r| > LEAKAGE_CORRELATION_THRESHOLD.
    """
    _section("6  --  DATA LEAKAGE CHECK")

    if "Churn" not in df.columns:
        print("  [INFO] 'Churn' column not present -- skipping leakage check.")
        return df

    churn_binary = df["Churn"].map({"Yes": 1, "No": 0})
    if churn_binary.isna().all():
        print("  [WARN] Could not encode 'Churn' -- check for unexpected values.")
        return df

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr_results = []

    for col in numeric_cols:
        corr = df[col].corr(churn_binary)
        corr_results.append((col, corr))

    corr_results.sort(key=lambda x: abs(x[1]), reverse=True)

    print(f"  {'Feature':<22}  {'Correlation with Churn':>24}")
    print("  " + "-" * 48)
    leakage_found = False
    for col, r in corr_results:
        flag = ""
        if abs(r) > LEAKAGE_CORRELATION_THRESHOLD:
            flag = "  [!!!] POTENTIAL LEAKAGE -- REVIEW!"
            leakage_found = True
        print(f"  {col:<22}  {r:>24.4f}{flag}")

    if not leakage_found:
        print(f"\n  [PASS] No leakage detected (threshold |r| > {LEAKAGE_CORRELATION_THRESHOLD}).")
    else:
        print(f"\n  [WARN] High-correlation feature(s) found -- "
              f"investigate whether they directly encode the churn outcome.")
    return df


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_deep_audit(df):
    """
    Run all six audit checks in sequence.
    Returns a partially-cleaned DataFrame ready for preprocessing.

    Steps applied here (in order):
      1. Missing value analysis  ->  drop columns above threshold
      2. Duplicate customerID    ->  remove duplicates
      3. Invalid categories      ->  correct/remove bad values
      4. Data type coercion      ->  TotalCharges -> float64
      5. Outlier detection       ->  flag only (no removal)
      6. Leakage check           ->  correlation guard

    Imputation and feature engineering are intentionally deferred
    to the preprocessing module.
    """
    print("\n" + "=" * 70)
    print("  PHASE 2: DEEP DATA AUDIT")
    print(f"  Dataset entering audit: {len(df)} rows x {len(df.columns)} columns")
    print("=" * 70)

    df = check_missing_values(df)
    df = check_duplicates(df)
    df = check_invalid_categories(df)
    df = check_and_fix_dtypes(df)
    df = check_outliers(df)
    df = check_data_leakage(df)

    print("\n" + "=" * 70)
    print("  AUDIT COMPLETE")
    print(f"  Dataset after audit  : {len(df)} rows x {len(df.columns)} columns")
    print("=" * 70)
    return df


# ---------------------------------------------------------------------------
# Standalone entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    from data_ingestion import ingest_and_validate

    raw_path = os.path.join("data", "raw", "Unclean_Telco_Customer_Churn.csv")
    df_raw   = ingest_and_validate(raw_path)
    df_clean = run_deep_audit(df_raw)

    # Persist audited output for the next pipeline stage
    out_dir  = os.path.join("data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "audited_telco_churn.csv")
    df_clean.to_csv(out_path, index=False)
    print(f"\n[SAVED] Audited dataset saved -> {out_path}")
