"""
preprocessing.py  --  Step 4: Preprocessing
=============================================
Prepares the audited dataset for model training.

Design decisions (as per project spec):
  - No new features created  (feature engineering skipped)
  - No scaling               (tree models / XGBoost do not need it)
  - One-hot encoding for multi-value categorical columns
  - Binary (Yes/No) columns encoded as 0 / 1
  - Redundant OHE dummies removed post-encode (|r| > 0.98 with another feature)
  - Unknown categories handled safely during inference
  - Fitted preprocessor saved to disk (models/preprocessor.pkl)
    so the EXACT same transformations are applied at prediction time

Steps:
  1. Drop non-predictive columns  (customerID, gender, PhoneService)
  2. Separate features (X) and target (y)
  3. Stratified train / test split  (80 / 20)
  4. VIF check on numeric features  (informational)
  5. Build sklearn ColumnTransformer pipeline
  6. Fit on TRAIN only  ->  transform train + test
  7. Drop redundant OHE dummies  (No internet service x6 == InternetService_No)
  8. Save preprocessor  (models/preprocessor.pkl)
  9. Save processed datasets
  10. Print final feature inventory
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection    import train_test_split
from sklearn.pipeline           import Pipeline
from sklearn.compose            import ColumnTransformer
from sklearn.preprocessing      import OneHotEncoder, OrdinalEncoder
from sklearn.impute             import SimpleImputer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

AUDITED_PATH  = os.path.join("data", "processed", "audited_telco_churn.csv")
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR    = "models"
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------

# Drop entirely -- customerID is an identifier; gender and PhoneService
# were statistically non-significant (p > 0.05) in EDA.
DROP_COLS = ["customerID", "gender", "PhoneService"]

TARGET_COL = "Churn"

# SeniorCitizen is already 0/1 integer -- no encoding needed.
# Binary Yes/No columns are encoded to 0/1 via OrdinalEncoder.
BINARY_CAT_COLS = ["Partner", "Dependents", "PaperlessBilling"]

# Multi-value categoricals -- need One-Hot Encoding.
# drop="first" avoids the dummy variable trap (still fine for trees,
# and keeps the feature matrix non-redundant).
MULTI_CAT_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

# Numeric columns -- only median imputation, NO scaling.
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# SeniorCitizen passes through as-is (already 0/1 integer, no missing values)
PASSTHROUGH_COLS = ["SeniorCitizen"]

# Redundant OHE columns identified via post-encode correlation analysis (|r| > 0.98).
# When InternetService == 'No', all 6 add-on columns simultaneously become
# 'No internet service' -- they carry IDENTICAL information to InternetService_No.
# Keeping them inflates the feature space with pure noise for the model.
REDUNDANT_OHE_COLS = [
    "OnlineSecurity_No internet service",
    "OnlineBackup_No internet service",
    "DeviceProtection_No internet service",
    "TechSupport_No internet service",
    "StreamingTV_No internet service",
    "StreamingMovies_No internet service",
]

TEST_SIZE    = 0.20
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Section helper
# ---------------------------------------------------------------------------

def _section(title):
    bar = "=" * 72
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)

def _subsection(title):
    print(f"\n  -- {title} --")

# ---------------------------------------------------------------------------
# VIF check (informational only)
# ---------------------------------------------------------------------------

def print_vif_report(X_numeric_df):
    """
    Computes Variance Inflation Factor for numeric features.
    VIF > 10 indicates high multicollinearity.
    This is informational -- no features are dropped here.
    """
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
    except ImportError:
        print("  [INFO] statsmodels not installed -- skipping VIF check.")
        return

    _subsection("Variance Inflation Factor (VIF) -- Numeric Features")
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X_numeric_df.columns
    vif_data["VIF"]     = [
        variance_inflation_factor(X_numeric_df.values, i)
        for i in range(len(X_numeric_df.columns))
    ]
    vif_data["Risk"] = vif_data["VIF"].apply(
        lambda v: "HIGH -- multicollinear" if v > 10
                  else ("MODERATE" if v > 5 else "OK")
    )
    print()
    for _, row in vif_data.iterrows():
        print(f"    {row['Feature']:<20}  VIF = {row['VIF']:>7.2f}   [{row['Risk']}]")
    print()
    high_vif = vif_data[vif_data["VIF"] > 10]
    if not high_vif.empty:
        print(f"  [WARN] High VIF detected in: {high_vif['Feature'].tolist()}")
        print(f"  [INFO] XGBoost is robust to multicollinearity -- keeping features.")
        print(f"         If using logistic regression, consider dropping high-VIF columns.")
    else:
        print(f"  [PASS] All VIF values are acceptable.")

# ---------------------------------------------------------------------------
# Build ColumnTransformer
# ---------------------------------------------------------------------------

def build_preprocessor():
    """
    Constructs the sklearn ColumnTransformer with three sub-pipelines.

    Pipeline 1 -- Binary categorical (Partner, Dependents, PaperlessBilling)
      Step 1: SimpleImputer(most_frequent)  -- fills NaN with mode
      Step 2: OrdinalEncoder([['No','Yes']]) -- No=0, Yes=1

    Pipeline 2 -- Multi-value categorical (Contract, PaymentMethod, etc.)
      Step 1: SimpleImputer(most_frequent)  -- fills NaN with mode
      Step 2: OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False)
              handle_unknown='ignore' is CRITICAL:
              During inference, any unseen category value is silently treated
              as all-zeros (no column activated) instead of raising an error.

    Pipeline 3 -- Numeric (tenure, MonthlyCharges, TotalCharges)
      Step 1: SimpleImputer(median)         -- fills NaN TotalCharges with median
              NO scaler -- tree models are invariant to feature scale.

    Passthrough -- SeniorCitizen (already 0/1, no NaN)
    """
    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[["No", "Yes"]] * len(BINARY_CAT_COLS),
            handle_unknown="use_encoded_value",
            unknown_value=np.nan
        )),
    ])

    multi_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",   # unseen categories -> all zeros at inference
            drop="first",              # drops first dummy to avoid redundancy
            sparse_output=False,       # return dense array (easier to work with)
        )),
    ])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        # No scaler -- XGBoost is scale-invariant
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("binary",      binary_pipeline,  BINARY_CAT_COLS),
            ("multi_cat",   multi_pipeline,   MULTI_CAT_COLS),
            ("numeric",     numeric_pipeline, NUMERIC_COLS),
            ("passthrough", "passthrough",    PASSTHROUGH_COLS),
        ],
        remainder="drop",   # any unlisted columns are silently dropped
    )
    return preprocessor

# ---------------------------------------------------------------------------
# Feature name extractor (post-fit)
# ---------------------------------------------------------------------------

def get_feature_names(preprocessor):
    """
    Extracts human-readable column names from the fitted ColumnTransformer.
    OHE generates names like 'multi_cat__Contract_One year'.
    """
    feature_names = []

    # Binary
    feature_names.extend(BINARY_CAT_COLS)

    # Multi-category OHE names
    ohe = preprocessor.named_transformers_["multi_cat"]["encoder"]
    ohe_names = ohe.get_feature_names_out(MULTI_CAT_COLS).tolist()
    feature_names.extend(ohe_names)

    # Numeric
    feature_names.extend(NUMERIC_COLS)

    # Passthrough
    feature_names.extend(PASSTHROUGH_COLS)

    return feature_names

# ---------------------------------------------------------------------------
# Main preprocessing orchestrator
# ---------------------------------------------------------------------------

def run_preprocessing(df):
    _section("PHASE 4: PREPROCESSING")

    # ------------------------------------------------------------------
    # Step 1: Drop non-predictive columns
    # ------------------------------------------------------------------
    _subsection("Step 1: Drop Non-Predictive Columns")
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"  Dropped : {cols_to_drop}")
    print(f"  Remaining columns: {len(df.columns)}  "
          f"({list(df.columns)})")

    # ------------------------------------------------------------------
    # Step 2: Separate X and y
    # ------------------------------------------------------------------
    _subsection("Step 2: Separate Features (X) and Target (y)")
    y = df[TARGET_COL].map({"Yes": 1, "No": 0})
    X = df.drop(columns=[TARGET_COL])

    print(f"  Target distribution after encoding:")
    print(f"    Churn=1 (Yes): {y.sum():>5}  ({y.mean()*100:.1f}%)")
    print(f"    Churn=0 (No) : {(y==0).sum():>5}  ({(y==0).mean()*100:.1f}%)")

    # ------------------------------------------------------------------
    # Step 3: Stratified Train / Test Split
    # ------------------------------------------------------------------
    _subsection(f"Step 3: Train / Test Split  ({int((1-TEST_SIZE)*100)} / {int(TEST_SIZE*100)}, stratified)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y   # preserve churn ratio in both splits
    )
    print(f"  Train set : {X_train.shape[0]} rows")
    print(f"  Test set  : {X_test.shape[0]} rows")
    print(f"  Churn rate in train : {y_train.mean()*100:.2f}%")
    print(f"  Churn rate in test  : {y_test.mean()*100:.2f}%")

    # ------------------------------------------------------------------
    # Step 4: VIF check on numeric features (informational)
    # ------------------------------------------------------------------
    _subsection("Step 4: Multicollinearity Check (VIF) -- Informational")
    numeric_train_df = X_train[NUMERIC_COLS].dropna()
    print_vif_report(numeric_train_df)

    # ------------------------------------------------------------------
    # Step 5: Build, fit, and apply preprocessor
    # ------------------------------------------------------------------
    _subsection("Step 5: Build & Fit Preprocessor on Training Data")

    preprocessor = build_preprocessor()

    print("  Fitting on TRAIN set only (no data leakage from test)...")
    preprocessor.fit(X_train)
    print("  [DONE] Preprocessor fitted.")

    print("\n  Transforming train and test sets...")
    X_train_proc = preprocessor.transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)
    print(f"  Train shape after encoding: {X_train_proc.shape}")
    print(f"  Test  shape after encoding: {X_test_proc.shape}")

    # ------------------------------------------------------------------
    # Step 6: Recover feature names & build DataFrames
    # ------------------------------------------------------------------
    feature_names = get_feature_names(preprocessor)

    X_train_df = pd.DataFrame(X_train_proc, columns=feature_names)
    X_test_df  = pd.DataFrame(X_test_proc,  columns=feature_names)

    # ------------------------------------------------------------------
    # Step 7: Drop redundant OHE dummies
    # ------------------------------------------------------------------
    _subsection("Step 7: Drop Redundant OHE Columns (|r| > 0.98 with InternetService_No)")
    cols_to_remove = [c for c in REDUNDANT_OHE_COLS if c in X_train_df.columns]
    X_train_df = X_train_df.drop(columns=cols_to_remove)
    X_test_df  = X_test_df.drop(columns=cols_to_remove)
    feature_names  = [f for f in feature_names if f not in cols_to_remove]
    print(f"  Removed {len(cols_to_remove)} redundant column(s):")
    for c in cols_to_remove:
        print(f"    - {c}")
    print(f"  Reason : All are r >= 0.98 with 'InternetService_No'")
    print(f"           (when a customer has no internet, ALL 6 add-on flags")
    print(f"            activate simultaneously -- pure duplicate signal)")
    print(f"  Features remaining: {len(feature_names)}")

    # ------------------------------------------------------------------
    # Step 7: Save preprocessor
    # ------------------------------------------------------------------
    _subsection("Step 6: Save Fitted Preprocessor")
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"  [SAVED] Preprocessor --> {PREPROCESSOR_PATH}")
    print(f"  [INFO]  Load at inference time with:")
    print(f"          preprocessor = joblib.load('{PREPROCESSOR_PATH}')")
    print(f"          X_new = preprocessor.transform(raw_df)")

    # ------------------------------------------------------------------
    # Step 8: Save processed datasets
    # ------------------------------------------------------------------
    _subsection("Step 7: Save Processed Datasets")
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train_out = X_train_df.copy()
    train_out["Churn"] = y_train.values
    test_out  = X_test_df.copy()
    test_out["Churn"]  = y_test.values

    train_path = os.path.join(PROCESSED_DIR, "train_preprocessed.csv")
    test_path  = os.path.join(PROCESSED_DIR, "test_preprocessed.csv")
    train_out.to_csv(train_path, index=False)
    test_out.to_csv(test_path,   index=False)
    print(f"  [SAVED] Train --> {train_path}  ({len(train_out)} rows)")
    print(f"  [SAVED] Test  --> {test_path}   ({len(test_out)} rows)")

    # ------------------------------------------------------------------
    # Step 9: Final feature inventory
    # ------------------------------------------------------------------
    _section("FINAL FEATURE INVENTORY")
    print(f"\n  Total features going into model: {len(feature_names)}")
    print(f"\n  {'#':<4} {'Feature':<45} {'Source Column'}")
    print("  " + "-" * 70)
    for i, name in enumerate(feature_names, 1):
        src = name.split("__")[-1] if "__" in name else name
        print(f"  {i:<4} {name:<45} {src}")

    print(f"\n  Dropped from model:")
    print(f"    customerID                        -- identifier, not predictive")
    print(f"    gender                            -- EDA: p=0.49, no relationship with Churn")
    print(f"    PhoneService                      -- EDA: p=0.34, no relationship with Churn")
    print(f"    Churn                             -- target variable (encoded as y)")
    print(f"    *_No internet service (x6 cols)   -- r>=0.98 with InternetService_No (redundant)")

    _section("PREPROCESSING COMPLETE")
    print(f"  Original raw columns   : 21")
    print(f"  After dropping 3 cols  : 18  (customerID, gender, PhoneService)")
    print(f"  After OHE expansion    : 28  (multi-value cats expanded to dummies)")
    print(f"  After redundancy drop  : {len(feature_names)}  (6 No-internet-service dummies removed)")
    print(f"  Train rows: {len(X_train_df)}  |  Test rows: {len(X_test_df)}")
    print(f"  Preprocessor saved  : {PREPROCESSOR_PATH}")
    print(f"  Ready for Step 5    : Model Training")

    return X_train_df, X_test_df, y_train, y_test, preprocessor, feature_names


# ---------------------------------------------------------------------------
# Standalone entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))

    if not os.path.exists(AUDITED_PATH):
        print(f"[ERROR] Audited dataset not found: {AUDITED_PATH}")
        print("        Run  python src/data_audit.py  first.")
        sys.exit(1)

    df = pd.read_csv(AUDITED_PATH)
    run_preprocessing(df)
