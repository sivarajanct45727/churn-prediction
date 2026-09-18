import os
import pandas as pd

# Define expected dataset schema
EXPECTED_COLUMNS = [
    'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents',
    'tenure', 'PhoneService', 'MultipleLines', 'InternetService',
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
    'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn'
]

# Classification of features
EXPECTED_NUMERIC = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
EXPECTED_CATEGORICAL = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
    'PaperlessBilling', 'PaymentMethod', 'Churn'
]

def ingest_and_validate(file_path: str) -> pd.DataFrame:
    """
    Ingests CSV, validates schema existence, and verifies numeric vs categorical types.
    """
    # -------------------------------------------------------------
    # Step 1: Load CSV using pandas
    # -------------------------------------------------------------
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Target dataset file missing at: {file_path}")
        
    print("--- STEP 1: INGESTION ---")
    df = pd.read_csv(file_path)
    print(f"Loaded CSV successfully: {len(df)} rows, {len(df.columns)} columns.")

    # -------------------------------------------------------------
    # Step 2: Check if all expected columns exist
    # -------------------------------------------------------------
    print("\n--- STEP 2: SCHEMA VALIDATION ---")
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"CRITICAL SCHEMA ERROR: Missing columns: {missing_cols}")
    print("[PASS] Schema Validation Passed: All 21 expected columns are present.")

    # -------------------------------------------------------------
    # Step 3: Verify data types (numeric vs categorical)
    # Why important: If numeric columns are loaded as strings/objects due to corrupt 
    # data, model training will crash or incorrectly apply one-hot encoding.
    # -------------------------------------------------------------
    print("\n--- STEP 3: DATA TYPE VERIFICATION ---")
    mismatches = []

    # Verify Expected Numerics
    for col in EXPECTED_NUMERIC:
        if not pd.api.types.is_numeric_dtype(df[col]):
            mismatches.append((col, "Numeric (int64/float64)", str(df[col].dtype)))

    # Verify Expected Categoricals
    for col in EXPECTED_CATEGORICAL:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            mismatches.append((col, "Categorical (object/string)", str(df[col].dtype)))

    if mismatches:
        print("[WARN] DATA TYPE MISMATCHES DETECTED:")
        for col, expected, actual in mismatches:
            print(f"  - Column '{col}': Expected {expected}, loaded as '{actual}'")
        print("\nFlagged for cleaning in next pipeline step.")
    else:
        print("[PASS] Data Type Verification Passed: All features match expected types.")

    return df

if __name__ == "__main__":
    raw_path = "data/raw/Unclean_Telco_Customer_Churn.csv"
    df_raw = ingest_and_validate(raw_path)