# Telecom Customer Churn Prediction 📉

An end-to-end Machine Learning pipeline to predict customer churn in the telecom industry using the IBM Kaggle dataset. The project emphasizes clean architecture, rigorous statistical analysis, cost-sensitive learning for imbalanced data, and business-actionable outputs (SHAP & propensity segmentation).

---

## 🎯 Project Objective
To accurately predict which customers are at high risk of churning, understand the key drivers behind their decision (explainability), and segment them into actionable risk bands so the business can intervene proactively.

---

## 🛠️ Technology Stack
- **Language:** Python 3
- **Data Processing:** Pandas, NumPy
- **Statistical Testing:** SciPy, Statsmodels
- **Machine Learning:** Scikit-Learn, XGBoost, CatBoost, LightGBM, Imbalanced-Learn
- **Explainability:** SHAP
- **Visualization:** Matplotlib, Seaborn

---

## 🚀 Pipeline Architecture

The project is structured as a sequential pipeline consisting of 4 core scripts. Each step outputs intermediate data/models to be consumed by the next step.

### Step 1: Deep Data Audit (`src/data_audit.py`)
- **Goal:** Clean raw data before any modeling.
- **Actions:**
  - Handles missing values (e.g., drops features with >40% missing data).
  - Removes exact duplicate rows.
  - Fixes invalid categorical strings (e.g., standardizing text casing).
  - Enforces correct data types (e.g., converting `TotalCharges` to float).
- **Output:** `data/processed/audited_telco_churn.csv`

### Step 2: Statistical EDA (`src/statistical_eda.py`)
- **Goal:** Identify statistically significant predictors of churn.
- **Actions:**
  - **Categorical Features:** Uses the **Chi-Square Test** to find significance.
  - **Numerical Features:** Uses the **Mann-Whitney U Test** (non-parametric).
  - Drops non-predictive features (e.g., `gender`, `PhoneService` where p > 0.05).
- **Output:** `reports/statistical_eda_report.csv`

### Step 3: Preprocessing (`src/preprocessing.py`)
- **Goal:** Prepare the audited data for tree-based algorithms.
- **Actions:**
  - Performs a **Stratified Train/Test Split (80/20)** to maintain the 73/27 class imbalance.
  - Applies **One-Hot Encoding** for categorical variables.
  - Performs Multicollinearity checks and drops **redundant dummy columns** (e.g., dropping 6 columns perfectly correlated (r>0.98) with `InternetService_No`).
  - *Note: Feature scaling (StandardScaler) is omitted as tree-based models do not require it.*
- **Output:** `models/preprocessor.pkl`, `train_preprocessed.csv`, `test_preprocessed.csv`

### Step 4: Unified ML Pipeline (`src/model_pipeline.py`)
- **Goal:** Train, evaluate, explain, and segment.
- **Actions:**
  1. **Training:** Evaluates RandomForest, XGBoost, LightGBM, and CatBoost via 5-Fold Stratified CV. Handles class imbalance natively (`class_weight='balanced'` and `scale_pos_weight`).
  2. **Tuning:** Performs `RandomizedSearchCV` (50 iterations) on the best CV model to tune depth, trees, and learning rate.
  3. **Evaluation:** Calculates ROC-AUC, PR-AUC, F1, Recall, Precision, and plots confusion matrices.
  4. **Threshold Tuning:** Sweeps thresholds from 0.1 to 0.9 to find the optimal trade-off between Recall and F1.
  5. **Explainability:** Generates **SHAP** global summary plots (feature importance) and local waterfall plots (individual predictions).
  6. **Propensity Segmentation:** Groups customers into High, Medium, and Low risk bands.
- **Output:** `models/best_model.pkl` and a comprehensive suite of plots/CSVs in the `reports/` folder.

---

## 📈 Final Model Results

**Winning Algorithm:** CatBoost

- **Test ROC-AUC:** 0.8499
- **Test PR-AUC:** 0.6849
- **Performance at Default Threshold (0.50):**
  - **Recall:** 82.1% (Successfully caught 307 out of 374 actual churners)
  - **F1 Score:** 0.6291
  - **Precision:** 0.5100

### Key Drivers of Churn (SHAP)
1. **Tenure** (Lower tenure = higher churn risk)
2. **Internet Service:** Fiber Optic (Associated with higher churn)
3. **Contract Type:** Two Year (Strongly reduces churn risk)
4. **Payment Method:** Electronic Check (Increases churn risk)

---

## 📊 Business Actionability (Segmentation)

The model automatically assigns every customer to a risk band:

| Risk Band | Churn Probability | Action Strategy |
| :--- | :--- | :--- |
| **High** | > 70% | Immediate intervention — personal outreach, retention offer. |
| **Medium** | 30% - 70% | Targeted campaigns — discount offers, loyalty rewards. |
| **Low** | < 30% | Monitor only — no immediate action needed. |

---

## 💻 How to Run Locally

1. **Clone the repository and install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the sequential pipeline:**
   Execute the scripts from the root directory in the exact order below:
   
   ```bash
   python src/data_audit.py
   python src/statistical_eda.py
   python src/preprocessing.py
   python src/model_pipeline.py
   ```

3. **View the outputs:**
   - Saved models: `models/`
   - Evaluation reports and SHAP plots: `reports/`
