"""
model_training.py  --  Step 5: Model Training and Tuning
=========================================================
Trains four tree-based classifiers on the preprocessed Telco Churn
dataset, compares them via Stratified K-Fold CV, tunes the best model
with RandomizedSearchCV, and evaluates on the held-out test set.

Models:
  1. Random Forest   sklearn      -- class_weight=balanced
  2. XGBoost         xgboost      -- scale_pos_weight
  3. LightGBM        lightgbm     -- class_weight=balanced  (if installed)
  4. CatBoost        catboost     -- auto_class_weights     (if installed)

Setup:
  - StratifiedKFold 5-fold CV  (preserves 26.5% churn ratio in every fold)
  - Class-weight / scale_pos_weight correction for 73/27 imbalance
  - RandomizedSearchCV 30 iterations on the best CV model

Primary metric : ROC-AUC   (robust to class imbalance)
Secondary      : F1, Precision, Recall, Accuracy

Outputs saved:
  models/randomforest_model.pkl
  models/xgboost_model.pkl
  models/lightgbm_model.pkl    (when available)
  models/catboost_model.pkl    (when available)
  models/best_model.pkl        (tuned winner, used downstream)
  models/feature_names.pkl
  reports/cv_comparison.csv
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics         import (roc_auc_score, f1_score,
                                     precision_score, recall_score,
                                     accuracy_score)
import xgboost as xgb

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Optional model imports
# ---------------------------------------------------------------------------
try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRAIN_PATH   = os.path.join("data", "processed", "train_preprocessed.csv")
TEST_PATH    = os.path.join("data", "processed", "test_preprocessed.csv")
MODELS_DIR   = "models"
REPORTS_DIR  = "reports"
TARGET_COL   = "Churn"
N_SPLITS     = 5
RANDOM_STATE = 42
N_ITER       = 30        # RandomizedSearchCV iterations per model

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sec(title):
    print("\n" + "=" * 72)
    print("  " + title)
    print("=" * 72)

def sub(title):
    print("\n  -- " + title + " --")

def get_spw(y):
    # scale_pos_weight = negative / positive count (for XGBoost)
    return round(float((y == 0).sum()) / float((y == 1).sum()), 4)

# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def get_models(spw):
    # Return dict of all available models with imbalance handling configured
    m = {}

    m["RandomForest"] = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",    # adjusts sample weights inversely to class freq
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    m["XGBoost"] = xgb.XGBClassifier(
        n_estimators=200,
        scale_pos_weight=spw,       # penalises misclassification of minority class
        eval_metric="auc",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=1,
    )

    if LGBM_AVAILABLE:
        m["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
        )

    if CATBOOST_AVAILABLE:
        m["CatBoost"] = CatBoostClassifier(
            iterations=200,
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=0,
            thread_count=1,
        )

    return m

# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def cv_all(models, X, y):
    sec("SECTION A: STRATIFIED K-FOLD CROSS-VALIDATION  (" + str(N_SPLITS) + " Folds)")
    print("\n  Churn rate preserved per fold: " + str(round(y.mean() * 100, 1)) + "%")
    print("  Primary metric: ROC-AUC  |  Also: F1, Precision, Recall\n")

    cv      = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "f1", "precision", "recall", "accuracy"]
    results = {}

    for name, model in models.items():
        print("  Training: " + name + "...")
        out = cross_validate(
            model, X, y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
        )
        results[name] = {
            "ROC-AUC":   round(float(out["test_roc_auc"].mean()),   4),
            "AUC_std":   round(float(out["test_roc_auc"].std()),    4),
            "F1":        round(float(out["test_f1"].mean()),        4),
            "Precision": round(float(out["test_precision"].mean()), 4),
            "Recall":    round(float(out["test_recall"].mean()),    4),
            "Accuracy":  round(float(out["test_accuracy"].mean()),  4),
        }
        r = results[name]
        print("    ROC-AUC   = " + str(r["ROC-AUC"]) + "  (std=" + str(r["AUC_std"]) + ")")
        print("    F1        = " + str(r["F1"]))
        print("    Recall    = " + str(r["Recall"]) + "  (catches actual churners)")
        print("    Precision = " + str(r["Precision"]))

    return results

# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------
def show_table(results):
    sec("SECTION B: MODEL COMPARISON TABLE  (sorted by ROC-AUC)")
    ranked = sorted(results.items(), key=lambda x: x[1]["ROC-AUC"], reverse=True)

    print("  {:<16}  {:>9}  {:>9}  {:>7}  {:>10}  {:>8}  {:>9}".format(
        "Model", "ROC-AUC", "AUC std", "F1", "Precision", "Recall", "Accuracy"))
    print("  " + "-" * 76)

    for rank, (name, res) in enumerate(ranked, 1):
        tag = "  BEST" if rank == 1 else ""
        print("  {:<16}  {:>9}  {:>9}  {:>7}  {:>10}  {:>8}  {:>9}{}".format(
            name,
            res["ROC-AUC"], res["AUC_std"],
            res["F1"], res["Precision"],
            res["Recall"], res["Accuracy"],
            tag))

    best = ranked[0][0]
    print("\n  Best model by ROC-AUC: " + best)
    return best

# ---------------------------------------------------------------------------
# Hyperparameter search grids
# ---------------------------------------------------------------------------
def get_grid(name, spw):
    grids = {
        "RandomForest": {
            "n_estimators":      [100, 200, 300, 500],
            "max_depth":         [None, 5, 10, 15, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf":  [1, 2, 4],
            "max_features":      ["sqrt", "log2", 0.5],
        },
        "XGBoost": {
            "n_estimators":     [100, 200, 300, 500],
            "max_depth":        [3, 4, 5, 6, 7, 8],
            "learning_rate":    [0.01, 0.05, 0.1, 0.2],
            "subsample":        [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
            "reg_alpha":        [0, 0.1, 0.5, 1.0],
            "reg_lambda":       [1.0, 1.5, 2.0],
            "scale_pos_weight": [spw],
        },
        "LightGBM": {
            "n_estimators":      [100, 200, 300, 500],
            "num_leaves":        [20, 31, 50, 70, 100],
            "learning_rate":     [0.01, 0.05, 0.1, 0.2],
            "subsample":         [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree":  [0.6, 0.7, 0.8, 0.9, 1.0],
            "min_child_samples": [10, 20, 30, 50],
            "reg_alpha":         [0, 0.1, 0.5, 1.0],
        },
        "CatBoost": {
            "iterations":    [100, 200, 300, 500],
            "depth":         [4, 5, 6, 7, 8],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "l2_leaf_reg":   [1, 3, 5, 7, 9],
        },
    }
    return grids.get(name, {})

# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------
def tune(name, models, X, y, spw):
    sec("SECTION C: HYPERPARAMETER TUNING  --  " + name)
    cv   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    grid = get_grid(name, spw)

    print("  Method     : RandomizedSearchCV")
    print("  Iterations : " + str(N_ITER))
    print("  CV folds   : " + str(N_SPLITS))
    print("  Scoring    : ROC-AUC")
    print("  Grid       :")
    for k, v in grid.items():
        print("    " + k + ": " + str(v))
    print("\n  Searching (may take 1-3 minutes)...")

    search = RandomizedSearchCV(
        estimator=models[name],
        param_distributions=grid,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=0,
        refit=True,
    )
    search.fit(X, y)

    print("  Best CV ROC-AUC : " + str(round(search.best_score_, 4)))
    print("  Best Parameters :")
    for k, v in search.best_params_.items():
        print("    " + str(k) + " = " + str(v))

    return search.best_estimator_, search.best_params_, search.best_score_

# ---------------------------------------------------------------------------
# Test evaluation
# ---------------------------------------------------------------------------
def evaluate(model, X_test, y_test, name):
    sec("SECTION D: HELD-OUT TEST SET EVALUATION  --  " + name + "  (Tuned)")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    auc  = roc_auc_score(y_test, y_prob)
    f1   = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    acc  = accuracy_score(y_test, y_pred)

    print("\n  Metric              Score   Note")
    print("  " + "-" * 58)
    print("  ROC-AUC          {:>7.4f}   Primary metric".format(auc))
    print("  F1-Score         {:>7.4f}".format(f1))
    print("  Precision        {:>7.4f}   Of flagged churners, how many truly churn".format(prec))
    print("  Recall           {:>7.4f}   Of real churners, how many we caught".format(rec))
    print("  Accuracy         {:>7.4f}".format(acc))

    total  = int((y_test == 1).sum())
    caught = int(round(rec * total))
    missed = total - caught
    print("\n  Churn catch analysis (test set):")
    print("    Actual churners in test  : " + str(total))
    print("    Correctly flagged        : " + str(caught) +
          "  (" + str(round(rec * 100, 1)) + "% recall)")
    print("    Missed (false negatives) : " + str(missed) +
          "  (each = a customer lost without intervention)")

    return {
        "model":     name,
        "roc_auc":   round(auc,  4),
        "f1":        round(f1,   4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "accuracy":  round(acc,  4),
    }

# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def run_model_training():
    sec("PHASE 5: MODEL TRAINING AND TUNING")
    sub("Loading preprocessed data")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test  = test_df.drop(columns=[TARGET_COL])
    y_test  = test_df[TARGET_COL]

    spw = get_spw(y_train)
    print("  Train shape    : " + str(X_train.shape))
    print("  Test  shape    : " + str(X_test.shape))
    print("  Churn rate     : " + str(round(y_train.mean() * 100, 2)) + "%")
    print("  Scale pos wt   : " + str(spw) + "  (neg/pos ratio  used by XGBoost)")
    print("  LightGBM       : " + ("Available" if LGBM_AVAILABLE else "NOT installed - skipping"))
    print("  CatBoost       : " + ("Available" if CATBOOST_AVAILABLE else "NOT installed - skipping"))

    models = get_models(spw)
    print("  Models to run  : " + str(list(models.keys())))

    # A: Cross-validate
    cv_results = cv_all(models, X_train, y_train)

    # B: Comparison table
    best_name = show_table(cv_results)

    # C: Tune best model
    tuned, best_params, best_cv = tune(best_name, models, X_train, y_train, spw)

    # D: Test evaluation
    test_m = evaluate(tuned, X_test, y_test, best_name)

    # E: Save everything
    sec("SECTION E: SAVING MODELS")
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    for name, model in models.items():
        print("  Training " + name + " on full train set...")
        model.fit(X_train, y_train)
        path = os.path.join(MODELS_DIR, name.lower() + "_model.pkl")
        joblib.dump(model, path)
        print("  [SAVED] " + name + " -> " + path)

    best_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(tuned, best_path)
    print("  [SAVED] Tuned " + best_name + " -> " + best_path)

    feat_path = os.path.join(MODELS_DIR, "feature_names.pkl")
    joblib.dump(list(X_train.columns), feat_path)
    print("  [SAVED] Feature names -> " + feat_path)

    cv_df = pd.DataFrame(cv_results).T.reset_index()
    cv_df.columns = ["Model"] + list(cv_df.columns[1:])
    cv_df.to_csv(os.path.join(REPORTS_DIR, "cv_comparison.csv"), index=False)
    print("  [SAVED] CV comparison -> reports/cv_comparison.csv")

    sec("TRAINING COMPLETE")
    print("  Models trained   : " + str(list(models.keys())))
    print("  Best (CV AUC)    : " + best_name + "  (" + str(round(best_cv, 4)) + ")")
    print("  Test ROC-AUC     : " + str(test_m["roc_auc"]))
    print("  Test F1          : " + str(test_m["f1"]))
    print("  Test Recall      : " + str(test_m["recall"]))
    print("  Test Precision   : " + str(test_m["precision"]))
    print("  Ready for Step 6 : Evaluation and Explainability")

    return tuned, test_m, best_name


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))

    for p in [TRAIN_PATH, TEST_PATH]:
        if not os.path.exists(p):
            print("[ERROR] File not found: " + p)
            print("        Run  python src/preprocessing.py  first.")
            sys.exit(1)

    run_model_training()
