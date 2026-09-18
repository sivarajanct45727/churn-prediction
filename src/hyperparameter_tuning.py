# hyperparameter_tuning.py  --  Step 5b: Dedicated Hyperparameter Tuning
# =========================================================================
# Tunes ALL four tree-based classifiers using RandomizedSearchCV.
# Focus parameters (per spec): depth, number of trees, learning rate.
#
# Why RandomizedSearch over GridSearch?
#   GridSearch  : tries EVERY combination  -> O(n^k) evaluations  (explodes fast)
#   RandomSearch: samples N random combos  -> O(N) evaluations always
#   Research (Bergstra & Bengio 2012) shows random search finds near-optimal
#   hyperparameters in far fewer iterations, especially for high-dim grids.
#
# Strategy:
#   1. Tune each model independently with its own search space
#   2. Compare: baseline CV AUC  vs  tuned CV AUC  (before/after table)
#   3. Evaluate all tuned models on the held-out test set
#   4. Save every tuned model + crown the overall best
#
# Output:
#   models/randomforest_tuned.pkl
#   models/xgboost_tuned.pkl
#   models/lightgbm_tuned.pkl
#   models/catboost_tuned.pkl
#   models/best_model.pkl           <- updated to best tuned model
#   reports/tuning_results.csv      <- before vs after comparison

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.metrics         import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
import xgboost as xgb

warnings.filterwarnings("ignore")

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
TRAIN_PATH  = os.path.join("data", "processed", "train_preprocessed.csv")
TEST_PATH   = os.path.join("data", "processed", "test_preprocessed.csv")
MODELS_DIR  = "models"
REPORTS_DIR = "reports"
TARGET_COL  = "Churn"
N_SPLITS    = 5
RANDOM_STATE = 42
N_ITER      = 50        # more thorough than the 30 done during training

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sec(t):
    print("\n" + "=" * 72)
    print("  " + t)
    print("=" * 72)

def sub(t):
    print("\n  -- " + t + " --")

def get_spw(y):
    return round(float((y == 0).sum()) / float((y == 1).sum()), 4)

def cv_score(model, X, y):
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return round(float(scores.mean()), 4), round(float(scores.std()), 4)

# ---------------------------------------------------------------------------
# Baseline models (same defaults used in training step)
# ---------------------------------------------------------------------------
def get_baseline_models(spw):
    m = {}
    m["RandomForest"] = RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=1)
    m["XGBoost"] = xgb.XGBClassifier(
        n_estimators=200, scale_pos_weight=spw,
        eval_metric="auc", random_state=RANDOM_STATE,
        verbosity=0, n_jobs=1)
    if LGBM_AVAILABLE:
        m["LightGBM"] = LGBMClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
    if CATBOOST_AVAILABLE:
        m["CatBoost"] = CatBoostClassifier(
            iterations=200, auto_class_weights="Balanced",
            random_seed=RANDOM_STATE, verbose=0, thread_count=1)
    return m

# ---------------------------------------------------------------------------
# Search spaces
# Focus: depth, number of trees, learning rate  (+ key regularisation params)
# ---------------------------------------------------------------------------
def get_search_spaces(spw):
    spaces = {}

    # Random Forest
    # depth        -> max_depth
    # n_trees      -> n_estimators
    # learning rate: RF has no LR; compensate with min_samples and max_features
    spaces["RandomForest"] = {
        "n_estimators":      [100, 200, 300, 400, 500],   # number of trees
        "max_depth":         [None, 4, 6, 8, 10, 15, 20], # tree depth
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf":  [1, 2, 4, 8],
        "max_features":      ["sqrt", "log2", 0.3, 0.5, 0.7],
        "bootstrap":         [True, False],
    }

    # XGBoost
    spaces["XGBoost"] = {
        "n_estimators":     [100, 200, 300, 400, 500],     # number of trees
        "max_depth":        [3, 4, 5, 6, 7, 8, 9],        # depth
        "learning_rate":    [0.005, 0.01, 0.05, 0.1, 0.2],# learning rate
        "subsample":        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "reg_alpha":        [0, 0.01, 0.1, 0.5, 1.0, 2.0],
        "reg_lambda":       [0.5, 1.0, 1.5, 2.0, 3.0],
        "min_child_weight": [1, 3, 5, 7],
        "scale_pos_weight": [spw],
    }

    # LightGBM
    if LGBM_AVAILABLE:
        spaces["LightGBM"] = {
            "n_estimators":      [100, 200, 300, 400, 500],   # number of trees
            "num_leaves":        [15, 20, 31, 50, 70, 100],   # controls depth indirectly
            "max_depth":         [-1, 4, 6, 8, 10],           # depth (-1 = no limit)
            "learning_rate":     [0.005, 0.01, 0.05, 0.1, 0.2],
            "subsample":         [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree":  [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "min_child_samples": [5, 10, 20, 30, 50],
            "reg_alpha":         [0, 0.01, 0.1, 0.5, 1.0],
            "reg_lambda":        [0, 0.1, 0.5, 1.0, 2.0],
        }

    # CatBoost
    if CATBOOST_AVAILABLE:
        spaces["CatBoost"] = {
            "iterations":    [100, 200, 300, 400, 500],        # number of trees
            "depth":         [3, 4, 5, 6, 7, 8, 9, 10],       # depth
            "learning_rate": [0.005, 0.01, 0.05, 0.1, 0.2],   # learning rate
            "l2_leaf_reg":   [1, 2, 3, 5, 7, 9, 11],
            "bagging_temperature": [0, 0.5, 1.0, 2.0],
            "random_strength":     [1, 2, 5, 10],
        }

    return spaces

# ---------------------------------------------------------------------------
# Run RandomizedSearchCV for one model
# ---------------------------------------------------------------------------
def tune_one(name, base_model, space, X_train, y_train, baseline_auc):
    sub("Tuning: " + name)
    print("  Baseline CV ROC-AUC : " + str(baseline_auc))
    print("  Search iterations   : " + str(N_ITER))
    print("  CV folds            : " + str(N_SPLITS) + "  (stratified)")
    print("  Scoring             : ROC-AUC")
    print("  Key params searched :")

    # Highlight the 3 focus params if present
    focus = ["n_estimators", "iterations", "max_depth", "depth",
             "num_leaves", "learning_rate"]
    for k in focus:
        if k in space:
            print("    " + k + " (FOCUS): " + str(space[k]))
    other = [k for k in space if k not in focus]
    for k in other:
        print("    " + k + ": " + str(space[k]))

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=space,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=0,
        refit=True,
        return_train_score=False,
    )
    search.fit(X_train, y_train)

    tuned_auc = round(search.best_score_, 4)
    gain      = round(tuned_auc - baseline_auc, 4)
    direction = "improved" if gain >= 0 else "no improvement"

    print("  Tuned CV ROC-AUC    : " + str(tuned_auc) +
          "  (" + ("+" if gain >= 0 else "") + str(gain) + "  " + direction + ")")
    print("  Best Parameters Found :")
    for k, v in search.best_params_.items():
        marker = "  (FOCUS)" if k in focus else ""
        print("    " + str(k) + " = " + str(v) + marker)

    return search.best_estimator_, search.best_params_, tuned_auc

# ---------------------------------------------------------------------------
# Evaluate tuned model on test set
# ---------------------------------------------------------------------------
def eval_test(model, X_test, y_test, name):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    return {
        "model":     name,
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "f1":        round(f1_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall":    round(recall_score(y_test, y_pred), 4),
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
    }

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_hyperparameter_tuning():
    sec("PHASE 5b: HYPERPARAMETER TUNING  (RandomizedSearchCV)")

    sub("Loading data")
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)
    X_train  = train_df.drop(columns=[TARGET_COL])
    y_train  = train_df[TARGET_COL]
    X_test   = test_df.drop(columns=[TARGET_COL])
    y_test   = test_df[TARGET_COL]

    spw = get_spw(y_train)
    print("  Train : " + str(X_train.shape) + "  |  Test: " + str(X_test.shape))
    print("  Scale_pos_weight (XGBoost) : " + str(spw))
    print("  LightGBM : " + ("Available" if LGBM_AVAILABLE else "Not installed"))
    print("  CatBoost : " + ("Available" if CATBOOST_AVAILABLE else "Not installed"))

    # -----------------------------------------------------------------------
    # Section A: Compute BASELINE CV scores (before tuning)
    # -----------------------------------------------------------------------
    sec("SECTION A: BASELINE CV SCORES  (Before Tuning)")
    print("\n  Computing 5-fold CV AUC with default hyperparameters...")
    baseline_models = get_baseline_models(spw)
    baselines = {}
    for name, model in baseline_models.items():
        auc, std = cv_score(model, X_train, y_train)
        baselines[name] = {"auc": auc, "std": std}
        print("  " + name + ": ROC-AUC = " + str(auc) + "  (std=" + str(std) + ")")

    # -----------------------------------------------------------------------
    # Section B: Tune each model
    # -----------------------------------------------------------------------
    sec("SECTION B: RANDOMIZEDSEARCHCV TUNING  (N_ITER=" + str(N_ITER) + " per model)")
    print("\n  Focus parameters: depth, number of trees, learning rate")
    print("  Why RandomizedSearch: samples " + str(N_ITER) + " combos randomly vs")
    print("  GridSearch which would test ALL combos (can be thousands).\n")

    spaces       = get_search_spaces(spw)
    tuned_models = {}
    tuned_aucs   = {}
    tuned_params = {}

    for name in baseline_models:
        if name not in spaces:
            print("  Skipping " + name + " (no search space defined)")
            continue
        best_model, best_p, best_auc = tune_one(
            name, baseline_models[name], spaces[name],
            X_train, y_train, baselines[name]["auc"])
        tuned_models[name] = best_model
        tuned_aucs[name]   = best_auc
        tuned_params[name] = best_p

    # -----------------------------------------------------------------------
    # Section C: Before vs After comparison
    # -----------------------------------------------------------------------
    sec("SECTION C: BEFORE vs AFTER COMPARISON TABLE")
    print("\n  {:<16}  {:>12}  {:>12}  {:>10}  {:>10}".format(
        "Model", "Baseline AUC", "Tuned AUC", "AUC Gain", "Verdict"))
    print("  " + "-" * 66)
    for name in tuned_models:
        base_auc  = baselines[name]["auc"]
        tuned_auc = tuned_aucs[name]
        gain      = round(tuned_auc - base_auc, 4)
        verdict   = "Improved" if gain > 0 else ("Same" if gain == 0 else "Regressed")
        print("  {:<16}  {:>12}  {:>12}  {:>10}  {:>10}".format(
            name, base_auc, tuned_auc,
            ("+" if gain >= 0 else "") + str(gain), verdict))

    # -----------------------------------------------------------------------
    # Section D: Test-set evaluation of ALL tuned models
    # -----------------------------------------------------------------------
    sec("SECTION D: TEST SET EVALUATION  --  All Tuned Models")
    print("\n  {:<16}  {:>9}  {:>7}  {:>10}  {:>8}  {:>9}".format(
        "Model", "ROC-AUC", "F1", "Precision", "Recall", "Accuracy"))
    print("  " + "-" * 66)

    test_results = {}
    for name, model in tuned_models.items():
        m = eval_test(model, X_test, y_test, name)
        test_results[name] = m
        print("  {:<16}  {:>9}  {:>7}  {:>10}  {:>8}  {:>9}".format(
            name, m["roc_auc"], m["f1"],
            m["precision"], m["recall"], m["accuracy"]))

    # -----------------------------------------------------------------------
    # Section E: Pick overall best tuned model
    # -----------------------------------------------------------------------
    sec("SECTION E: BEST TUNED MODEL SELECTION")
    best_name = max(test_results, key=lambda k: test_results[k]["roc_auc"])
    best_m    = test_results[best_name]

    print("\n  Best Tuned Model     : " + best_name)
    print("  Test ROC-AUC         : " + str(best_m["roc_auc"]))
    print("  Test F1              : " + str(best_m["f1"]))
    print("  Test Recall          : " + str(best_m["recall"]))
    print("  Test Precision       : " + str(best_m["precision"]))
    print("  Test Accuracy        : " + str(best_m["accuracy"]))

    total  = int((y_test == 1).sum())
    caught = int(round(best_m["recall"] * total))
    print("\n  Churn catch analysis (test set):")
    print("    Actual churners   : " + str(total))
    print("    Correctly caught  : " + str(caught) +
          "  (" + str(round(best_m["recall"] * 100, 1)) + "% recall)")
    print("    Missed            : " + str(total - caught) +
          "  (false negatives)")

    print("\n  Best Parameters for " + best_name + ":")
    for k, v in tuned_params[best_name].items():
        print("    " + str(k) + " = " + str(v))

    # -----------------------------------------------------------------------
    # Section F: Save tuned models
    # -----------------------------------------------------------------------
    sec("SECTION F: SAVING TUNED MODELS")
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    for name, model in tuned_models.items():
        path = os.path.join(MODELS_DIR, name.lower() + "_tuned.pkl")
        joblib.dump(model, path)
        print("  [SAVED] " + name + " (tuned) -> " + path)

    best_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(tuned_models[best_name], best_path)
    print("  [SAVED] Best model (" + best_name + ") -> " + best_path)

    # Save tuning report
    rows = []
    for name in tuned_models:
        rows.append({
            "Model":          name,
            "Baseline_AUC":   baselines[name]["auc"],
            "Tuned_CV_AUC":   tuned_aucs[name],
            "AUC_Gain":       round(tuned_aucs[name] - baselines[name]["auc"], 4),
            "Test_ROC_AUC":   test_results[name]["roc_auc"],
            "Test_F1":        test_results[name]["f1"],
            "Test_Precision": test_results[name]["precision"],
            "Test_Recall":    test_results[name]["recall"],
            "Test_Accuracy":  test_results[name]["accuracy"],
            "Best_Params":    str(tuned_params[name]),
        })
    report_df = pd.DataFrame(rows).sort_values("Test_ROC_AUC", ascending=False)
    rpath = os.path.join(REPORTS_DIR, "tuning_results.csv")
    report_df.to_csv(rpath, index=False)
    print("  [SAVED] Tuning report -> " + rpath)

    sec("HYPERPARAMETER TUNING COMPLETE")
    print("  Models tuned     : " + str(list(tuned_models.keys())))
    print("  Best model       : " + best_name)
    print("  Test ROC-AUC     : " + str(best_m["roc_auc"]))
    print("  Test Recall      : " + str(best_m["recall"]) +
          "  (" + str(caught) + "/" + str(total) + " churners caught)")
    print("  Models saved to  : " + MODELS_DIR)
    print("  Report saved to  : " + rpath)
    print("  Ready for Step 6 : Evaluation")

    return tuned_models, best_name, best_m


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    for p in [TRAIN_PATH, TEST_PATH]:
        if not os.path.exists(p):
            print("[ERROR] File not found: " + p)
            print("        Run  python src/preprocessing.py  first.")
            sys.exit(1)
    run_hyperparameter_tuning()
