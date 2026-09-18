# model_pipeline.py  --  Unified ML Pipeline (Steps 11-15)
# =============================================================
# Covers all remaining pipeline steps in one script:
#
#   Step 11: Model Training
#            - RandomForest, XGBoost, LightGBM, CatBoost
#            - Stratified 5-Fold CV + class weights / scale_pos_weight
#
#   Step 11: Hyperparameter Tuning
#            - RandomizedSearchCV (50 iterations) on best CV model
#            - Focus: depth, number of trees, learning rate
#
#   Step 12: Model Evaluation
#            - ROC-AUC, PR-AUC, F1, Recall, Precision, Accuracy
#            - Confusion matrix at default (0.5) and tuned threshold
#
#   Step 13: Threshold Tuning
#            - Sweep 0.10 -> 0.90 in steps of 0.05
#            - Find optimal threshold by F1 and by Recall
#
#   Step 14: Explainability (SHAP)
#            - Global: summary plot (top 15 features)
#            - Local:  waterfall for a churned & retained customer
#
#   Step 15: Propensity Segmentation
#            - Low  < 0.30
#            - Medium 0.30 - 0.70
#            - High > 0.70
#            - Output: reports/propensity_segmentation.csv

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # non-interactive backend (saves to file)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     RandomizedSearchCV)
from sklearn.metrics         import (roc_auc_score, average_precision_score,
                                     f1_score, precision_score, recall_score,
                                     accuracy_score, confusion_matrix,
                                     precision_recall_curve, roc_curve)
import xgboost as xgb
import shap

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
TRAIN_PATH   = os.path.join("data", "processed", "train_preprocessed.csv")
TEST_PATH    = os.path.join("data", "processed", "test_preprocessed.csv")
MODELS_DIR   = "models"
REPORTS_DIR  = "reports"
TARGET_COL   = "Churn"
N_SPLITS     = 5
RANDOM_STATE = 42
N_ITER       = 50
SHAP_SAMPLE  = 300    # rows to use for SHAP (speed vs accuracy trade-off)

# Propensity bands (per spec)
BANDS = {"Low": (0.0, 0.30), "Medium": (0.30, 0.70), "High": (0.70, 1.01)}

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

def band(p):
    if p < 0.30:  return "Low"
    if p < 0.70:  return "Medium"
    return "High"

# ---------------------------------------------------------------------------
# STEP 11a: Model definitions
# ---------------------------------------------------------------------------
def build_models(spw):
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
# STEP 11a: Stratified K-Fold CV
# ---------------------------------------------------------------------------
def run_cv(models, X, y):
    sec("STEP 11: MODEL TRAINING  --  Stratified " + str(N_SPLITS) + "-Fold CV")
    print("\n  Class weights / scale_pos_weight active for all models.")
    print("  Churn rate per fold: " + str(round(y.mean() * 100, 1)) + "%\n")

    cv      = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "f1", "precision", "recall", "accuracy"]
    results = {}

    for name, model in models.items():
        print("  Training: " + name + " ...")
        out = cross_validate(model, X, y, cv=cv, scoring=scoring,
                             return_train_score=False, n_jobs=1)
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
        print("    F1        = " + str(r["F1"]) + "  |  Recall = " + str(r["Recall"]))

    # Comparison table
    sub("CV Comparison Table  (sorted by ROC-AUC)")
    ranked = sorted(results.items(), key=lambda x: x[1]["ROC-AUC"], reverse=True)
    print("  {:<16}  {:>9}  {:>8}  {:>7}  {:>10}  {:>8}".format(
        "Model", "ROC-AUC", "AUC std", "F1", "Precision", "Recall"))
    print("  " + "-" * 66)
    for rank, (name, res) in enumerate(ranked, 1):
        tag = "  BEST" if rank == 1 else ""
        print("  {:<16}  {:>9}  {:>8}  {:>7}  {:>10}  {:>8}{}".format(
            name, res["ROC-AUC"], res["AUC_std"],
            res["F1"], res["Precision"], res["Recall"], tag))

    best_name = ranked[0][0]
    print("\n  Winner: " + best_name + "  (highest CV ROC-AUC = " + str(ranked[0][1]["ROC-AUC"]) + ")")
    return results, best_name

# ---------------------------------------------------------------------------
# STEP 11b: Hyperparameter Tuning (RandomizedSearchCV)
# ---------------------------------------------------------------------------
def build_search_space(name, spw):
    spaces = {
        "RandomForest": {
            "n_estimators":      [100, 200, 300, 400, 500],
            "max_depth":         [None, 4, 6, 8, 10, 15, 20],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf":  [1, 2, 4, 8],
            "max_features":      ["sqrt", "log2", 0.3, 0.5, 0.7],
            "bootstrap":         [True, False],
        },
        "XGBoost": {
            "n_estimators":     [100, 200, 300, 400, 500],
            "max_depth":        [3, 4, 5, 6, 7, 8, 9],
            "learning_rate":    [0.005, 0.01, 0.05, 0.1, 0.2],
            "subsample":        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "reg_alpha":        [0, 0.01, 0.1, 0.5, 1.0, 2.0],
            "reg_lambda":       [0.5, 1.0, 1.5, 2.0, 3.0],
            "min_child_weight": [1, 3, 5, 7],
            "scale_pos_weight": [spw],
        },
        "LightGBM": {
            "n_estimators":      [100, 200, 300, 400, 500],
            "num_leaves":        [15, 20, 31, 50, 70, 100],
            "max_depth":         [-1, 4, 6, 8, 10],
            "learning_rate":     [0.005, 0.01, 0.05, 0.1, 0.2],
            "subsample":         [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree":  [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "min_child_samples": [5, 10, 20, 30, 50],
            "reg_alpha":         [0, 0.01, 0.1, 0.5, 1.0],
            "reg_lambda":        [0, 0.1, 0.5, 1.0, 2.0],
        },
        "CatBoost": {
            "iterations":          [100, 200, 300, 400, 500],
            "depth":               [3, 4, 5, 6, 7, 8, 9, 10],
            "learning_rate":       [0.005, 0.01, 0.05, 0.1, 0.2],
            "l2_leaf_reg":         [1, 2, 3, 5, 7, 9, 11],
            "bagging_temperature": [0, 0.5, 1.0, 2.0],
            "random_strength":     [1, 2, 5, 10],
        },
    }
    return spaces.get(name, {})

def tune_model(name, base_model, X, y, spw):
    sec("STEP 11b: HYPERPARAMETER TUNING  --  " + name)
    space = build_search_space(name, spw)
    cv    = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    print("  Method     : RandomizedSearchCV  (faster than GridSearch)")
    print("  Iterations : " + str(N_ITER) + "  random combinations sampled")
    print("  CV folds   : " + str(N_SPLITS) + "  (stratified)")
    print("  Scoring    : ROC-AUC")
    print("  Focus params searched:")

    focus = ["n_estimators", "iterations", "max_depth", "depth",
             "num_leaves", "learning_rate"]
    for k in focus:
        if k in space:
            print("    " + k + " : " + str(space[k]))
    print("  Regularisation params: " +
          str([k for k in space if k not in focus]))
    print("\n  Searching ... (this may take a few minutes)")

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
    )
    search.fit(X, y)

    print("  Best CV ROC-AUC : " + str(round(search.best_score_, 4)))
    print("  Best Parameters :")
    for k, v in search.best_params_.items():
        marker = "  (FOCUS)" if k in focus else ""
        print("    " + str(k) + " = " + str(v) + marker)

    return search.best_estimator_, search.best_params_, search.best_score_

# ---------------------------------------------------------------------------
# STEP 12: Model Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    cm     = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": threshold,
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "pr_auc":    round(average_precision_score(y_test, y_prob), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "y_prob": y_prob,
    }

def print_evaluation(m, label):
    sub("Evaluation at threshold = " + str(m["threshold"]) + "  [" + label + "]")
    print("  Metric              Score   Note")
    print("  " + "-" * 60)
    print("  ROC-AUC          {:>7.4f}   Primary metric (threshold-independent)".format(m["roc_auc"]))
    print("  PR-AUC           {:>7.4f}   Precision-Recall AUC (better for imbalance)".format(m["pr_auc"]))
    print("  F1-Score         {:>7.4f}".format(m["f1"]))
    print("  Precision        {:>7.4f}   Of flagged churners, how many truly churn".format(m["precision"]))
    print("  Recall           {:>7.4f}   Of real churners, how many we caught".format(m["recall"]))
    print("  Accuracy         {:>7.4f}".format(m["accuracy"]))
    print("\n  Confusion Matrix (rows=Actual, cols=Predicted):")
    print("              Pred No   Pred Yes")
    print("  Actual No   {:>7}   {:>7}   (TN={}, FP={})".format(m["tn"], m["fp"], m["tn"], m["fp"]))
    print("  Actual Yes  {:>7}   {:>7}   (FN={}, TP={})".format(m["fn"], m["tp"], m["fn"], m["tp"]))
    total = m["tp"] + m["fn"]
    print("\n  Churn catch: " + str(m["tp"]) + " caught / " + str(total) +
          " total  (" + str(round(m["recall"] * 100, 1)) + "% recall)")

def save_roc_pr_curves(model, X_test, y_test, name):
    y_prob = model.predict_proba(X_test)[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Model: " + name, fontsize=13, fontweight="bold")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    axes[0].plot(fpr, tpr, color="#6C63FF", lw=2,
                 label="ROC-AUC = " + str(round(auc, 4)))
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    # Precision-Recall Curve
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob)
    prauc = average_precision_score(y_test, y_prob)
    axes[1].plot(rec_arr, prec_arr, color="#FF6584", lw=2,
                 label="PR-AUC = " + str(round(prauc, 4)))
    axes[1].axhline(y=y_test.mean(), color="k", linestyle="--",
                    lw=1, alpha=0.5, label="Baseline")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "roc_pr_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] ROC + PR curves -> " + path)

def save_confusion_matrix(m_default, m_tuned, name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Confusion Matrices  --  " + name, fontsize=12, fontweight="bold")

    for ax, m, title in [
        (axes[0], m_default, "Threshold = 0.50 (Default)"),
        (axes[1], m_tuned,   "Threshold = " + str(m_tuned["threshold"]) + " (Tuned)"),
    ]:
        cm_arr = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Pred No", "Pred Yes"],
                    yticklabels=["Actual No", "Actual Yes"])
        ax.set_title(title + "\n  F1=" + str(m["f1"]) +
                     "  Recall=" + str(m["recall"]))

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] Confusion matrices -> " + path)

# ---------------------------------------------------------------------------
# STEP 13: Threshold Tuning
# ---------------------------------------------------------------------------
def tune_threshold(model, X_test, y_test):
    sec("STEP 13: THRESHOLD TUNING")
    print("\n  Why tune threshold?")
    print("  Default 0.5 is not always optimal for imbalanced data.")
    print("  Business may prefer catching MORE churners (higher Recall)")
    print("  even at the cost of more false positives (lower Precision).")
    print("\n  Sweeping thresholds from 0.10 to 0.90:\n")

    y_prob = model.predict_proba(X_test)[:, 1]
    thresholds = np.arange(0.10, 0.91, 0.05).round(2)
    rows = []

    print("  {:<10}  {:>8}  {:>8}  {:>10}  {:>8}".format(
        "Threshold", "F1", "Recall", "Precision", "Accuracy"))
    print("  " + "-" * 52)

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1   = round(f1_score(y_test, y_pred, zero_division=0), 4)
        rec  = round(recall_score(y_test, y_pred, zero_division=0), 4)
        prec = round(precision_score(y_test, y_pred, zero_division=0), 4)
        acc  = round(accuracy_score(y_test, y_pred), 4)
        rows.append({"threshold": t, "f1": f1, "recall": rec,
                     "precision": prec, "accuracy": acc})
        print("  {:<10}  {:>8}  {:>8}  {:>10}  {:>8}".format(t, f1, rec, prec, acc))

    df = pd.DataFrame(rows)

    # Best F1 threshold
    best_f1_row  = df.loc[df["f1"].idxmax()]
    # Best recall threshold where precision is still reasonable (> 0.35)
    prec_filter  = df[df["precision"] > 0.35]
    best_rec_row = prec_filter.loc[prec_filter["recall"].idxmax()] if len(prec_filter) > 0 else best_f1_row

    sub("Optimal Thresholds")
    print("  Best F1 threshold    : " + str(best_f1_row["threshold"]) +
          "  ->  F1=" + str(best_f1_row["f1"]) +
          "  Recall=" + str(best_f1_row["recall"]) +
          "  Precision=" + str(best_f1_row["precision"]))
    print("  Best Recall threshold: " + str(best_rec_row["threshold"]) +
          "  ->  F1=" + str(best_rec_row["f1"]) +
          "  Recall=" + str(best_rec_row["recall"]) +
          "  Precision=" + str(best_rec_row["precision"]))
    print("\n  Recommendation: use " + str(best_f1_row["threshold"]) +
          " for balanced performance,")
    print("                  or " + str(best_rec_row["threshold"]) +
          " if catching churners is the top priority.")

    # Save threshold sweep plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(df["threshold"], df["f1"],        label="F1",        color="#6C63FF", lw=2)
    axes[0].plot(df["threshold"], df["recall"],    label="Recall",    color="#FF6584", lw=2)
    axes[0].plot(df["threshold"], df["precision"], label="Precision", color="#43B89C", lw=2)
    axes[0].axvline(x=best_f1_row["threshold"],  color="#6C63FF", linestyle="--", alpha=0.6, label="Best F1 threshold")
    axes[0].axvline(x=best_rec_row["threshold"], color="#FF6584", linestyle="--", alpha=0.6, label="Best Recall threshold")
    axes[0].set_xlabel("Threshold")
    axes[0].set_title("F1 / Recall / Precision vs Threshold")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["threshold"], df["accuracy"], color="#FFA62B", lw=2)
    axes[1].set_xlabel("Threshold")
    axes[1].set_title("Accuracy vs Threshold")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "threshold_tuning.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  [SAVED] Threshold sweep plot -> " + path)

    return float(best_f1_row["threshold"]), float(best_rec_row["threshold"])

# ---------------------------------------------------------------------------
# STEP 14: SHAP Explainability
# ---------------------------------------------------------------------------
def run_shap(model, X_test, y_test, model_name):
    sec("STEP 14: SHAP EXPLAINABILITY")

    # Sample for speed
    sample_size = min(SHAP_SAMPLE, len(X_test))
    X_shap = X_test.sample(sample_size, random_state=RANDOM_STATE).reset_index(drop=True)
    y_shap = y_test.values[:sample_size]

    print("  Computing SHAP values on " + str(sample_size) + " test samples...")

    try:
        explainer  = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(X_shap)
        exp_val    = explainer.expected_value
        # RF returns list [class0, class1]; others return 2D array
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
            exp_val   = exp_val[1] if hasattr(exp_val, "__len__") else exp_val
        shap_ok = True
    except Exception as e:
        print("  [WARN] SHAP TreeExplainer failed: " + str(e))
        print("         Trying generic Explainer...")
        try:
            explainer  = shap.Explainer(model, X_shap)
            shap_exp   = explainer(X_shap)
            shap_vals  = shap_exp.values
            if shap_vals.ndim == 3:
                shap_vals = shap_vals[:, :, 1]
            exp_val   = shap_exp.base_values[0]
            shap_ok = True
        except Exception as e2:
            print("  [WARN] SHAP failed entirely: " + str(e2))
            shap_ok = False

    if not shap_ok:
        print("  SHAP plots skipped due to compatibility issue.")
        return

    # ---- Global Summary Plot ----
    sub("Global SHAP Summary  (top 15 features by mean |SHAP|)")
    mean_abs = np.abs(shap_vals).mean(axis=0)
    feat_imp = pd.Series(mean_abs, index=X_shap.columns).sort_values(ascending=False)
    print("\n  Feature                              Mean |SHAP|")
    print("  " + "-" * 50)
    for feat, val in feat_imp.head(15).items():
        bar = int(val * 40 / (feat_imp.max() + 1e-9))
        print("  {:<38}  {:>6.4f}  {}".format(feat, val, "#" * bar))

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_shap, show=False, max_display=15,
                      plot_type="dot")
    plt.title("SHAP Summary Plot  --  " + model_name, fontsize=12, fontweight="bold")
    plt.tight_layout()
    path_global = os.path.join(REPORTS_DIR, "shap_global_summary.png")
    plt.savefig(path_global, dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  [SAVED] Global SHAP summary -> " + path_global)

    # Bar chart of feature importance
    plt.figure(figsize=(8, 6))
    feat_imp.head(15).sort_values().plot(kind="barh", color="#6C63FF")
    plt.xlabel("Mean |SHAP Value|")
    plt.title("Feature Importance  (SHAP)  --  " + model_name, fontweight="bold")
    plt.tight_layout()
    path_bar = os.path.join(REPORTS_DIR, "shap_feature_importance.png")
    plt.savefig(path_bar, dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] Feature importance bar -> " + path_bar)

    # ---- Local SHAP: one churned customer ----
    sub("Local SHAP  --  Individual Customer Explanations")

    def save_local_shap(idx, label, fname):
        try:
            shap_explanation = shap.Explanation(
                values       = shap_vals[idx],
                base_values  = float(exp_val) if not hasattr(exp_val, "__len__") else float(exp_val[idx]),
                data         = X_shap.iloc[idx].values,
                feature_names= list(X_shap.columns),
            )
            plt.figure(figsize=(10, 5))
            shap.plots.waterfall(shap_explanation, show=False, max_display=15)
            plt.title(label, fontsize=10, fontweight="bold")
            plt.tight_layout()
            path = os.path.join(REPORTS_DIR, fname)
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print("  [SAVED] " + label + " -> " + path)
        except Exception as e:
            print("  [WARN] Local SHAP for " + label + " failed: " + str(e))

    # Find a churned sample in X_shap
    y_shap_ser = pd.Series(y_shap)
    churned_idx    = y_shap_ser[y_shap_ser == 1].index
    retained_idx   = y_shap_ser[y_shap_ser == 0].index

    if len(churned_idx) > 0:
        save_local_shap(churned_idx[0],  "Local SHAP: Churned Customer",  "shap_local_churner.png")
    if len(retained_idx) > 0:
        save_local_shap(retained_idx[0], "Local SHAP: Retained Customer", "shap_local_retained.png")

    print("\n  SHAP Interpretation Guide:")
    print("    - Features in RED push prediction TOWARD churn")
    print("    - Features in BLUE push prediction AWAY from churn")
    print("    - Bar length = magnitude of impact on this customer")

# ---------------------------------------------------------------------------
# STEP 15: Propensity Segmentation
# ---------------------------------------------------------------------------
def run_segmentation(model, X_test, y_test):
    sec("STEP 15: PROPENSITY SEGMENTATION")

    y_prob = model.predict_proba(X_test)[:, 1]

    seg_df = X_test.copy().reset_index(drop=True)
    seg_df["churn_probability"] = y_prob.round(4)
    seg_df["churn_band"]        = [band(p) for p in y_prob]
    seg_df["actual_churn"]      = y_test.values

    # Summary
    sub("Band Distribution")
    print("  {:<10}  {:>8}  {:>10}  {:>15}  {:>14}".format(
        "Band", "Range", "Customers", "Actual Churners", "Churn Rate (%)"))
    print("  " + "-" * 65)
    order = ["High", "Medium", "Low"]
    for b in order:
        lo, hi = BANDS[b]
        subset = seg_df[seg_df["churn_band"] == b]
        n      = len(subset)
        churned = subset["actual_churn"].sum()
        rate   = round(churned / n * 100, 1) if n > 0 else 0
        rng    = str(lo) + " - " + str(round(hi, 2))
        print("  {:<10}  {:>8}  {:>10}  {:>15}  {:>14}".format(
            b, rng, n, int(churned), rate))

    # Recommended actions
    sub("Business Recommendations")
    print("  HIGH  (prob > 0.70) : Immediate intervention -- personal outreach, retention offer")
    print("  MEDIUM (0.30-0.70)  : Targeted campaigns -- discount offer, loyalty reward")
    print("  LOW   (prob < 0.30) : Monitor only -- no immediate action needed")

    # Save segmentation CSV
    os.makedirs(REPORTS_DIR, exist_ok=True)
    seg_path = os.path.join(REPORTS_DIR, "propensity_segmentation.csv")
    seg_df.to_csv(seg_path, index=False)
    print("\n  [SAVED] Segmentation output -> " + seg_path)
    print("  Columns: churn_probability | churn_band | actual_churn | all features")

    # Band distribution bar chart
    band_counts = seg_df["churn_band"].value_counts().reindex(order)
    colors = {"High": "#FF6584", "Medium": "#FFA62B", "Low": "#43B89C"}
    plt.figure(figsize=(7, 4))
    plt.bar(band_counts.index, band_counts.values,
            color=[colors[b] for b in band_counts.index])
    for i, (b, v) in enumerate(zip(band_counts.index, band_counts.values)):
        plt.text(i, v + 5, str(v), ha="center", va="bottom", fontweight="bold")
    plt.title("Propensity Segmentation -- Customer Distribution", fontweight="bold")
    plt.xlabel("Churn Risk Band")
    plt.ylabel("Number of Customers")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path_seg = os.path.join(REPORTS_DIR, "propensity_segmentation.png")
    plt.savefig(path_seg, dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] Segmentation chart -> " + path_seg)

    return seg_df

# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def run_pipeline():
    sec("FULL ML PIPELINE  --  Churn Prediction")

    sub("Loading data")
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)
    X_train  = train_df.drop(columns=[TARGET_COL])
    y_train  = train_df[TARGET_COL]
    X_test   = test_df.drop(columns=[TARGET_COL])
    y_test   = test_df[TARGET_COL]
    spw      = get_spw(y_train)

    print("  Train  : " + str(X_train.shape))
    print("  Test   : " + str(X_test.shape))
    print("  Churn  : " + str(round(y_train.mean() * 100, 2)) + "%")
    print("  SPW    : " + str(spw))
    print("  LGBM   : " + ("Available" if LGBM_AVAILABLE else "Not installed"))
    print("  CatBoost: " + ("Available" if CATBOOST_AVAILABLE else "Not installed"))

    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ----------------------------------------------------------
    # Step 11a: CV Comparison
    # ----------------------------------------------------------
    models = build_models(spw)
    cv_results, best_name = run_cv(models, X_train, y_train)

    # Save CV report
    cv_df = pd.DataFrame(cv_results).T.reset_index()
    cv_df.columns = ["Model"] + list(cv_df.columns[1:])
    cv_df.to_csv(os.path.join(REPORTS_DIR, "cv_comparison.csv"), index=False)

    # ----------------------------------------------------------
    # Step 11b: Hyperparameter Tuning on best model
    # ----------------------------------------------------------
    tuned_model, best_params, best_cv_auc = tune_model(
        best_name, models[best_name], X_train, y_train, spw)

    # Save tuned model
    joblib.dump(tuned_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(list(X_train.columns), os.path.join(MODELS_DIR, "feature_names.pkl"))
    print("\n  [SAVED] Tuned " + best_name + " -> models/best_model.pkl")

    # Also train base models on full train set and save
    for name, model in models.items():
        model.fit(X_train, y_train)
        joblib.dump(model, os.path.join(MODELS_DIR, name.lower() + "_model.pkl"))

    # ----------------------------------------------------------
    # Step 12: Evaluation at default (0.5) threshold
    # ----------------------------------------------------------
    sec("STEP 12: MODEL EVALUATION")
    m_default = evaluate_model(tuned_model, X_test, y_test, threshold=0.5)
    print_evaluation(m_default, "Default threshold")

    save_roc_pr_curves(tuned_model, X_test, y_test, best_name + " (Tuned)")

    # ----------------------------------------------------------
    # Step 13: Threshold Tuning
    # ----------------------------------------------------------
    best_f1_thr, best_rec_thr = tune_threshold(tuned_model, X_test, y_test)

    # Evaluate at best-F1 tuned threshold
    m_tuned = evaluate_model(tuned_model, X_test, y_test, threshold=best_f1_thr)
    print_evaluation(m_tuned, "Tuned threshold")

    # Side-by-side confusion matrix comparison
    save_confusion_matrix(m_default, m_tuned, best_name + " (Tuned)")

    # Summary: before vs after threshold
    sub("Default vs Tuned Threshold  --  Key Metrics")
    print("  {:<12}  {:>9}  {:>7}  {:>10}  {:>8}".format(
        "Threshold", "ROC-AUC", "F1", "Precision", "Recall"))
    print("  " + "-" * 52)
    for m, lbl in [(m_default, "0.50 (default)"), (m_tuned, str(best_f1_thr) + " (tuned)")]:
        print("  {:<12}  {:>9}  {:>7}  {:>10}  {:>8}".format(
            lbl, m["roc_auc"], m["f1"], m["precision"], m["recall"]))

    # ----------------------------------------------------------
    # Step 14: SHAP Explainability
    # ----------------------------------------------------------
    run_shap(tuned_model, X_test, y_test, best_name)

    # ----------------------------------------------------------
    # Step 15: Propensity Segmentation
    # ----------------------------------------------------------
    seg_df = run_segmentation(tuned_model, X_test, y_test)

    # ----------------------------------------------------------
    # Final Summary
    # ----------------------------------------------------------
    sec("PIPELINE COMPLETE  --  SUMMARY")
    print("  Best Model        : " + best_name + "  (CV AUC=" + str(round(best_cv_auc, 4)) + ")")
    print("  Test ROC-AUC      : " + str(m_default["roc_auc"]) + "  (threshold-independent)")
    print("  Test PR-AUC       : " + str(m_default["pr_auc"]))
    print("  At thresh 0.50    : F1=" + str(m_default["f1"]) +
          "  Recall=" + str(m_default["recall"]) +
          "  Precision=" + str(m_default["precision"]))
    print("  At thresh " + str(best_f1_thr) + "    : F1=" + str(m_tuned["f1"]) +
          "  Recall=" + str(m_tuned["recall"]) +
          "  Precision=" + str(m_tuned["precision"]))
    high  = len(seg_df[seg_df["churn_band"] == "High"])
    med   = len(seg_df[seg_df["churn_band"] == "Medium"])
    low   = len(seg_df[seg_df["churn_band"] == "Low"])
    print("  Segmentation      : High=" + str(high) + "  Medium=" + str(med) + "  Low=" + str(low))
    print("\n  Output files:")
    print("    models/best_model.pkl")
    print("    models/feature_names.pkl")
    print("    reports/cv_comparison.csv")
    print("    reports/roc_pr_curves.png")
    print("    reports/threshold_tuning.png")
    print("    reports/confusion_matrices.png")
    print("    reports/shap_global_summary.png")
    print("    reports/shap_feature_importance.png")
    print("    reports/shap_local_churner.png")
    print("    reports/shap_local_retained.png")
    print("    reports/propensity_segmentation.csv")
    print("    reports/propensity_segmentation.png")

    return tuned_model, m_default, m_tuned, seg_df


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    for p in [TRAIN_PATH, TEST_PATH]:
        if not os.path.exists(p):
            print("[ERROR] File not found: " + p)
            print("        Run  python src/preprocessing.py  first.")
            sys.exit(1)
    run_pipeline()
