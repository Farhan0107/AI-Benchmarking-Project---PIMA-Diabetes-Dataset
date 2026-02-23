import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)

# =========================
# Load Dataset
# =========================
df = pd.read_csv("data/pima_diabetes_clean.csv")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

os.makedirs("outputs", exist_ok=True)

# =========================
# LOGISTIC REGRESSION
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

start = time.time()

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)

lr_train_time = time.time() - start

y_pred_lr = lr.predict(X_test_scaled)
y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]

cm_lr = confusion_matrix(y_test, y_pred_lr)
tn_lr, fp_lr, fn_lr, tp_lr = cm_lr.ravel()

specificity_lr = tn_lr / (tn_lr + fp_lr)
serious_error_lr = fn_lr / len(y_test)

lr_metrics = {
    "accuracy": accuracy_score(y_test, y_pred_lr),
    "precision": precision_score(y_test, y_pred_lr),
    "recall_sensitivity": recall_score(y_test, y_pred_lr),
    "specificity": specificity_lr,
    "f1_score": f1_score(y_test, y_pred_lr),
    "auc_roc": roc_auc_score(y_test, y_prob_lr),
    "serious_error_rate": serious_error_lr,
    "cv_f1_mean": cross_val_score(
        lr, scaler.fit_transform(X), y, cv=5, scoring="f1"
    ).mean(),
    "training_time_seconds": lr_train_time
}

with open("outputs/metrics_logistic_regression.json", "w") as f:
    json.dump(lr_metrics, f, indent=4)

# Threshold Fairness Test (0.3)
threshold = 0.3
y_pred_lr_03 = (y_prob_lr >= threshold).astype(int)

cm_lr_03 = confusion_matrix(y_test, y_pred_lr_03)
tn_lr_03, fp_lr_03, fn_lr_03, tp_lr_03 = cm_lr_03.ravel()

print("\nLogistic Regression @ Threshold 0.3")
print("Recall:", tp_lr_03 / (tp_lr_03 + fn_lr_03))
print("Specificity:", tn_lr_03 / (tn_lr_03 + fp_lr_03))

# Feature Importance
plt.figure(figsize=(8,5))
coef = pd.Series(lr.coef_[0], index=X.columns)
coef.sort_values().plot(kind="barh")
plt.title("Logistic Regression Feature Importance")
plt.savefig("outputs/06_lr_feature_importance.png")
plt.close()

# =========================
# RANDOM FOREST
# =========================
start = time.time()

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

rf_train_time = time.time() - start

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

cm_rf = confusion_matrix(y_test, y_pred_rf)
tn_rf, fp_rf, fn_rf, tp_rf = cm_rf.ravel()

specificity_rf = tn_rf / (tn_rf + fp_rf)
serious_error_rf = fn_rf / len(y_test)

rf_metrics = {
    "accuracy": accuracy_score(y_test, y_pred_rf),
    "precision": precision_score(y_test, y_pred_rf),
    "recall_sensitivity": recall_score(y_test, y_pred_rf),
    "specificity": specificity_rf,
    "f1_score": f1_score(y_test, y_pred_rf),
    "auc_roc": roc_auc_score(y_test, y_prob_rf),
    "serious_error_rate": serious_error_rf,
    "cv_f1_mean": cross_val_score(
        rf, X, y, cv=5, scoring="f1"
    ).mean(),
    "training_time_seconds": rf_train_time
}

with open("outputs/metrics_random_forest.json", "w") as f:
    json.dump(rf_metrics, f, indent=4)

# Threshold Fairness Test (0.3)
y_pred_rf_03 = (y_prob_rf >= threshold).astype(int)

cm_rf_03 = confusion_matrix(y_test, y_pred_rf_03)
tn_rf_03, fp_rf_03, fn_rf_03, tp_rf_03 = cm_rf_03.ravel()

print("\nRandom Forest @ Threshold 0.3")
print("Recall:", tp_rf_03 / (tp_rf_03 + fn_rf_03))
print("Specificity:", tn_rf_03 / (tn_rf_03 + fp_rf_03))

# Feature Importance
plt.figure(figsize=(8,5))
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh")
plt.title("Random Forest Feature Importance")
plt.savefig("outputs/07_rf_feature_importance.png")
plt.close()

# =========================
# Master Comparison Table
# =========================
master_df = pd.DataFrame([
    ["Logistic Regression", lr_metrics["accuracy"], lr_metrics["precision"],
     lr_metrics["recall_sensitivity"], lr_metrics["specificity"],
     lr_metrics["f1_score"], lr_metrics["auc_roc"],
     lr_metrics["serious_error_rate"], lr_metrics["training_time_seconds"]],
    
    ["Random Forest", rf_metrics["accuracy"], rf_metrics["precision"],
     rf_metrics["recall_sensitivity"], rf_metrics["specificity"],
     rf_metrics["f1_score"], rf_metrics["auc_roc"],
     rf_metrics["serious_error_rate"], rf_metrics["training_time_seconds"]],
], columns=[
    "Model", "Accuracy", "Precision", "Recall",
    "Specificity", "F1", "AUC",
    "Serious_Error_Rate", "Training_Time"
])

master_df.to_csv("outputs/week1_master_comparison.csv", index=False)

print("\nLogistic Regression Metrics:")
for k, v in lr_metrics.items():
    print(f"{k}: {v}")

print("\nRandom Forest Metrics:")
for k, v in rf_metrics.items():
    print(f"{k}: {v}")

print("\nWeek 1 master comparison saved.")