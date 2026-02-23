import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

# Load clean dataset
df = pd.read_csv("data/pima_diabetes_clean.csv")

# =========================
# Rule-Based Scoring Function
# =========================
def rule_based_prediction(row):
    score = 0
    
    if row["Glucose"] >= 140:
        score += 2
    elif row["Glucose"] >= 126:
        score += 1
        
    if row["BMI"] >= 30:
        score += 1
        
    if row["Age"] >= 45:
        score += 1
        
    if row["Pregnancies"] >= 3:
        score += 1
        
    if row["DiabetesPedigreeFunction"] >= 0.5:
        score += 1
        
    if row["BloodPressure"] >= 90:
        score += 1
        
    return 1 if score >= 2 else 0, score


# =========================
# Apply Rule-Based System
# =========================
predictions = []
scores = []

for _, row in df.iterrows():
    pred, score = rule_based_prediction(row)
    predictions.append(pred)
    scores.append(score)

df["Rule_Prediction"] = predictions
df["Rule_Score"] = scores

# True labels
y_true = df["Outcome"]
y_pred = df["Rule_Prediction"]

# =========================
# Metrics
# =========================
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
auc = roc_auc_score(y_true, scores)

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp)
serious_error_rate = fn / len(df)

# =========================
# Save Metrics
# =========================
metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall_sensitivity": recall,
    "specificity": specificity,
    "f1_score": f1,
    "auc_roc": auc,
    "false_negatives": int(fn),
    "false_positives": int(fp),
    "serious_error_rate": serious_error_rate
}

os.makedirs("outputs", exist_ok=True)

with open("outputs/metrics_rule_based.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nRule-Based Metrics:")
for k, v in metrics.items():
    print(f"{k}: {v}")

# =========================
# Confusion Matrix Plot
# =========================
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Rule-Based Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/04_rule_based_results.png")
plt.close()

# =========================
# ROC Curve
# =========================
fpr, tpr, _ = roc_curve(y_true, scores)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Rule-Based ROC Curve")
plt.legend()
plt.savefig("outputs/05_rule_based_roc.png")
plt.close()

print("\nPlots saved in outputs folder.")


# =========================
# Append to Master Comparison Table
# =========================

rule_row = pd.DataFrame([[
    "Rule-Based",
    accuracy,
    precision,
    recall,
    specificity,
    f1,
    auc,
    serious_error_rate,
    0.0  # No training time for rule-based
]], columns=[
    "Model", "Accuracy", "Precision", "Recall",
    "Specificity", "F1", "AUC",
    "Serious_Error_Rate", "Training_Time"
])

master_path = "outputs/week1_master_comparison.csv"

if os.path.exists(master_path):
    master_df = pd.read_csv(master_path)
    master_df = master_df[master_df["Model"] != "Rule-Based"]
    master_df = pd.concat([master_df, rule_row], ignore_index=True)
else:
    master_df = rule_row

master_df.to_csv(master_path, index=False)

print("\nRule-Based appended to master comparison table.")