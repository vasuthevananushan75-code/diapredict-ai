import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# Load trained model and testing dataset
model = joblib.load("models/diabetes_model.joblib")

df = pd.read_csv("data/test_set.csv")

X_test = df.drop(columns=["Outcome"])
y_test = df["Outcome"]

# Generate predictions
y_pred = model.predict(X_test)
y_score = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_score)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp)

print("===== FINAL MODEL EVALUATION =====")

print("Testing Records:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("Specificity:", round(specificity * 100, 2), "%")
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"],
    zero_division=0
))

# Save evaluation results
results = {
    "model": type(model.named_steps["classifier"]).__name__,
    "testing_records": int(len(X_test)),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "specificity": float(specificity),
    "f1_score": float(f1),
    "roc_auc": float(auc),
    "confusion_matrix": cm.tolist()
}

with open("reports/final_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

# Generate evaluation graphs
plt.style.use("dark_background")

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 6),
    layout="constrained"
)

fig.suptitle(
    "DIAPREDICT AI - Final Model Evaluation",
    fontsize=22,
    color="cyan"
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"],
    ax=axes[0]
)

axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Predicted Class")
axes[0].set_ylabel("Actual Class")

fpr, tpr, _ = roc_curve(y_test, y_score)

axes[1].plot(
    fpr,
    tpr,
    color="cyan",
    label=f"AUC = {auc:.3f}"
)

axes[1].plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

axes[1].set_title("ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()

names = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
values = [accuracy, precision, recall, f1, auc]

axes[2].bar(
    names,
    values,
    color=["cyan", "limegreen", "orange", "purple", "royalblue"]
)

axes[2].set_ylim(0, 1.1)
axes[2].set_title("Model Performance")
axes[2].tick_params(axis="x", rotation=25)

for i, value in enumerate(values):
    axes[2].text(
        i,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

plt.savefig(
    "reports/final_evaluation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nEvaluation report saved successfully!")
print("===== TESTING COMPLETE =====")
