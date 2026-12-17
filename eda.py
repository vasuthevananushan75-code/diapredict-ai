import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv("data/diabetes_cleaned.csv")

Path("reports").mkdir(exist_ok=True)

plt.style.use("dark_background")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

fig.suptitle(
    "DIAPREDICT AI - Exploratory Data Analysis",
    fontsize=24,
    color="cyan"
)

# Diabetes distribution
sns.countplot(
    data=df,
    x="Outcome",
    color="deepskyblue",
    ax=axes[0, 0]
)
axes[0, 0].set_title("Diabetes Class Distribution")
axes[0, 0].set_xticks([0, 1])
axes[0, 0].set_xticklabels(["Negative", "Positive"])

# Glucose distribution
sns.histplot(
    data=df,
    x="Glucose",
    hue="Outcome",
    kde=True,
    ax=axes[0, 1]
)
axes[0, 1].set_title("Glucose Distribution")

# BMI distribution
sns.histplot(
    data=df,
    x="BMI",
    hue="Outcome",
    kde=True,
    ax=axes[0, 2]
)
axes[0, 2].set_title("BMI Distribution")

# Age distribution
sns.histplot(
    data=df,
    x="Age",
    hue="Outcome",
    kde=True,
    ax=axes[1, 0]
)
axes[1, 0].set_title("Age Distribution")

# Missing values
missing = df.isnull().sum()
missing = missing[missing > 0]

missing.plot(
    kind="bar",
    color="orange",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Missing Values")
axes[1, 1].tick_params(axis="x", rotation=35)

# Correlation heatmap
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    ax=axes[1, 2]
)
axes[1, 2].set_title("Correlation Heatmap")

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "reports/diabetes_eda.png",
    dpi=300,
    bbox_inches="tight"
)

print("===== EDA COMPLETE =====")
print("6 visualizations generated successfully!")
print("Saved: reports/diabetes_eda.png")

plt.close()

