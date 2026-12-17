import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, precision_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier

df = pd.read_csv("data/diabetes_cleaned.csv")

X = df.drop(columns=["Outcome"])
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("===== DIAPREDICT AI =====")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Baseline": DummyClassifier(strategy="most_frequent")
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []
best_score = -1
best_model = None
best_name = None

for name, model in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc"
        }
    )

    result = {
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1": scores["test_f1"].mean(),
        "ROC_AUC": scores["test_roc_auc"].mean()
    }

    results.append(result)

    print("\nModel:", name)
    print("Accuracy:", round(result["Accuracy"], 4))
    print("Precision:", round(result["Precision"], 4))
    print("Recall:", round(result["Recall"], 4))
    print("F1:", round(result["F1"], 4))
    print("ROC-AUC:", round(result["ROC_AUC"], 4))

    if name != "Baseline" and result["ROC_AUC"] > best_score:
        best_score = result["ROC_AUC"]
        best_model = pipeline
        best_name = name

best_model.fit(X_train, y_train)

joblib.dump(
    best_model,
    "models/diabetes_model.joblib"
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

test_df = X_test.copy()
test_df["Outcome"] = y_test

test_df.to_csv(
    "data/test_set.csv",
    index=False
)

print("\n===== MODEL TRAINING COMPLETE =====")
print("Best Model:", best_name)
print("Validation ROC-AUC:", round(best_score, 4))
print("Model saved successfully!")
