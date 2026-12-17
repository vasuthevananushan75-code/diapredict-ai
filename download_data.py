from pathlib import Path
from sklearn.datasets import fetch_openml

Path("data").mkdir(exist_ok=True)

dataset = fetch_openml(
    data_id=37,
    as_frame=True
)

dataset.frame.to_csv(
    "data/diabetes.csv",
    index=False
)

print("Dataset downloaded successfully!")
print("Dataset shape:", dataset.frame.shape)
