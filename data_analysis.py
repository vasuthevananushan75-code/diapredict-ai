import pandas as pd

df = pd.read_csv("data/diabetes.csv")

print("===== DIAPREDICT AI =====")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nDiabetes Class Distribution:")
print(df["class"].value_counts())
