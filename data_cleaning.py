import pandas as pd
import numpy as np

df = pd.read_csv("data/diabetes.csv")

# Rename columns
df = df.rename(columns={
    "preg": "Pregnancies",
    "plas": "Glucose",
    "pres": "BloodPressure",
    "skin": "SkinThickness",
    "insu": "Insulin",
    "mass": "BMI",
    "pedi": "DiabetesPedigreeFunction",
    "age": "Age",
    "class": "Outcome"
})

# Remove duplicate records
df = df.drop_duplicates()

# Identify missing measurements
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[zero_columns] = df[zero_columns].replace(0, np.nan)

# Convert target into numbers
df["Outcome"] = df["Outcome"].map({
    "tested_negative": 0,
    "tested_positive": 1
})

# Save cleaned dataset
df.to_csv("data/diabetes_cleaned.csv", index=False)

print("===== DATA CLEANING COMPLETE =====")

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nOutcome Distribution:")
print(df["Outcome"].value_counts())

print("\nCleaned dataset saved successfully!")
