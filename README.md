# DiaPredict AI

## Overview

DiaPredict AI is an educational machine learning project
that explores diabetes classification using historical
health-related data.

## Key Features

- Diabetes binary classification
- Five machine learning models
- Stratified five-fold cross-validation
- Model performance comparison
- Exploratory data analysis
- Interactive healthcare dashboard
- FastAPI REST API
- Automated API testing

## Dataset

Pima Indians Diabetes Dataset

Source: https://www.openml.org/d/37

- Total records: 768
- Input features: 8
- Negative records: 500
- Positive records: 268
- Training records: 614
- Testing records: 154

## Machine Learning Models

- Logistic Regression
- Random Forest
- Decision Tree
- Support Vector Machine
- K-Nearest Neighbors

A majority-class baseline was also evaluated.

## Selected Model

Logistic Regression

## Performance

| Metric | Result |
|---|---|
| Cross-validation ROC-AUC | 0.8434 |
| Test Accuracy | 70.78% |
| Precision | 60.00% |
| Recall | 50.00% |
| Specificity | 82.00% |
| F1 Score | 0.5455 |
| Test ROC-AUC | 0.813 |

## Technology Stack

Python, Pandas, NumPy, Scikit-learn,
Matplotlib, Seaborn, FastAPI, HTTPX,
HTML, CSS and JavaScript.

## Installation

Create a Python virtual environment and activate it.

Install dependencies:

    pip install -r requirements.txt

Reproduce the project:

    python download_data.py
    python data_analysis.py
    python data_cleaning.py
    python eda.py
    python train_models.py
    python test_model.py
    python tests/system_test.py

Start the API server:

    python -m uvicorn backend.api:app --reload

Dashboard:

    http://127.0.0.1:8000/dashboard

API documentation:

    http://127.0.0.1:8000/docs

## Limitations

- The dataset represents a limited population of adult women.
- Several features contain substantial missing measurements.
- The test-set recall is 50%, meaning half of the positive
  test records were missed.
- Evaluation is internal to the historical dataset.
- The model has not been externally or clinically validated.
- Model scores are not validated clinical risk probabilities.
- Raw datasets and trained models are regenerated locally.

## Disclaimer

This AI-assisted student project is intended for
educational purposes only.

It is not a medical diagnostic system and must not
be used for clinical decisions.

Use fictional demonstration inputs only.
