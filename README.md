# Dry Bean Classification System

## Project Overview

This project is a Machine Learning based Dry Bean Classification System developed using Python and Streamlit. The application allows users to upload a CSV file, select a trained machine learning model, and predict the bean class.

The project also displays evaluation metrics and the confusion matrix for the selected model.

---

## Dataset

Dataset Used:
- Dry Bean Dataset (UCI Machine Learning Repository)

Target Variable:
- Bean Class

---

## Machine Learning Models Implemented

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Random Forest

---

## Features

- Upload CSV dataset
- Select any trained machine learning model
- Predict bean classes
- Display prediction results
- Show Evaluation Metrics
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - MCC
- Display Confusion Matrix
- Download prediction results

---

## Model Performance Comparison

## Model Performance Comparison

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|----------|---------:|----:|----------:|-------:|---------:|----:|
| Logistic Regression | 0.9214 | 0.9934 | 0.9222 | 0.9214 | 0.9216 | 0.9050 |
| Decision Tree | 0.8920 | 0.9334 | 0.8917 | 0.8920 | 0.8916 | 0.8696 |
| K-Nearest Neighbors (KNN) | 0.9166 | 0.9812 | 0.9174 | 0.9166 | 0.9168 | 0.8992 |
| Naive Bayes | 0.7639 | 0.9644 | 0.7654 | 0.7639 | 0.7615 | 0.7154 |
| Random Forest | 0.9203 | 0.9915 | 0.9205 | 0.9203 | 0.9203 | 0.9036 |



## Observations

| ML Model | Observation |
|----------|-------------|
| Logistic Regression | Achieved the highest overall accuracy and best overall performance. |
| Decision Tree | Good performance but lower than Logistic Regression and KNN. |
| K-Nearest Neighbors (KNN) | Very good performance, close to Logistic Regression. |
| Naive Bayes | Lowest performance among all evaluated models. |
| Random Forest | Excellent performance, very close to Logistic Regression. |
| **Overall Winner** | **Logistic Regression (Accuracy: 92.14%)** |


## Project Structure

```
ML_Assignment_2/
│
├── app.py
├── README.md
├── requirements.txt
├── test_data.csv
│
└── model/
    ├── logistic_regression_model.pkl
    ├── decision_tree_model.pkl
    ├── knn_model.pkl
    ├── naive_bayes_model.pkl
    ├── random_forest_model.pkl
    ├── scaler.pkl
    └── label_encoder.pkl
```

---

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Run the Streamlit Application

```bash
streamlit run app.py
```

---

## Author

Pranjal Dixit
