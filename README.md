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