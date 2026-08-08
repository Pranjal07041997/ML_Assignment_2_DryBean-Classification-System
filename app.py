# ============================================
# Machine Learning Classification Web Application
# Import the required libraries.
# ============================================

import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# Load the trained model and preprocessing objects.
# ============================================

# ============================================
# Select Machine Learning Model
# ============================================

# Load the scaler used during training.
scaler = joblib.load("model/scaler.pkl")

# Load the label encoder used during training.
label_encoder = joblib.load("model/label_encoder.pkl")

# ============================================
# Create the application title and description.
# ============================================

st.title("Dry Bean Classification System")

st.write("""
Upload a CSV file containing Dry Bean data.
Select one of the trained machine learning models from the dropdown and predict the bean classes.
The application also displays evaluation metrics and the confusion matrix for the selected model.
""")

# Create a dropdown to select the classification model.
selected_model = st.selectbox(
    "Select Machine Learning Model",
    (
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest"
    )
)

# Store the file path of each trained model.
model_paths = {
    "Logistic Regression": "model/logistic_regression_model.pkl",
    "Decision Tree": "model/decision_tree_model.pkl",
    "KNN": "model/knn_model.pkl",
    "Naive Bayes": "model/naive_bayes_model.pkl",
    "Random Forest": "model/random_forest_model.pkl"
}

# Load the model selected by the user.
model = joblib.load(model_paths[selected_model])



# ============================================
# Upload CSV file for prediction.
# ============================================

uploaded_file = st.file_uploader(
    "Upload Test Dataset (CSV)",
    type=["csv"]
)

# ============================================
# Read the uploaded dataset.
# ============================================

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")

    st.dataframe(data.head())

# ============================================
# Predict bean classes after CSV upload.
# ============================================

    if st.button("Predict Bean Classes"):

        # Scale input features
        # Remove target column if it exists
        input_data = data.copy()

        if "Class" in input_data.columns:
            input_data = input_data.drop("Class", axis=1)

        # Scale feature values for models that require normalization.
        scaled_data = scaler.transform(input_data)

        # Use scaled data only for Logistic Regression and KNN.
        if selected_model in ["Logistic Regression", "KNN"]:
            predictions = model.predict(scaled_data)
        else:
             # Decision Tree, Naive Bayes and Random Forest use original features.
            predictions = model.predict(input_data)

        # Convert labels back to bean names
        predicted_labels = label_encoder.inverse_transform(predictions)

        # ============================================
        # Convert actual class numbers back to names
        # ============================================

        if "Class" in data.columns:
            data["Actual_Class"] = label_encoder.inverse_transform(data["Class"].astype(int))

        # ============================================
        # Add predicted bean class
        # ============================================

        data["Predicted_Class"] = predicted_labels

        # Remove numeric class column for cleaner output
        if "Class" in data.columns:
            data.drop("Class", axis=1, inplace=True)

        st.success("Prediction completed successfully!")

        st.subheader("Prediction Results")

        st.dataframe(data)

        # ============================================
        # Display Evaluation Metrics
        # ============================================

        if "Actual_Class" in data.columns:

            actual = data["Actual_Class"]
            predicted = data["Predicted_Class"]

            accuracy = accuracy_score(actual, predicted)
            precision = precision_score(actual, predicted, average="weighted")
            recall = recall_score(actual, predicted, average="weighted")
            f1 = f1_score(actual, predicted, average="weighted")
            mcc = matthews_corrcoef(actual, predicted)

            st.subheader("Evaluation Metrics")

            col1, col2, col3 = st.columns(3)

            col1.metric("Accuracy", f"{accuracy:.4f}")
            col2.metric("Precision", f"{precision:.4f}")
            col3.metric("Recall", f"{recall:.4f}")

            col4, col5 = st.columns(2)

            col4.metric("F1 Score", f"{f1:.4f}")
            col5.metric("MCC", f"{mcc:.4f}")

        # ============================================
        # Display Confusion Matrix
        # ============================================

        if "Actual_Class" in data.columns:

            cm = confusion_matrix(actual, predicted)

            fig, ax = plt.subplots(figsize=(8, 6))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_,
                ax=ax
            )   

            ax.set_xlabel("Predicted Class")
            ax.set_ylabel("Actual Class")
            ax.set_title("Confusion Matrix")

            st.subheader("Confusion Matrix")

            st.pyplot(fig)

        st.download_button(
            label="Download Prediction Results",
            data=data.to_csv(index=False),
            file_name="prediction_results.csv",
            mime="text/csv"
        )