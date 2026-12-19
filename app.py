
# Breast Cancer Prediction - Streamlit Application

import streamlit as st
import pickle
import pandas as pd

from sklearn.datasets import load_breast_cancer

# --------------------------------------------------
# Step 1: Load Saved ML Pipeline
# --------------------------------------------------

with open("breast_cancer_pipeline.pkl", "rb") as file:
    model = pickle.load(file)

# --------------------------------------------------
# Step 2: Load Dataset Feature Information
# --------------------------------------------------

data = load_breast_cancer()

feature_names = data.feature_names

X = pd.DataFrame(
    data.data,
    columns=feature_names
)

# --------------------------------------------------
# Step 3: App Title
# --------------------------------------------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide"
)

st.title("🎗️ Breast Cancer Prediction System")

st.write(
    "A Machine Learning application using "
    "Logistic Regression to classify tumor measurements."
)
"""
st.info(
    "Educational demonstration only. "
    "This application is not a medical diagnostic tool."
)"""

# --------------------------------------------------
# Step 4: Collect User Inputs
# --------------------------------------------------

st.sidebar.header("Enter Tumor Feature Values")

input_data = {}

for feature in feature_names:

    # Get individual feature statistics
    min_value = float(X[feature].min())
    max_value = float(X[feature].max())
    mean_value = float(X[feature].mean())

    # Calculate suitable slider step
    step_value = (max_value - min_value) / 1000

    # Create individual slider
    input_data[feature] = st.sidebar.slider(
        label=feature,
        min_value=min_value,
        max_value=max_value,
        value=mean_value,
        step=step_value,
        format="%.4f",
        key=feature
    )

# --------------------------------------------------
# Step 5: Prediction
# --------------------------------------------------

if st.button("Predict Tumor Status", type="primary"):

    # Convert inputs into DataFrame
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    # Predict class
    prediction = model.predict(input_df)[0]

    # Get prediction probabilities
    probabilities = model.predict_proba(input_df)[0]

    # Identify class names using model classes
    class_names = data.target_names

    # Map class labels to probabilities
    probability_dict = {
        class_names[int(class_label)]: probability * 100
        for class_label, probability
        in zip(model.classes_, probabilities)
    }

    st.subheader("Prediction Result")

    if prediction == 0:

        st.error("🔴 Malignant Tumor")

        st.write(
            "The model classifies the supplied measurements "
            "as Malignant."
        )

    else:

        st.success("🟢 Benign Tumor")

        st.write(
            "The model classifies the supplied measurements "
            "as Benign."
        )

    # --------------------------------------------------
    # Step 6: Display Prediction Probabilities
    # --------------------------------------------------

    st.subheader("Prediction Probabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Malignant",
            f"{probability_dict['malignant']:.2f}%"
        )

        st.progress(
            min(1.0, max(0.0, probability_dict['malignant'] / 100))
        )

    with col2:
        st.metric(
            "Benign",
            f"{probability_dict['benign']:.2f}%"
        )

        st.progress(
            min(1.0, max(0.0, probability_dict['benign'] / 100))
        )

    st.caption(
        "Probabilities represent the model's estimates, "
        "not clinical certainty."
    )


"""
# --------------------------------------------------
# Step 7: Model Information
# --------------------------------------------------

st.divider()

st.write("**Machine Learning Algorithm:** Logistic Regression")

st.write("**Feature Scaling:** StandardScaler")

st.write("**Dataset:** Wisconsin Breast Cancer Dataset")

st.write("**Number of Features:** 30")

st.write("**Prediction Classes:** Malignant / Benign")
"""