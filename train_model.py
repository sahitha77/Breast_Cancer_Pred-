
# Breast Cancer Prediction - Model Training

import pandas as pd
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# Step 1: Load Dataset
# --------------------------------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset Shape:", X.shape)
print("Target Distribution:")
print(y.value_counts())

# --------------------------------------------------
# Step 2: Split Dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# Step 3: Create ML Pipeline
# --------------------------------------------------

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])

# --------------------------------------------------
# Step 4: Train Model
# --------------------------------------------------

pipeline.fit(X_train, y_train)

print("\nModel training completed!")

# --------------------------------------------------
# Step 5: Evaluate Model
# --------------------------------------------------

y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=data.target_names
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------------------------------
# Step 6: Save Complete Pipeline
# --------------------------------------------------

with open("breast_cancer_pipeline.pkl", "wb") as file:
    pickle.dump(pipeline, file)

print("\nModel saved successfully!")
print("File: breast_cancer_pipeline.pkl")
