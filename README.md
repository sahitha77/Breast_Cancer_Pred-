# Breast Cancer Prediction Using Machine Learning

## Project Overview
Developed a Machine Learning application to classify breast tumors as **Malignant (Cancerous)** or **Benign (Non-cancerous)** using Logistic Regression. An interactive web interface was built using Streamlit to display predictions and class probabilities.

## Technologies Used
- **Programming Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn
- **ML Algorithm:** Logistic Regression
- **Feature Scaling:** StandardScaler
- **Model Saving:** Pickle
- **Web Framework:** Streamlit

## Dataset
- **Name:** Wisconsin Diagnostic Breast Cancer (WDBC) Dataset
- **Source:** `sklearn.datasets`
- **Samples:** 569
- **Features:** 30 numerical features
- **Classes:** Malignant (0) and Benign (1)

## Model Performance
- **Algorithm:** Logistic Regression
- **Train-Test Split:** 80:20
- **Test Accuracy:** 98.25%
- **Malignant F1-Score:** 98%
- **Benign F1-Score:** 99%

## Application Features
- Interactive input sliders for 30 tumor features.
- Predicts Malignant or Benign classification.
- Displays prediction probabilities for both classes.
- Visual probability bars and confidence indicators.
- Uses a saved ML pipeline without retraining during application execution.

## Project Structure

```text
Breast-Cancer-Prediction/
│
├── app.py
├── train_model.py
├── breast_cancer_pipeline.pkl
├── requirements.txt
└── README.md
```

## Installation and Execution

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Train the model**

```bash
python train_model.py
```

**3. Run the Streamlit application**

```bash
streamlit run app.py
```

## Disclaimer
This project is developed for educational purposes only. It is not intended for medical diagnosis or to replace professional medical advice.
