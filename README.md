# Loan Approval Prediction System

A machine learning-based web application developed with Python and Streamlit to predict loan approval outcomes using applicant information.

## Project Overview

This project explores the application of supervised machine learning classification techniques to loan approval prediction.

The application provides an interactive interface where users can enter applicant details and receive a predicted loan approval outcome.

Two machine learning algorithms are implemented and evaluated:

- Support Vector Machine (SVM) with an RBF kernel
- Logistic Regression

The model with the highest test accuracy is automatically selected for deployment. Where both models achieve the same accuracy, Logistic Regression is preferred.

## Technologies and Libraries

- Python
- Streamlit
- Pandas
- Scikit-learn
- Joblib

## Machine Learning Workflow

1. Dataset loading and preparation.
2. Feature preprocessing and transformation.
3. Training of Support Vector Machine and Logistic Regression classifiers.
4. Model evaluation using test accuracy and classification reports.
5. Automatic selection of the best-performing model.
6. Saving the selected model and preprocessing components.
7. Integration with the Streamlit web application for interactive predictions.

## Project Structure

```text
streamlit_ml_app/
│
├── artifacts/
│   ├── best_model.joblib
│   ├── label_encoder.joblib
│   ├── metadata.joblib
│   └── preprocessor.joblib
│
├── app_1.py
├── app_2.py
├── train_code.py
├── classification_dataset.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/iamvictor-ce/Loan-Approval-Prediction-System.git
```

### 2. Navigate to the project directory

```bash
cd Loan-Approval-Prediction-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app_2.py
```

## Model Training

To retrain the classification models:

```bash
python train_code.py
```

The training script evaluates both classifiers, selects the best-performing model and saves the required model artifacts in the `artifacts/` directory.

## Application Files

- `app_2.py`: Main loan approval prediction application.
- `app_1.py`: Introductory Streamlit demonstration.
- `train_code.py`: Model training and evaluation script.
- `classification_dataset.csv`: Dataset used for model development.
- `artifacts/`: Saved machine learning components.

## Disclaimer

This project is developed for educational and demonstration purposes. Predictions should not be treated as actual financial or lending decisions.
