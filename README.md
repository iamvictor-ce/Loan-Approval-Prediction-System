# Loan Approval Prediction System

A machine learning-powered web application built with Python and Streamlit to predict loan approval outcomes based on applicant information.

🚀 **Live Demo:** https://loan-approval-prediction-system-fwmqxix2dgklttmdvdxvbu.streamlit.app/

💻 **GitHub Repository:** https://github.com/iamvictor-ce/Loan-Approval-Prediction-System

## Application Screenshots


### 1. Applicant Input Form
![Applicant Input Form]("C:\Users\CHINEDU VICTOR\Desktop\streamlit_ml_app\screenshots\app interface_input form.jpeg")

### 2. Prediction Result
![Prediction Result]("C:\Users\CHINEDU VICTOR\Desktop\streamlit_ml_app\screenshots\prediction_result.jpeg")

---

## Project Overview

The Loan Approval Prediction System is a supervised machine learning project that explores the use of classification algorithms to predict loan approval outcomes.

The application provides an interactive web interface where users can enter relevant applicant information and receive a predicted loan approval outcome.

Two machine learning algorithms are implemented and evaluated during model development:

- Support Vector Machine (SVM) with an RBF kernel.
- Logistic Regression.

Both models are trained and evaluated using test accuracy. The model with the highest accuracy is automatically selected for deployment. In the event of a tie, Logistic Regression is preferred because of its relative simplicity and interpretability.

The selected model and associated preprocessing components are saved using Joblib and integrated into the Streamlit application.

## Project Objectives

- Apply supervised machine learning techniques to loan approval prediction.
- Compare the performance of Support Vector Machine and Logistic Regression classifiers.
- Implement data preprocessing and feature transformation.
- Evaluate classification models using accuracy and classification reports.
- Develop an interactive web application for model predictions.
- Deploy the application using Streamlit Community Cloud.

## Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and processing |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Model serialization and loading |
| Git and GitHub | Version control and project hosting |

## Machine Learning Workflow

The project follows these stages:

1. **Data Preparation:** Loading and preparing the classification dataset.
2. **Feature Preprocessing:** Transforming numerical and categorical features using Scikit-learn preprocessing tools.
3. **Model Development:** Training Support Vector Machine and Logistic Regression classifiers.
4. **Model Evaluation:** Comparing model performance using test accuracy and classification reports.
5. **Model Selection:** Automatically selecting the classifier with the highest test accuracy, with Logistic Regression preferred in the event of a tie.
6. **Model Serialization:** Saving the selected model, preprocessing pipeline, label encoder and metadata using Joblib.
7. **Application Development:** Integrating the saved model components into a Streamlit web application.
8. **Deployment:** Publishing the application through Streamlit Community Cloud.

## Project Structure

```text
Loan-Approval-Prediction-System/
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

### File Descriptions

- `app_2.py`: Main Streamlit application for loan approval predictions.
- `app_1.py`: Introductory Streamlit demonstration.
- `train_code.py`: Script for training, evaluating and selecting the classification models.
- `classification_dataset.csv`: Dataset used for model development.
- `artifacts/best_model.joblib`: Saved best-performing classification model.
- `artifacts/preprocessor.joblib`: Fitted feature preprocessing pipeline.
- `artifacts/label_encoder.joblib`: Saved label encoder.
- `artifacts/metadata.joblib`: Model selection information and associated metadata.
- `requirements.txt`: Python dependencies required to run the application.

## Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/iamvictor-ce/Loan-Approval-Prediction-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Loan-Approval-Prediction-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```powershell
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app_2.py
```

The application will open in your default web browser.

## Model Training

To retrain the classification models using the available dataset, execute:

```bash
python train_code.py
```

The training script:

- Loads and preprocesses the dataset.
- Trains the Support Vector Machine and Logistic Regression models.
- Evaluates both classifiers.
- Selects the best-performing model based on test accuracy.
- Saves the selected model and preprocessing components in the `artifacts/` directory.

**Note:** Retraining the models will replace the existing saved artifacts with newly generated versions.

## Live Application

The application is deployed using Streamlit Community Cloud.

**Access the application here:**

[Launch Loan Approval Prediction System](https://loan-approval-prediction-system-fwmqxix2dgklttmdvdxvbu.streamlit.app/)

## Future Improvements

Potential areas for further development include:

- Exploring additional classification algorithms.
- Conducting more comprehensive model evaluation.
- Improving model interpretability and prediction explanations.
- Expanding dataset coverage and investigating class imbalance.
- Incorporating additional model performance metrics.
- Enhancing the application's user interface and functionality.

## Disclaimer

This project is developed for educational and demonstration purposes. Its predictions should not be used as the sole basis for actual loan approval or financial lending decisions.

---

## Author

**Victor Chinedu Ezebuiro**

Polymer Engineer | Materials & Process Engineering | Artificial Intelligence & Machine Learning

- GitHub: [@iamvictor-ce](https://github.com/iamvictor-ce)
- LinkedIn: [Victor Ezebuiro](https://linkedin.com/in/victor-ezebuiro)

---

If you find this project useful, feel free to explore the repository and try the live application.