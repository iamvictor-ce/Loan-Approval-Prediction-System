from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "classification_dataset.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)


def main() -> None:
    # ---------------------------------------------------------
    # 1. Load the sample dataset
    # ---------------------------------------------------------
    df = pd.read_csv(DATA_PATH)

    numeric_features = [
    "age",
    "monthly_income",
    "credit_score",
    "loan_amount"
]

    nominal_features = [
        "employment_type",
        "residence_type",
    ]

    target_column = "class"

    X = df[numeric_features + nominal_features].copy()
    y_text = df[target_column].copy()

    # ---------------------------------------------------------
    # 2. Convert the text target to numeric labels
    # Approved -> 0 and Rejected -> 1, based on alphabetical order
    # ---------------------------------------------------------
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)

    print("Class encoding:")
    for class_name, encoded_value in zip(
        label_encoder.classes_,
        label_encoder.transform(label_encoder.classes_)
    ):
        print(f"  {class_name} -> {encoded_value}")

    # ---------------------------------------------------------
    # 3. Perform an 80/20 stratified split
    # 40 training records and 10 testing records
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # ---------------------------------------------------------
    # 4. Create and fit the preprocessing pipeline
    # Numeric columns: StandardScaler
    # Nominal columns: OneHotEncoder
    # ---------------------------------------------------------
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                nominal_features,
            ),
        ],
        remainder="drop",
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # ---------------------------------------------------------
    # 5. Define and train the two classifiers
    # ---------------------------------------------------------
    models = {
        "Support Vector Machine": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    }

    results = {}
    trained_models = {}

    for model_name, model in models.items():
        model.fit(X_train_processed, y_train)
        predictions = model.predict(X_test_processed)
        accuracy = accuracy_score(y_test, predictions)

        results[model_name] = accuracy
        trained_models[model_name] = model

        print("\n" + "=" * 60)
        print(model_name)
        print("=" * 60)
        print(f"Accuracy: {accuracy:.2%}")
        print(
            classification_report(
                y_test,
                predictions,
                target_names=label_encoder.classes_,
                zero_division=0,
            )
        )

    # ---------------------------------------------------------
    # 6. Select the model with the highest test accuracy
    # If tied, Logistic Regression is selected because it is
    # simpler and easier to interpret.
    # ---------------------------------------------------------
    best_model_name = max(
        results,
        key=lambda name: (
            results[name],
            name == "Logistic Regression",
        ),
    )
    best_model = trained_models[best_model_name]

    print("\nModel comparison:")
    for model_name, accuracy in results.items():
        print(f"  {model_name}: {accuracy:.2%}")

    print(f"\nSelected model: {best_model_name}")
    print(f"Selected accuracy: {results[best_model_name]:.2%}")

    # ---------------------------------------------------------
    # 7. Save the fitted objects required for deployment
    # ---------------------------------------------------------
    joblib.dump(best_model, ARTIFACT_DIR / "best_model.joblib")
    joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(label_encoder, ARTIFACT_DIR / "label_encoder.joblib")

    metadata = {
    "best_model_name": best_model_name,
    "test_accuracy": results[best_model_name],
    "all_model_accuracies": results,
    "numeric_features": numeric_features,
    "nominal_features": nominal_features,
}
    joblib.dump(metadata, ARTIFACT_DIR / "metadata.joblib")

    print(f"\nDeployment files saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()