from pathlib import Path
import json
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from sklearn.model_selection import train_test_split
import joblib


DATA_PATH = Path("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH, sep="\t")
    df.columns = df.columns.str.strip()

    # Remove constant and identifier columns
    df.drop(
        columns=[
            "EmployeeCount",
            "EmployeeNumber",
            "Over18",
            "StandardHours"
        ],
        inplace=True,
        errors="ignore"
    )

    y = df["Attrition"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Attrition"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features)
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42
        )
    }

    results = []

    for model_name, classifier in models.items():
        print("\nTraining:", model_name)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probabilities)
        }

        results.append(metrics)

        print(pd.Series(metrics).to_string())

        print("\nClassification Report:")
        print(classification_report(y_test, predictions, zero_division=0))

        safe_name = model_name.lower().replace(" ", "_")
        joblib.dump(pipeline, MODEL_DIR / (safe_name + ".pkl"))

    results_df = pd.DataFrame(results)
    results_df.sort_values("F1 Score", ascending=False, inplace=True)

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    best_model_name = results_df.iloc[0]["Model"]
    best_model_file = best_model_name.lower().replace(" ", "_") + ".pkl"

    with open(REPORT_DIR / "best_model.json", "w") as file:
        json.dump(
            {
                "best_model": best_model_name,
                "model_file": best_model_file,
                "selection_metric": "F1 Score"
            },
            file,
            indent=4
        )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nBest model by F1 Score:", best_model_name)
    print("Models saved in models/")
    print("Metrics saved in reports/model_comparison.csv")


if __name__ == "__main__":
    main()