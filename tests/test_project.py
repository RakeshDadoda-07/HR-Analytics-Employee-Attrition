import unittest
from pathlib import Path
import json
import joblib
import pandas as pd


class TestHRAnalytics(unittest.TestCase):

    def test_dataset_exists(self):
        self.assertTrue(
            Path("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv").exists()
        )

    def test_processed_data_exists(self):
        self.assertTrue(Path("data/processed/X_train.csv").exists())
        self.assertTrue(Path("data/processed/X_test.csv").exists())

    def test_all_models_exist(self):
        for name in [
            "logistic_regression.pkl",
            "random_forest.pkl",
            "gradient_boosting.pkl"
        ]:
            self.assertTrue(Path("models", name).exists())

    def test_model_prediction(self):
        model = joblib.load("models/logistic_regression.pkl")
        X_test = pd.read_csv("data/processed/X_test.csv")
        predictions = model.predict(X_test)

        self.assertEqual(len(predictions), len(X_test))
        self.assertTrue(set(predictions).issubset({0, 1}))

    def test_model_comparison_report(self):
        report = pd.read_csv("reports/model_comparison.csv")
        self.assertEqual(len(report), 3)
        self.assertIn("F1 Score", report.columns)

    def test_best_model_report(self):
        with open("reports/best_model.json", "r") as file:
            result = json.load(file)

        self.assertEqual(result["best_model"], "Logistic Regression")
        self.assertTrue(Path("models", result["model_file"]).exists())


if __name__ == "__main__":
    unittest.main()
