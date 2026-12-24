from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading HR Analytics dataset...")

    df = pd.read_csv(DATA_PATH, sep="\t")
    df.columns = df.columns.str.strip()

    print("Original dataset shape:", df.shape)

    # Remove constant and identifier columns
    drop_columns = [
        "EmployeeCount",
        "EmployeeNumber",
        "Over18",
        "StandardHours"
    ]

    df.drop(columns=drop_columns, inplace=True, errors="ignore")

    # Convert target into binary
    df["Attrition"] = df["Attrition"].map({
        "Yes": 1,
        "No": 0
    })

    # Remove rows with missing target
    df.dropna(subset=["Attrition"], inplace=True)

    # Separate features and target
    X = df.drop(columns=["Attrition"])
    y = df["Attrition"].astype(int)

    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Save datasets
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    print("\nPreprocessing completed successfully!")
    print("Features after removing constant/ID columns:", X.shape[1])
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    print("\nFiles saved in data/processed/")


if __name__ == "__main__":
    main()