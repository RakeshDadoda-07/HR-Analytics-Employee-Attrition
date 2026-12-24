from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")


def main():
    print("\n========== HR ANALYTICS DATA INSPECTION ==========")

    if not DATA_PATH.exists():
        print("Dataset not found!")
        print("Expected location:", DATA_PATH)
        return

    # Read tab-separated dataset
    df = pd.read_csv(DATA_PATH, sep="\t")

    # Clean column names
    df.columns = df.columns.str.strip()

    print("\nDataset Shape:")
    print(df.shape)

    print("\nTotal Rows:", df.shape[0])
    print("Total Columns:", df.shape[1])

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nTotal Missing Values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nAttrition Distribution:")
    print(df["Attrition"].value_counts())

    print("\nAttrition Percentage:")
    print(
        (df["Attrition"].value_counts(normalize=True) * 100)
        .round(2)
    )

    print("\nDepartment Distribution:")
    print(df["Department"].value_counts())

    print("\nOverTime Distribution:")
    print(df["OverTime"].value_counts())

    print("\nNumerical Summary:")
    print(df.describe())

    print("\nFirst 5 Employee Records:")
    print(df.head())

    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    main()