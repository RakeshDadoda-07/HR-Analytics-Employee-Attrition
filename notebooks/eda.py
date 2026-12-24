from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(REPORT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    df = pd.read_csv(DATA_PATH, sep="\t")
    df.columns = df.columns.str.strip()

    # Attrition overall
    attrition_rate = (df["Attrition"] == "Yes").mean() * 100
    print("Total Employees:", len(df))
    print("Employees Left:", (df["Attrition"] == "Yes").sum())
    print("Overall Attrition Rate:", round(attrition_rate, 2), "%")

    # 1. Attrition distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Attrition")
    plt.title("Employee Attrition Distribution")
    plt.xlabel("Attrition")
    plt.ylabel("Number of Employees")
    save_chart("01_attrition_distribution.png")

    # 2. Department-wise attrition rate
    dept_attrition = (
        df.groupby("Department")["Attrition"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="AttritionRate")
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(data=dept_attrition, x="Department", y="AttritionRate")
    plt.title("Department-wise Attrition Rate")
    plt.ylabel("Attrition Rate (%)")
    save_chart("02_department_attrition.png")

    # 3. Overtime impact
    overtime_attrition = (
        df.groupby("OverTime")["Attrition"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="AttritionRate")
    )

    plt.figure(figsize=(7, 5))
    sns.barplot(data=overtime_attrition, x="OverTime", y="AttritionRate")
    plt.title("Overtime vs Attrition")
    plt.ylabel("Attrition Rate (%)")
    save_chart("03_overtime_attrition.png")

    # 4. Age distribution by attrition
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=df,
        x="Age",
        hue="Attrition",
        bins=20,
        kde=True,
        multiple="stack"
    )
    plt.title("Age Distribution by Attrition")
    save_chart("04_age_attrition.png")

    # 5. Monthly income vs attrition
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="Attrition", y="MonthlyIncome")
    plt.title("Monthly Income vs Attrition")
    save_chart("05_income_attrition.png")

    # 6. Job satisfaction vs attrition
    plt.figure(figsize=(9, 5))
    sns.countplot(data=df, x="JobSatisfaction", hue="Attrition")
    plt.title("Job Satisfaction vs Attrition")
    save_chart("06_satisfaction_attrition.png")

    # 7. Years at company vs attrition
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="Attrition", y="YearsAtCompany")
    plt.title("Years at Company vs Attrition")
    save_chart("07_tenure_attrition.png")

    # Save summary report
    summary = {
        "Metric": [
            "Total Employees",
            "Employees Left",
            "Overall Attrition Rate (%)",
            "Average Age",
            "Average Monthly Income",
            "Average Years at Company"
        ],
        "Value": [
            len(df),
            (df["Attrition"] == "Yes").sum(),
            round(attrition_rate, 2),
            round(df["Age"].mean(), 2),
            round(df["MonthlyIncome"].mean(), 2),
            round(df["YearsAtCompany"].mean(), 2)
        ]
    }

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(REPORT_DIR / "eda_summary.csv", index=False)

    print("\nDepartment Attrition Rates:")
    print(dept_attrition.round(2))

    print("\nEDA completed successfully!")
    print("Charts saved inside reports folder.")
    print("Summary saved as reports/eda_summary.csv")


if __name__ == "__main__":
    main()