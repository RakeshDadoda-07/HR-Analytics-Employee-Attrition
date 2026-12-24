# HR Analytics – Employee Attrition Prediction

### Turning Workforce Data into Actionable HR Insights

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## Project Overview

An end-to-end HR Analytics and Machine Learning project focused on analyzing employee attrition patterns and predicting employee turnover.

The project uses data analysis, visualization, and classification algorithms to generate insights that support HR decision-making.

## Dataset Overview

| Metric | Value |
|---|---:|
| Total Employees | 1,470 |
| Employees Left | 237 |
| Employees Stayed | 1,233 |
| Attrition Rate | 16.12% |

## Machine Learning Models

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 75.17% | 34.88% | 63.83% | 45.11% |
| Random Forest | 84.69% | 62.50% | 10.64% | 18.18% |
| Gradient Boosting | 86.05% | 71.43% | 21.28% | 32.79% |

**Selected Model:** Logistic Regression (highest F1 score).

## Exploratory Data Analysis

- Employee attrition distribution
- Department-wise attrition
- Age and income analysis
- Job satisfaction
- Overtime analysis
- Employee tenure analysis

## Visualizations

![Attrition Distribution](reports/01_attrition_distribution.png)

![Department Attrition](reports/02_department_attrition.png)

![Age Attrition](reports/03_age_attrition.png)

![Income Attrition](reports/04_income_attrition.png)

![Job Satisfaction](reports/05_job_satisfaction.png)

![Overtime Attrition](reports/06_overtime_attrition.png)

![Tenure Attrition](reports/07_tenure_attrition.png)

## Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Project Structure

```text
HR-Analytics-Employee-Attrition/
├── app/
├── data/
├── docs/
├── models/
├── notebooks/
├── reports/
├── src/
├── tests/
├── requirements.txt
└── README.md
```

## Installation

Clone repository:

```bash
git clone https://github.com/RakeshDadoda-07/HR-Analytics-Employee-Attrition.git
cd HR-Analytics-Employee-Attrition
```

Create environment:

```bash
python -m venv venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run dashboard:

```bash
streamlit run app/app.py
```

Run tests:

```bash
pytest -v
```

## Key Learnings

- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Machine Learning Classification
- Model Evaluation
- Data Visualization
- Interactive Dashboard Development

## Author

**Rakesh Dadoda**

B.Sc. Data Science | Data Analytics | Machine Learning | Python

GitHub: [RakeshDadoda-07](https://github.com/RakeshDadoda-07)