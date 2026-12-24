from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

DATA_PATH = Path("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

st.set_page_config(
    page_title="HR Analytics Intelligence",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep="\t")


@st.cache_data
def load_model_metrics():
    return pd.read_csv(REPORT_DIR / "model_comparison.csv")


@st.cache_resource
def load_model():
    with open(REPORT_DIR / "best_model.json", "r") as file:
        model_info = json.load(file)

    model_path = MODEL_DIR / model_info["model_file"]
    model = joblib.load(model_path)

    return model, model_info


df = load_data()
metrics = load_model_metrics()
model, model_info = load_model()

st.title("📊 HR Analytics Intelligence")
st.caption("Employee Attrition Insights | Workforce Analytics | Predictive ML")

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Executive Overview",
        "Workforce Analytics",
        "Attrition Insights",
        "ML Model Performance",
        "Employee Risk Estimator"
    ]
)

attrition_count = (df["Attrition"] == "Yes").sum()
total_employees = len(df)
attrition_rate = attrition_count / total_employees * 100
active_employees = total_employees - attrition_count
average_income = df["MonthlyIncome"].mean()


if page == "Executive Overview":

    st.subheader("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Employees", f"{total_employees:,}")
    c2.metric("Employees Left", f"{attrition_count:,}")
    c3.metric("Attrition Rate", f"{attrition_rate:.2f}%")
    c4.metric("Average Monthly Income", f"${average_income:,.0f}")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        attrition_data = df["Attrition"].value_counts().reset_index()
        attrition_data.columns = ["Attrition", "Employees"]

        fig = px.pie(
            attrition_data,
            names="Attrition",
            values="Employees",
            hole=0.55,
            title="Employee Attrition Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        department_counts = df["Department"].value_counts().reset_index()
        department_counts.columns = ["Department", "Employees"]

        fig = px.bar(
            department_counts,
            x="Department",
            y="Employees",
            color="Department",
            title="Workforce by Department"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Dashboard uses the IBM HR Analytics sample dataset. "
        "It is illustrative and not proprietary live company data."
    )


elif page == "Workforce Analytics":

    st.subheader("Workforce Analytics")

    department = st.selectbox(
        "Select Department",
        ["All"] + sorted(df["Department"].unique().tolist())
    )

    filtered = df.copy()

    if department != "All":
        filtered = filtered[filtered["Department"] == department]

    c1, c2, c3 = st.columns(3)

    c1.metric("Employees", len(filtered))
    c2.metric(
        "Average Age",
        f"{filtered['Age'].mean():.1f}"
    )
    c3.metric(
        "Average Monthly Income",
        f"${filtered['MonthlyIncome'].mean():,.0f}"
    )

    job_data = filtered["JobRole"].value_counts().reset_index()
    job_data.columns = ["Job Role", "Employees"]

    fig = px.bar(
        job_data,
        x="Job Role",
        y="Employees",
        title="Employee Distribution by Job Role"
    )

    st.plotly_chart(fig, use_container_width=True)

    gender_data = filtered["Gender"].value_counts().reset_index()
    gender_data.columns = ["Gender", "Employees"]

    fig = px.pie(
        gender_data,
        names="Gender",
        values="Employees",
        title="Gender Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)


elif page == "Attrition Insights":

    st.subheader("Attrition Insights")

    department_attrition = (
        df.groupby("Department")["Attrition"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Attrition Rate")
    )

    fig = px.bar(
        department_attrition,
        x="Department",
        y="Attrition Rate",
        color="Department",
        title="Attrition Rate by Department (%)"
    )

    st.plotly_chart(fig, use_container_width=True)

    overtime_attrition = (
        df.groupby("OverTime")["Attrition"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Attrition Rate")
    )

    fig = px.bar(
        overtime_attrition,
        x="OverTime",
        y="Attrition Rate",
        color="OverTime",
        title="Overtime and Attrition Rate"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.box(
        df,
        x="Attrition",
        y="MonthlyIncome",
        color="Attrition",
        title="Monthly Income vs Attrition"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        df,
        x="YearsAtCompany",
        color="Attrition",
        barmode="overlay",
        title="Tenure Distribution and Attrition"
    )

    st.plotly_chart(fig, use_container_width=True)


elif page == "ML Model Performance":

    st.subheader("Machine Learning Model Comparison")

    st.write(
        "Best model selected using F1 score:",
        model_info["best_model"]
    )

    st.dataframe(
        metrics.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC AUC": "{:.2%}"
        }),
        use_container_width=True
    )

    fig = px.bar(
        metrics,
        x="Model",
        y=["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"],
        barmode="group",
        title="Model Performance Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)


elif page == "Employee Risk Estimator":

    st.subheader("Employee Attrition Risk Estimator")

    st.warning(
        "This is an experimental model estimate, not a reliable "
        "individual prediction or basis for employment decisions."
    )

    sample = df.drop(columns=["Attrition"]).iloc[0].copy()

    with st.form("employee_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age", 18, 60, 30)
            monthly_income = st.number_input(
                "Monthly Income",
                min_value=1000,
                max_value=20000,
                value=5000
            )
            years_company = st.slider(
                "Years at Company", 0, 40, 5
            )
            overtime = st.selectbox(
                "OverTime", ["No", "Yes"]
            )

        with col2:
            job_satisfaction = st.selectbox(
                "Job Satisfaction", [1, 2, 3, 4], index=2
            )
            environment_satisfaction = st.selectbox(
                "Environment Satisfaction", [1, 2, 3, 4], index=2
            )
            work_life_balance = st.selectbox(
                "Work Life Balance", [1, 2, 3, 4], index=2
            )
            distance = st.slider(
                "Distance From Home", 1, 29, 5
            )

        with col3:
            department = st.selectbox(
                "Department", sorted(df["Department"].unique())
            )
            job_role = st.selectbox(
                "Job Role", sorted(df["JobRole"].unique())
            )
            business_travel = st.selectbox(
                "Business Travel",
                sorted(df["BusinessTravel"].unique())
            )
            marital_status = st.selectbox(
                "Marital Status",
                sorted(df["MaritalStatus"].unique())
            )

        submitted = st.form_submit_button("Estimate Risk")

    if submitted:

        sample["Age"] = age
        sample["MonthlyIncome"] = monthly_income
        sample["YearsAtCompany"] = years_company
        sample["OverTime"] = overtime
        sample["JobSatisfaction"] = job_satisfaction
        sample["EnvironmentSatisfaction"] = environment_satisfaction
        sample["WorkLifeBalance"] = work_life_balance
        sample["DistanceFromHome"] = distance
        sample["Department"] = department
        sample["JobRole"] = job_role
        sample["BusinessTravel"] = business_travel
        sample["MaritalStatus"] = marital_status

        input_df = pd.DataFrame([sample])

        probability = model.predict_proba(input_df)[0][1]

        st.metric(
            "Model Estimated Attrition Probability",
            f"{probability * 100:.1f}%"
        )

        st.caption(
            "This probability is an experimental model output and "
            "may be inaccurate, biased, or poorly calibrated. "
            "Do not use it to rank, discipline, terminate, or "
            "make consequential decisions about employees."
        )


st.sidebar.markdown("---")
st.sidebar.caption("HR Analytics Portfolio Project")
st.sidebar.caption("Built with Python, Pandas, Scikit-learn & Streamlit")