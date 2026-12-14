
# Step 6.36: Streamlit Dashboard Homepage

import streamlit as st

# Configure dashboard
st.set_page_config(
    page_title="Public Health Analytics Dashboard",
    page_icon="🏥",
    layout="wide"
)

# Dashboard title
st.title("🏥 Public Health Analytics Dashboard")

st.markdown(
    "### Risk Pattern Identification Using BRFSS 2015 Data"
)

st.write(
    "An interactive public health analytics dashboard "
    "for exploring health patterns and machine-learning "
    "classification of self-reported diabetes."
)

st.divider()

# Dashboard overview
st.subheader("📊 Project Overview")

st.info(
    "This project uses the BRFSS 2015 dataset "
    "to analyse health indicators and identify "
    "patterns associated with self-reported diabetes."
)

# Project sections
st.subheader("Dashboard Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 📈 Health Analytics")
    st.write(
        "Explore diabetes prevalence and "
        "health-factor relationships."
    )

with col2:
    st.markdown("#### 🤖 Machine Learning")
    st.write(
        "Compare Logistic Regression and "
        "Random Forest classification models."
    )

with col3:
    st.markdown("#### 🔍 Explainable AI")
    st.write(
        "Understand model predictions "
        "using SHAP and LIME."
    )

st.divider()

st.caption(
    "MIT611 Capstone Project | BRFSS 2015 Dataset"
)

st.warning(
    "This dashboard is for research and educational "
    "purposes only. Model predictions are not "
    "medical diagnoses."
)


# Step 6.37: Load BRFSS 2015 dataset

from pathlib import Path
import pandas as pd

# Locate project folder
project_dir = Path(__file__).resolve().parent.parent

# Dataset location
data_path = project_dir / "data" / "2015.csv"

# Columns needed for dashboard
dashboard_columns = [
    "DIABETE3",
    "CVDSTRK3",
    "CVDINFR4",
    "_BMI5",
    "_AGEG5YR",
    "GENHLTH",
    "_SMOKER3",
    "_LLCPWT"
]

# Cache dataset to avoid reloading on every interaction
@st.cache_data
def load_health_data():
    return pd.read_csv(
        data_path,
        usecols=dashboard_columns,
        low_memory=False
    )

st.divider()
st.header("📂 Dataset Overview")

try:
    health_df = load_health_data()

    st.success("BRFSS 2015 dataset loaded successfully!")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Survey Records",
            f"{len(health_df):,}"
        )

    with col2:
        st.metric(
            "Loaded Variables",
            len(health_df.columns)
        )

    st.subheader("Dataset Preview")

    st.dataframe(
        health_df.head(10),
        use_container_width=True
    )

    st.caption(
        "Source: BRFSS 2015. These are survey "
        "records, not necessarily unique individuals."
    )

except Exception as error:
    st.error(f"Dataset loading failed: {error}")


# Step 6.38: Interactive diabetes distribution

import plotly.express as px

st.divider()
st.header("📊 Diabetes Response Distribution")

# BRFSS 2015 DIABETE3 response codes
diabetes_labels = {
    1: "Diabetes",
    2: "During pregnancy only",
    3: "No diabetes",
    4: "Prediabetes / borderline"
}

# Keep valid, interpretable responses
diabetes_data = health_df[
    health_df["DIABETE3"].isin(diabetes_labels)
].copy()

diabetes_data["Diabetes Status"] = (
    diabetes_data["DIABETE3"].map(diabetes_labels)
)

# Count respondents by category
diabetes_counts = (
    diabetes_data["Diabetes Status"]
    .value_counts()
    .rename_axis("Diabetes Status")
    .reset_index(name="Respondents")
)

# Interactive chart
fig = px.bar(
    diabetes_counts,
    x="Diabetes Status",
    y="Respondents",
    color="Diabetes Status",
    text="Respondents",
    title="Self-Reported Diabetes Status - BRFSS 2015"
)

fig.update_traces(
    texttemplate="%{text:,}",
    textposition="outside"
)

fig.update_layout(
    showlegend=False,
    xaxis_title="Diabetes Response",
    yaxis_title="Number of Respondents"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Unweighted survey response counts. "
    "Unknown, refused and missing responses are excluded."
)


# Step 6.39: Diabetes analysis by age group

st.divider()
st.header("👥 Diabetes Analysis by Age Group")

# BRFSS 2015 age group labels
age_labels = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80+"
}

# Keep valid age groups and diabetes responses
age_data = health_df[
    health_df["_AGEG5YR"].isin(age_labels)
    & health_df["DIABETE3"].isin([1, 3])
].copy()

# Create readable age labels
age_data["Age Group"] = (
    age_data["_AGEG5YR"].map(age_labels)
)

# Create binary diabetes indicator
age_data["Diabetes"] = (
    age_data["DIABETE3"] == 1
).astype(int)

# Calculate diabetes percentage by age group
age_summary = (
    age_data.groupby("Age Group", observed=True)
    .agg(
        Respondents=("Diabetes", "size"),
        Diabetes_Cases=("Diabetes", "sum"),
        Diabetes_Percentage=("Diabetes", "mean")
    )
    .reset_index()
)

age_summary["Diabetes_Percentage"] *= 100

# Preserve correct age group order
age_order = list(age_labels.values())

age_summary["Age Group"] = pd.Categorical(
    age_summary["Age Group"],
    categories=age_order,
    ordered=True
)

age_summary = age_summary.sort_values("Age Group")

# Interactive Plotly chart
fig_age = px.bar(
    age_summary,
    x="Age Group",
    y="Diabetes_Percentage",
    text="Diabetes_Percentage",
    title="Reported Diabetes by Age Group - BRFSS 2015",
    labels={
        "Diabetes_Percentage":
            "Respondents Reporting Diabetes (%)"
    }
)

fig_age.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside"
)

fig_age.update_layout(
    xaxis_title="Age Group",
    yaxis_title="Reported Diabetes (%)"
)

st.plotly_chart(
    fig_age,
    use_container_width=True
)

# Show summary table
with st.expander("View Age Group Statistics"):
    st.dataframe(
        age_summary,
        use_container_width=True
    )

st.caption(
    "Unweighted percentages among respondents "
    "answering Yes or No to the diabetes question. "
    "Pregnancy-only, prediabetes, unknown and "
    "missing responses are excluded."
)

# Step 6.40: Diabetes analysis by BMI category

st.divider()
st.header("⚖️ Diabetes Analysis by BMI Category")

# Keep valid diabetes responses and BMI values
bmi_data = health_df[
    health_df["DIABETE3"].isin([1, 3])
    & health_df["_BMI5"].notna()
].copy()

# Convert BRFSS BMI values to actual BMI
bmi_data["BMI"] = bmi_data["_BMI5"] / 100

# Exclude invalid BMI values
bmi_data = bmi_data[
    bmi_data["BMI"] > 0
].copy()

# Categorise BMI
bmi_data["BMI Category"] = pd.cut(
    bmi_data["BMI"],
    bins=[0, 18.5, 25, 30, float("inf")],
    labels=[
        "Underweight",
        "Normal weight",
        "Overweight",
        "Obesity"
    ],
    right=False
)

# Binary diabetes response
bmi_data["Diabetes"] = (
    bmi_data["DIABETE3"] == 1
).astype(int)

# Calculate diabetes percentage
bmi_summary = (
    bmi_data.groupby(
        "BMI Category",
        observed=True
    )
    .agg(
        Respondents=("Diabetes", "size"),
        Diabetes_Cases=("Diabetes", "sum"),
        Diabetes_Percentage=("Diabetes", "mean")
    )
    .reset_index()
)

bmi_summary["Diabetes_Percentage"] *= 100

# Interactive chart
fig_bmi = px.bar(
    bmi_summary,
    x="BMI Category",
    y="Diabetes_Percentage",
    text="Diabetes_Percentage",
    color="BMI Category",
    title="Reported Diabetes by BMI Category - BRFSS 2015"
)

fig_bmi.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside"
)

fig_bmi.update_layout(
    showlegend=False,
    xaxis_title="BMI Category",
    yaxis_title="Respondents Reporting Diabetes (%)"
)

st.plotly_chart(
    fig_bmi,
    use_container_width=True
)

with st.expander("View BMI Category Statistics"):
    st.dataframe(
        bmi_summary,
        use_container_width=True
    )

st.caption(
    "BMI categories use standard adult cut-offs. "
    "Percentages are unweighted and exclude "
    "missing BMI and non-Yes/No diabetes responses."
)

# Step 6.41: Diabetes analysis by smoking status

st.divider()
st.header("🚬 Diabetes Analysis by Smoking Status")

smoking_labels = {
    1: "Everyday smoker",
    2: "Some-day smoker",
    3: "Former smoker",
    4: "Never smoked"
}

smoking_data = health_df[
    health_df["DIABETE3"].isin([1, 3])
    & health_df["_SMOKER3"].isin([1, 2, 3, 4])
].copy()

smoking_data["Smoking Status"] = (
    smoking_data["_SMOKER3"].map(smoking_labels)
)

smoking_data["Diabetes"] = (
    smoking_data["DIABETE3"] == 1
).astype(int)

smoking_summary = (
    smoking_data.groupby("Smoking Status")
    .agg(
        Respondents=("Diabetes", "size"),
        Diabetes_Cases=("Diabetes", "sum"),
        Diabetes_Percentage=("Diabetes", "mean")
    )
    .reset_index()
)

smoking_summary["Diabetes_Percentage"] *= 100

smoking_order = list(smoking_labels.values())

fig_smoking = px.bar(
    smoking_summary,
    x="Smoking Status",
    y="Diabetes_Percentage",
    color="Smoking Status",
    text="Diabetes_Percentage",
    category_orders={
        "Smoking Status": smoking_order
    },
    title="Reported Diabetes by Smoking Status - BRFSS 2015"
)

fig_smoking.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside"
)

fig_smoking.update_layout(
    showlegend=False,
    xaxis_title="Smoking Status",
    yaxis_title="Respondents Reporting Diabetes (%)"
)

st.plotly_chart(
    fig_smoking,
    use_container_width=True
)

with st.expander("View Smoking Status Statistics"):
    st.dataframe(
        smoking_summary,
        use_container_width=True
    )

st.caption(
    "Unweighted percentages among respondents with "
    "valid smoking status and Yes/No diabetes responses. "
    "Differences may be influenced by age and other factors."
)

# Step 6.42: Diabetes analysis by general health status

st.divider()
st.header("❤️ Diabetes Analysis by General Health Status")

health_labels = {
    1: "Excellent",
    2: "Very good",
    3: "Good",
    4: "Fair",
    5: "Poor"
}

general_health_data = health_df[
    health_df["DIABETE3"].isin([1, 3])
    & health_df["GENHLTH"].isin([1, 2, 3, 4, 5])
].copy()

general_health_data["General Health"] = (
    general_health_data["GENHLTH"].map(health_labels)
)

general_health_data["Diabetes"] = (
    general_health_data["DIABETE3"] == 1
).astype(int)

general_health_summary = (
    general_health_data.groupby("General Health")
    .agg(
        Respondents=("Diabetes", "size"),
        Diabetes_Cases=("Diabetes", "sum"),
        Diabetes_Percentage=("Diabetes", "mean")
    )
    .reset_index()
)

general_health_summary["Diabetes_Percentage"] *= 100

health_order = list(health_labels.values())

fig_health = px.bar(
    general_health_summary,
    x="General Health",
    y="Diabetes_Percentage",
    color="General Health",
    text="Diabetes_Percentage",
    category_orders={
        "General Health": health_order
    },
    title="Reported Diabetes by General Health Status - BRFSS 2015"
)

fig_health.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside"
)

fig_health.update_layout(
    showlegend=False,
    xaxis_title="Self-Rated General Health",
    yaxis_title="Respondents Reporting Diabetes (%)"
)

st.plotly_chart(
    fig_health,
    use_container_width=True
)

with st.expander("View General Health Statistics"):
    st.dataframe(
        general_health_summary,
        use_container_width=True
    )

st.caption(
    "Unweighted percentages among respondents with "
    "valid general health and Yes/No diabetes responses. "
    "These associations do not establish causation."
)

# Step 6.43: Diabetes analysis by stroke history

st.divider()
st.header("🧠 Diabetes Analysis by Stroke History")

stroke_data = health_df[
    health_df["DIABETE3"].isin([1, 3])
    & health_df["CVDSTRK3"].isin([1, 2])
].copy()

stroke_data["Stroke History"] = stroke_data["CVDSTRK3"].map({
    1: "History of stroke",
    2: "No history of stroke"
})

stroke_data["Diabetes"] = (
    stroke_data["DIABETE3"] == 1
).astype(int)

stroke_summary = (
    stroke_data.groupby("Stroke History")
    .agg(
        Respondents=("Diabetes", "size"),
        Diabetes_Cases=("Diabetes", "sum"),
        Diabetes_Percentage=("Diabetes", "mean")
    )
    .reset_index()
)

stroke_summary["Diabetes_Percentage"] *= 100

fig_stroke = px.bar(
    stroke_summary,
    x="Stroke History",
    y="Diabetes_Percentage",
    color="Stroke History",
    text="Diabetes_Percentage",
    title="Reported Diabetes by Stroke History - BRFSS 2015",
    category_orders={
        "Stroke History": [
            "History of stroke",
            "No history of stroke"
        ]
    }
)

fig_stroke.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside"
)

fig_stroke.update_layout(
    showlegend=False,
    xaxis_title="Stroke History",
    yaxis_title="Respondents Reporting Diabetes (%)"
)

st.plotly_chart(
    fig_stroke,
    use_container_width=True
)

with st.expander("View Stroke History Statistics"):
    st.dataframe(
        stroke_summary,
        use_container_width=True
    )

st.caption(
    "Unweighted percentages among respondents with valid "
    "stroke history and Yes/No diabetes responses. "
    "This analysis does not establish a causal relationship."
)

# Step 6.44: Diabetes analysis by heart attack history

st.divider()
st.header("❤️‍🩹 Diabetes Analysis by Heart Attack History")

heart_data = health_df[
    health_df["DIABETE3"].isin([1, 3])
    & health_df["CVDINFR4"].isin([1, 2])
].copy()

heart_data["Heart Attack History"] = heart_data["CVDINFR4"].map({
    1: "History of heart attack",
    2: "No history of heart attack"
})

heart_data["Diabetes"] = (
    heart_data["DIABETE3"] == 1
).astype(int)

heart_summary = (
    heart_data.groupby("Heart Attack History")
    .agg(
        Respondents=("Diabetes", "size"),
        Diabetes_Cases=("Diabetes", "sum"),
        Diabetes_Percentage=("Diabetes", "mean")
    )
    .reset_index()
)

heart_summary["Diabetes_Percentage"] *= 100

fig_heart = px.bar(
    heart_summary,
    x="Heart Attack History",
    y="Diabetes_Percentage",
    color="Heart Attack History",
    text="Diabetes_Percentage",
    title="Reported Diabetes by Heart Attack History - BRFSS 2015",
    category_orders={
        "Heart Attack History": [
            "History of heart attack",
            "No history of heart attack"
        ]
    }
)

fig_heart.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside"
)

fig_heart.update_layout(
    showlegend=False,
    xaxis_title="Heart Attack History",
    yaxis_title="Respondents Reporting Diabetes (%)"
)

st.plotly_chart(
    fig_heart,
    use_container_width=True
)

with st.expander("View Heart Attack History Statistics"):
    st.dataframe(
        heart_summary,
        use_container_width=True
    )

st.caption(
    "Unweighted percentages among respondents with valid "
    "heart attack history and Yes/No diabetes responses. "
    "These results show association, not causation."
)


# Step 6.45: Interactive Health Data Explorer

st.divider()
st.header("🎛️ Interactive Health Data Explorer")

st.write(
    "Explore self-reported diabetes patterns by selecting "
    "an age group and smoking status."
)

age_group_labels = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80+"
}

smoking_status_labels = {
    1: "Everyday smoker",
    2: "Some-day smoker",
    3: "Former smoker",
    4: "Never smoked"
}
# Step 6.46: Reset dashboard filters
def reset_filters():
    st.session_state["age_filter"] = "All Age Groups"
    st.session_state["smoking_filter"] = "All Smoking Statuses"

st.button("🔄 Reset Filters", on_click=reset_filters)

selected_age = st.selectbox(
    "Select Age Group",
    options=["All Age Groups"] + list(age_group_labels.values()),
    key="age_filter"
)

selected_smoking = st.selectbox(
    "Select Smoking Status",
    options=["All Smoking Statuses"] + list(smoking_status_labels.values()),
    key="smoking_filter"
)

# Keep only valid Yes/No diabetes responses
filtered_data = health_df[
    health_df["DIABETE3"].isin([1, 3])
].copy()

# Apply age filter
if selected_age != "All Age Groups":
    selected_age_code = next(
        code for code, label in age_group_labels.items()
        if label == selected_age
    )

    filtered_data = filtered_data[
        filtered_data["_AGEG5YR"] == selected_age_code
    ]

# Apply smoking filter
if selected_smoking != "All Smoking Statuses":
    selected_smoking_code = next(
        code for code, label in smoking_status_labels.items()
        if label == selected_smoking
    )

    filtered_data = filtered_data[
        filtered_data["_SMOKER3"] == selected_smoking_code
    ]

# Calculate statistics after applying both filters
total_respondents = len(filtered_data)

diabetes_cases = int(
    (filtered_data["DIABETE3"] == 1).sum()
)

diabetes_percentage = (
    diabetes_cases / total_respondents * 100
    if total_respondents > 0
    else 0.0
)

# Display statistics
col1, col2, col3 = st.columns(3)

col1.metric(
    "Valid Respondents",
    f"{total_respondents:,}"
)

col2.metric(
    "Reported Diabetes Cases",
    f"{diabetes_cases:,}"
)

col3.metric(
    "Reported Diabetes (%)",
    f"{diabetes_percentage:.2f}%"
)

st.caption(
    "Unweighted BRFSS 2015 results. Only valid Yes/No "
    "diabetes responses are included. Filters are applied "
    "together. These percentages are not population-weighted estimates."
)
# Step 6.47: Download filtered health data

st.subheader("📥 Download Filtered Data")

csv_data = filtered_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Filtered Data (CSV)",
    data=csv_data,
    file_name="filtered_health_data.csv",
    mime="text/csv"
)
# Step 6.53: Prepare machine learning predictions

import json
import joblib
from pathlib import Path

model_dir = Path(__file__).resolve().parent.parent / "models"

@st.cache_resource
def load_ml_models():
    lr = joblib.load(
        model_dir / "logistic_regression_model.joblib"
    )

    rf = joblib.load(
        model_dir / "random_forest_model.joblib"
    )

    with open(model_dir / "model_config.json", "r") as file:
        config = json.load(file)

    return lr, rf, config


lr_model, rf_model, model_config = load_ml_models()

# Step 6.57: Load validated machine learning model

@st.cache_resource
def load_validated_model():
    project_root = Path(__file__).resolve().parent.parent
    models_folder = project_root / "models"

    model_path = models_folder / "validated_random_forest.joblib"
    config_path = models_folder / "validated_model_config.json"

    model = joblib.load(model_path)

    with open(config_path, "r") as file:
        config = json.load(file)

    return model, config


validated_model, validated_config = load_validated_model()

# Step 6.58: Predict using validated Random Forest

def predict_validated_diabetes(data):
    features = validated_config["features"]

    input_data = data[features].copy()

    # Convert BRFSS BMI values to actual BMI
    input_data["_BMI5"] = input_data["_BMI5"] / 100

    # Find the diabetes-positive class
    positive_index = list(validated_model.classes_).index(1)

    probabilities = validated_model.predict_proba(input_data)[
        :, positive_index
    ]

    return probabilities

def predict_diabetes(data):
    input_data = data[model_config["features"]].copy()

    # Convert raw BRFSS BMI to actual BMI units
    input_data["_BMI5"] = input_data["_BMI5"] / 100

    lr_positive_index = list(lr_model.classes_).index(1)
    rf_positive_index = list(rf_model.classes_).index(1)

    lr_prob = lr_model.predict_proba(input_data)[
        :, lr_positive_index
    ]

    rf_prob = rf_model.predict_proba(input_data)[
        :, rf_positive_index
    ]

    return lr_prob, rf_prob

# Step 6.54: Display Machine Learning Predictions

st.divider()
st.header("🤖 Machine Learning Diabetes Predictions")

st.write(
    "Compare Logistic Regression and Random Forest "
    "predictions using the currently filtered BRFSS 2015 data."
)

if filtered_data.empty:
    st.warning("No respondents match the selected filters.")

else:
    lr_prob, rf_prob = predict_diabetes(filtered_data)

    prediction_summary = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest"],
        "Average Predicted Probability (%)": [
            lr_prob.mean() * 100,
            rf_prob.mean() * 100
        ]
    })

    st.dataframe(
        prediction_summary.style.format({
            "Average Predicted Probability (%)": "{:.2f}%"
        }),
        use_container_width=True
    )

    st.caption(
        "These are average model-predicted probabilities, "
        "not observed diabetes rates or clinical diagnoses. "
        "Results are unweighted."
    )

    # Step 6.55: Machine Learning Model Comparison Chart

st.subheader("📊 Machine Learning Model Comparison")

if not filtered_data.empty:

    fig_ml = px.bar(
        prediction_summary,
        x="Model",
        y="Average Predicted Probability (%)",
        color="Model",
        text="Average Predicted Probability (%)",
        title="Average Predicted Diabetes Probability by Model"
    )

    fig_ml.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig_ml.update_layout(
        showlegend=False,
        yaxis_title="Average Predicted Probability (%)",
        xaxis_title="Machine Learning Model",
        yaxis_range=[0, 100]
    )

    st.plotly_chart(
        fig_ml,
        use_container_width=True
    )

    st.caption(
        "This chart compares average model predictions, "
        "not model accuracy or clinical risk."
    )
    # Step 6.59: Validated Random Forest Predictions

st.divider()
st.header("🎯 Validated Random Forest Predictions")

st.write(
    "Predictions from the validated Random Forest model "
    "using the selected classification threshold."
)

if filtered_data.empty:
    st.warning("No respondents match the selected filters.")

else:
    validated_probabilities = predict_validated_diabetes(
        filtered_data
    )

    threshold = validated_config["threshold"]

    validated_predictions = (
        validated_probabilities >= threshold
    ).astype(int)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Threshold",
        f"{threshold:.2f}"
    )

    col2.metric(
        "Predicted Diabetes-Positive",
        f"{validated_predictions.sum():,}"
    )

    col3.metric(
        "Predicted Positive (%)",
        f"{validated_predictions.mean() * 100:.2f}%"
    )

    st.caption(
        "These are model classifications of survey responses, "
        "not confirmed diabetes diagnoses. The displayed "
        "percentages are unweighted."
    )
    # Step 6.60: Validated Model Performance

st.divider()
st.header("📊 Validated Model Performance")

st.write(
    "Final Random Forest performance on the held-out "
    "20% BRFSS 2015 test dataset."
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Accuracy",
    f"{validated_config['test_accuracy'] * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{validated_config['test_precision'] * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{validated_config['test_recall'] * 100:.2f}%"
)


col4, col5, col6 = st.columns(3)

col4.metric(
    "F1-score",
    f"{validated_config['test_f1']:.4f}"
)

col5.metric(
    "ROC-AUC",
    f"{validated_config['test_roc_auc']:.4f}"
)

col6.metric(
    "Classification Threshold",
    f"{validated_config['threshold']:.2f}"
)

st.info(
    "Evaluation dataset: 85,872 held-out test records. "
    "The Random Forest model and classification threshold "
    "were selected using validation data."
)


st.caption(
    "These metrics were calculated on the held-out test set "
    "using the model and threshold selected on validation data. "
    "Results are unweighted and do not represent clinical validation."
)
# Step 6.73: Random Forest Evaluation Metrics Chart

st.divider()
st.subheader("📈 Random Forest Evaluation Metrics")

evaluation_metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC"
    ],
    "Score": [
        validated_config["test_accuracy"],
        validated_config["test_precision"],
        validated_config["test_recall"],
        validated_config["test_f1"],
        validated_config["test_roc_auc"]
    ]
})

fig_evaluation = px.bar(
    evaluation_metrics,
    x="Metric",
    y="Score",
    color="Metric",
    text="Score",
    title="Random Forest Performance on Held-Out Test Data"
)

fig_evaluation.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)

fig_evaluation.update_layout(
    showlegend=False,
    yaxis_range=[0, 1],
    xaxis_title="Evaluation Metric",
    yaxis_title="Score"
)

st.plotly_chart(
    fig_evaluation,
    use_container_width=True
)

st.caption(
    "Performance metrics from 85,872 held-out test records. "
    "Accuracy, precision, recall and F1-score use the "
    "validated classification threshold of 0.20. "
    "ROC-AUC evaluates discrimination across thresholds."
)

# Step 6.74: Model Performance Interpretation

st.subheader("📝 Model Performance Interpretation")

st.markdown("""
The validated Random Forest model achieved an accuracy of
**79.14%** and an ROC-AUC score of **0.8102** on the
held-out BRFSS 2015 test dataset.

Using the selected classification threshold of **0.20**:

- **Precision (34.19%):** Approximately 34 out of every
  100 diabetes-positive predictions were correct.
- **Recall (61.03%):** The model identified approximately
  61 out of every 100 respondents who reported diabetes.
- **F1-score (0.4382):** Summarises the balance between
  precision and recall.
- **ROC-AUC (0.8102):** Indicates the model's ability
  to distinguish between the two classes across thresholds.

The model identifies statistical patterns in self-reported
survey data. Its relatively low precision means that many
positive predictions are false positives.
""")

st.info(
    "These findings support exploratory public health "
    "analytics, but the model is not suitable for "
    "clinical diagnosis or individual medical decisions."
)

# Step 6.61: Validated Random Forest Confusion Matrix

st.divider()
st.header("🔍 Validated Model Confusion Matrix")

import plotly.graph_objects as go

confusion_matrix_values = [
    [60969, 13452],
    [4463, 6988]
]

fig_cm = go.Figure(
    data=go.Heatmap(
        z=confusion_matrix_values,
        x=["Predicted No Diabetes", "Predicted Diabetes"],
        y=["Actual No Diabetes", "Actual Diabetes"],
        colorscale="Blues",
        text=confusion_matrix_values,
        texttemplate="%{text:,}",
        textfont={"size": 18},
        hovertemplate="%{y}<br>%{x}<br>Count: %{z:,}<extra></extra>"
    )
)

fig_cm.update_layout(
    title="Random Forest Confusion Matrix (Test Set)",
    xaxis_title="Predicted Classification",
    yaxis_title="Actual Classification",
    height=450
)

fig_cm.update_yaxes(autorange="reversed")

st.plotly_chart(fig_cm, use_container_width=True)

st.caption(
    "Confusion matrix calculated on 85,872 held-out test "
    "records using the validated Random Forest model "
    "and classification threshold of 0.20."
)

# Step 6.75: Confusion Matrix Interpretation

st.subheader("📝 Confusion Matrix Interpretation")

col1, col2 = st.columns(2)

with col1:
    st.metric("True Negatives", "60,969")
    st.metric("False Positives", "13,452")

with col2:
    st.metric("False Negatives", "4,463")
    st.metric("True Positives", "6,988")

st.markdown("""
The confusion matrix shows how the validated Random
Forest model classified the held-out test records.

- **True Negatives (60,969):** Correctly classified
  respondents who did not report diabetes.
- **False Positives (13,452):** Respondents incorrectly
  classified as diabetes-positive.
- **False Negatives (4,463):** Respondents with reported
  diabetes who were incorrectly classified as negative.
- **True Positives (6,988):** Correctly identified
  respondents who reported diabetes.

The results show that the model identifies approximately
61% of reported diabetes cases, but produces a
substantial number of false-positive predictions.
""")

st.caption(
    "Confusion matrix results are based on 85,872 "
    "held-out test records using a threshold of 0.20."
)

# Step 6.70: SHAP and LIME Explainable AI Dashboard

st.divider()
st.header("🧠 Explainable AI: SHAP and LIME")

st.write(
    "Explore how different health indicators contribute "
    "to the validated Random Forest model's predictions."
)

# Locate saved explanation charts
explanation_dir = Path(__file__).resolve().parent.parent / "reports"

# SHAP feature importance
st.subheader("📊 SHAP Feature Importance")

st.image(
    str(explanation_dir / "shap_feature_importance.png"),
    caption="Mean absolute SHAP values for 100 sampled validation records."
)

# SHAP beeswarm
st.subheader("🔬 SHAP Beeswarm Plot")

st.image(
    str(explanation_dir / "shap_beeswarm.png"),
    caption="Feature contributions for 100 sampled validation records."
)

# LIME explanation
st.subheader("🔍 LIME Individual Prediction Explanation")

st.image(
    str(explanation_dir / "lime_explanation.png"),
    caption="Local explanation of one validation respondent's "
            "predicted diabetes probability."
)


st.info(
    "These preliminary explanations describe model behaviour, "
    "not medical causation. SHAP results are based on 100 "
    "sampled validation records, while LIME explains one "
    "individual prediction."
)

# Step 6.71: Explainable AI Interpretation

st.divider()
st.header("📋 Explainable AI Interpretation")

st.subheader("Key Findings")

st.markdown("""
The preliminary SHAP analysis suggests that:

- **General health status** has the largest average
  contribution to model predictions in the sampled records.
- **Body Mass Index (BMI)** is another influential feature.
- **Age group** also contributes substantially to
  predicted diabetes probability.

The LIME explanation demonstrates how individual health
indicators influence the model's prediction for one
selected respondent.
""")

st.subheader("Research Limitations")

st.warning("""
These explanations are preliminary.

SHAP results are based on 100 validation records, while
LIME explains one individual prediction.

The BRFSS dataset contains self-reported health information.
The findings identify statistical patterns in model predictions,
not causal relationships or clinical diagnoses.

A larger explanation sample and additional validation are
recommended before drawing broader conclusions.
""")

# Step 6.76: Research Conclusions and Future Work

st.divider()
st.header("📚 Research Conclusions and Future Work")

st.subheader("Research Conclusions")

st.markdown("""
The BRFSS 2015 analysis identified associations between
self-reported diabetes and several health indicators,
including age, BMI, general health status, stroke history,
and heart attack history.

The validated Random Forest model achieved an ROC-AUC
of **0.8102** and a recall of **61.03%** at the selected
classification threshold of **0.20**.

Preliminary SHAP and LIME explanations provide insights
into how health indicators contribute to the model's
predictions.

These findings demonstrate the potential of combining
interactive visualisation, machine learning, and
explainable AI for exploratory public health analytics.
""")

st.subheader("Future Improvements")

st.markdown("""
- Incorporate BRFSS survey weights for population-level
  estimates.
- Evaluate model performance across demographic groups.
- Expand SHAP and LIME analysis to larger samples.
- Investigate additional machine learning approaches.
- Validate model performance using independent datasets.
- Improve dashboard usability and accessibility.
""")

st.warning(
    "This dashboard is intended for educational and "
    "research purposes. Its findings do not establish "
    "causation and should not be used for medical diagnosis."
)
