
# Public Health Data Analytics Dashboard

## MIT611 Capstone Project

### Project Title
Public Health Data Analytics Dashboard for Risk Pattern Identification

## Project Overview

This project develops an interactive public health analytics
dashboard to identify patterns associated with self-reported
diabetes using the BRFSS 2015 dataset.

The dashboard combines data visualisation, machine learning,
and explainable artificial intelligence.

## Dataset

- Source: Behavioral Risk Factor Surveillance System (BRFSS)
- Year: 2015
- Original survey records: 441,456
- Valid Yes/No diabetes responses: 429,360
- Primary outcome: Self-reported diabetes

## Technologies

- Python
- Pandas
- Scikit-learn
- Streamlit
- Plotly
- SHAP
- LIME
- Jupyter Notebook

## Machine Learning

Two classification algorithms were investigated:

1. Logistic Regression
2. Random Forest

Model and threshold selection were performed using
validation data.

The selected final model was Random Forest.

### Final Test Performance

| Metric | Result |
|---|---|
| Accuracy | 79.14% |
| Precision | 34.19% |
| Recall | 61.03% |
| F1-score | 0.4382 |
| ROC-AUC | 0.8102 |
| Classification Threshold | 0.20 |

The final evaluation used 85,872 held-out test records.

## Explainable AI

SHAP and LIME were used to investigate how health
indicators contribute to the model's predictions.

These explanations are preliminary and are not
evidence of causal relationships.

## Dashboard Features

- Diabetes distribution analysis
- Age group analysis
- BMI category analysis
- Smoking status analysis
- General health analysis
- Stroke and heart attack history analysis
- Interactive demographic filters
- CSV data export
- Machine learning predictions
- Model performance evaluation
- Confusion matrix
- SHAP and LIME explanations

## Running the Dashboard

Activate the project's Python virtual environment,
install the required dependencies, and run:

```bash
streamlit run dashboard/app.py
```

## Research Limitations

The dataset contains self-reported survey information.
The reported analyses are unweighted, and model performance
has not been independently or clinically validated.

This dashboard is intended for educational and
research purposes only.
s