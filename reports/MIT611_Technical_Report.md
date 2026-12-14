
# MIT611 Capstone Technical Report

## Project Title
Public Health Data Analytics Dashboard for Risk Pattern Identification

## 1. Introduction
This project investigates public health risk patterns using
the BRFSS 2015 dataset. It combines exploratory data
analysis, machine learning, interactive visualisation,
and explainable artificial intelligence.

## 2. Project Objectives
- Identify patterns associated with self-reported diabetes.
- Develop an interactive public health dashboard.
- Compare machine learning classification models.
- Evaluate model performance using held-out test data.
- Interpret predictions using SHAP and LIME.

## 3. Dataset
Dataset: Behavioral Risk Factor Surveillance System
(BRFSS), 2015.

The analysis focuses on diabetes and selected health
indicators, including age, BMI, general health,
smoking, stroke history, and heart attack history.


## 4. Data Preprocessing

### 4.1 Data Collection

The project uses the Behavioral Risk Factor Surveillance
System (BRFSS) 2015 dataset.

The original dataset contained 441,456 survey records.

Seven variables were initially selected for analysis:

- DIABETE3: Self-reported diabetes status
- CVDSTRK3: History of stroke
- CVDINFR4: History of heart attack
- _BMI5: Body Mass Index
- _AGEG5YR: Age group
- GENHLTH: General health status
- _SMOKER3: Smoking status

### 4.2 Target Variable Preparation

The DIABETE3 variable was converted into a binary
classification target:

- 1: Respondent reported diabetes
- 0: Respondent reported no diabetes

The original BRFSS codes were interpreted as:

- DIABETE3 = 1: Diabetes
- DIABETE3 = 3: No diabetes

Other diabetes response categories, unknown responses,
and missing target values were excluded.

After target cleaning, 429,360 records remained:

- Diabetes-positive: 57,256
- Diabetes-negative: 372,104

### 4.3 Missing Value Analysis

Missing values were examined in the selected predictors.

| Variable | Missing Values |
|---|---:|
| GENHLTH | 1,192 |
| CVDINFR4 | 2,004 |
| CVDSTRK3 | 1,102 |
| _AGEG5YR | 5,128 |
| _BMI5 | 35,155 |
| _SMOKER3 | 17,481 |

Missing predictor values were handled within the
machine learning preprocessing pipeline.

### 4.4 Feature Transformation

Six predictor variables were used for model training.

BMI values in the BRFSS dataset were stored as
BMI multiplied by 100. These values were divided
by 100 to obtain standard BMI units.

The preprocessing pipeline applied:

- Median imputation for numerical BMI values.
- Standard scaling for numerical features.
- Most-frequent imputation for categorical features.
- One-hot encoding for categorical variables.

These preprocessing steps were included in the
machine learning pipeline to reduce the risk of
data leakage.

### 4.5 Dataset Splitting

The cleaned dataset was divided using stratified
sampling to preserve the diabetes class distribution.

The initial split allocated:

- 80% to training and validation.
- 20% to held-out testing.

The training portion was subsequently divided into
training and validation subsets.

Final dataset sizes:

| Dataset | Records |
|---|---:|
| Training | 274,790 |
| Validation | 68,698 |
| Testing | 85,872 |
| Total | 429,360 |

The training set was used to fit the models.
The validation set was used for model comparison
and classification threshold selection.

The held-out test set was reserved for final
performance evaluation.



## 5. Machine Learning Methodology

### 5.1 Model Selection

Two supervised machine learning algorithms were
implemented to classify self-reported diabetes:

- Logistic Regression
- Random Forest

Logistic Regression was used as a baseline
classification model.

Random Forest was evaluated as an ensemble learning
approach capable of modelling nonlinear relationships
between health indicators.

### 5.2 Model Training

Both models were trained using the six selected
health indicators:

- Stroke history (CVDSTRK3)
- Heart attack history (CVDINFR4)
- Body Mass Index (_BMI5)
- Age group (_AGEG5YR)
- General health status (GENHLTH)
- Smoking status (_SMOKER3)

The final training dataset contained 274,790 records.

Preprocessing was incorporated into the model
pipelines to handle missing values and transform
predictor variables consistently.

### 5.3 Model Validation

A separate validation dataset containing 68,698
records was used to compare the trained models.

Predicted diabetes probabilities were evaluated
using different classification thresholds:

- 0.10
- 0.15
- 0.20
- 0.25
- 0.30
- 0.40
- 0.50

Precision, recall, and F1-score were calculated
to examine classification performance.

F1-score was used as the primary selection metric
because it considers both precision and recall.

### 5.4 Validation Results

At a classification threshold of 0.20, the
following validation results were obtained:

| Model | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Logistic Regression | 0.3363 | 0.6139 | 0.4346 |
| Random Forest | 0.3406 | 0.6051 | 0.4358 |

Random Forest achieved a slightly higher
validation F1-score than Logistic Regression.

### 5.5 Final Model Selection

The Random Forest model was selected using
validation F1-score.

The selected classification threshold was 0.20.

This threshold provided a balance between precision
and recall under the chosen evaluation criterion.

The selected model was subsequently evaluated
using the independent held-out test dataset.

The test dataset was not used to select the
classification model or classification threshold.

### 5.6 Model Persistence

The validated Random Forest pipeline was saved
using Joblib.

The following files were created:

- models/validated_random_forest.joblib
- models/validated_model_config.json

The configuration file stores the selected
classification threshold, predictor variables,
and final evaluation metrics.

These saved files are loaded by the Streamlit
dashboard to generate consistent predictions.s


## 6. Final Model Evaluation

### 6.1 Evaluation Overview

The validated Random Forest model was evaluated
using an independent held-out test dataset
containing 85,872 BRFSS 2015 records.

The model and classification threshold were selected
using validation data before final testing.

The selected classification threshold was 0.20.

### 6.2 Final Performance Metrics

The following results were obtained:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 79.14% |
| Precision | 34.19% |
| Recall | 61.03% |
| F1-score | 0.4382 |
| ROC-AUC | 0.8102 |
| Classification Threshold | 0.20 |

Accuracy represents the proportion of correctly
classified test records.

Precision indicates the proportion of positive
predictions that corresponded to respondents
reporting diabetes.

Recall measures the proportion of respondents
reporting diabetes who were correctly identified
by the model.

F1-score summarises the balance between precision
and recall.

ROC-AUC measures the model's ability to distinguish
between the two classes across classification
thresholds.

### 6.3 Confusion Matrix

The final confusion matrix was calculated using
the held-out test dataset.

| Actual / Predicted | No Diabetes | Diabetes |
|---|---:|---:|
| No Diabetes | 60,969 | 13,452 |
| Diabetes | 4,463 | 6,988 |

The confusion matrix contains:

- True Negatives: 60,969
- False Positives: 13,452
- False Negatives: 4,463
- True Positives: 6,988

The model correctly identified 6,988 respondents
who reported diabetes.

However, 13,452 respondents without reported
diabetes were incorrectly classified as positive.

Additionally, 4,463 respondents reporting diabetes
were incorrectly classified as negative.

### 6.4 Performance Interpretation

The Random Forest model achieved an ROC-AUC of
0.8102, demonstrating useful discrimination
between the two self-reported diabetes classes
within the held-out dataset.

At the selected threshold of 0.20, the model
identified approximately 61% of respondents
who reported diabetes.

However, precision was relatively low at 34.19%,
indicating that many positive classifications
were false positives.

The F1-score of 0.4382 reflects the trade-off
between precision and recall.

The model may support exploratory analysis of
population health patterns, but the results
are insufficient for clinical diagnosis.

### 6.5 Evaluation Limitations

The model was evaluated using unweighted BRFSS
2015 survey records.

The diabetes outcome was based on self-reported
survey responses rather than independently
verified clinical diagnoses.

The dataset contains class imbalance, with
substantially more diabetes-negative records
than diabetes-positive records.

The selected threshold reflects validation
F1-score optimisation and does not establish
a clinically appropriate decision threshold.

Additional evaluation using independent datasets,
demographic subgroups, and survey-weighted
approaches would be necessary before broader use.


## 7. Explainable Artificial Intelligence

### 7.1 Explainability Overview

Explainable Artificial Intelligence (XAI) techniques
were applied to improve the interpretability of the
validated Random Forest classification model.

Two explanation methods were used:

- SHAP (SHapley Additive exPlanations)
- LIME (Local Interpretable Model-agnostic Explanations)

These methods help examine how the selected health
indicators contribute to model predictions.

### 7.2 SHAP Analysis

SHAP was used to investigate the contributions of
individual predictor variables to the Random Forest
model's predictions.

Preliminary SHAP analysis was performed using a
sample of 100 validation records.

Two visualisations were generated:

- SHAP Feature Importance Plot
- SHAP Beeswarm Plot

The feature importance plot summarises the average
magnitude of feature contributions.

The beeswarm plot illustrates the distribution
and direction of SHAP contributions across the
sampled records.

### 7.3 SHAP Findings

The preliminary SHAP analysis suggested that
general health status was the most influential
predictor in the sampled records.

Body Mass Index (BMI) and age group also
contributed substantially to model predictions.

These findings describe model behaviour rather
than causal relationships between health
indicators and diabetes.

### 7.4 LIME Analysis

LIME was applied to explain an individual
prediction generated by the validated
Random Forest model.

LIME approximates the model's behaviour around
a selected observation using a locally
interpretable explanation.

The resulting visualisation demonstrates how
individual health indicators contribute to
the selected prediction.

### 7.5 Dashboard Integration

The SHAP and LIME explanation visualisations
were integrated into the Streamlit dashboard.

The following files were generated:

- reports/shap_feature_importance.png
- reports/shap_beeswarm.png
- reports/lime_explanation.png

These visualisations allow users to examine
model explanations alongside the dashboard's
health analytics and prediction results.

### 7.6 Explainability Limitations

The SHAP analysis was based on a limited sample
of 100 validation records.

LIME was used to explain one individual
prediction.

Therefore, these preliminary explanations
should not be interpreted as comprehensive
assessments of model behaviour.

SHAP and LIME explain statistical model
predictions and do not establish medical
causation or clinical validity.

Further analysis using larger samples and
additional validation is recommended.


## 8. Dashboard Implementation

### 8.1 Dashboard Development

An interactive public health analytics dashboard
was developed using Python and Streamlit.

The dashboard integrates exploratory data analysis,
machine learning predictions, model evaluation,
and explainable artificial intelligence.

The main dashboard application is located at:

- dashboard/app.py

### 8.2 Technologies Used

The dashboard was implemented using the following
technologies:

- Python: Data processing and application logic.
- Streamlit: Interactive web dashboard.
- Pandas: Dataset manipulation and analysis.
- Plotly: Interactive charts and visualisations.
- Scikit-learn: Machine learning pipelines.
- Joblib: Loading saved classification models.
- SHAP: Model feature contribution analysis.
- LIME: Individual prediction explanations.

### 8.3 Dataset Integration

The dashboard loads the BRFSS 2015 dataset
from the project's data directory.

The dataset includes self-reported diabetes
responses and selected health indicators.

Streamlit caching was implemented to reduce
repeated dataset loading during user interaction.

The dashboard displays dataset statistics
and a preview of the loaded records.

### 8.4 Interactive Health Analytics

The dashboard provides visualisations of
self-reported diabetes patterns across:

- Age groups
- Body Mass Index categories
- Smoking status
- General health status
- Stroke history
- Heart attack history

These charts help users explore associations
between health indicators and reported diabetes.

### 8.5 Interactive Filtering

The dashboard includes interactive filters
for age group and smoking status.

Users can select different combinations
to explore specific respondent groups.

Additional features include:

- Reset filters
- Display filtered respondent counts
- Calculate reported diabetes percentages
- Download filtered data as a CSV file

### 8.6 Machine Learning Integration

The dashboard integrates Logistic Regression
and Random Forest classification models.

Saved machine learning pipelines are loaded
using Joblib.

The dashboard compares average predicted
diabetes probabilities generated by both models.

The validated Random Forest model is also
integrated into the dashboard.

Its selected classification threshold of 0.20
is used to generate binary predictions.

### 8.7 Model Evaluation Visualisation

The dashboard presents final Random Forest
performance results obtained from the
held-out test dataset.

Displayed evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Classification threshold

The dashboard also displays the confusion
matrix and its interpretation.

An interactive chart provides a visual
comparison of the evaluation metrics.

### 8.8 Explainable AI Integration

The dashboard incorporates preliminary
SHAP and LIME explanations.

The explainability section displays:

- SHAP feature importance
- SHAP beeswarm plot
- LIME individual prediction explanation

These visualisations support interpretation
of the Random Forest model's predictions.

### 8.9 Dashboard Limitations

The dashboard uses self-reported BRFSS 2015
survey information.

Displayed prevalence percentages are
unweighted and should not be interpreted
as representative population estimates.

The machine learning results identify
statistical patterns rather than
confirmed medical diagnoses.

The dashboard is intended for educational
and exploratory research purposes only.


## 9. System Testing

### 9.1 Testing Overview

Functional testing was conducted to evaluate
the operation of the Public Health Data Analytics
Dashboard.

The testing focused on data loading, interactive
filtering, machine learning predictions, model
evaluation, explainable AI visualisations,
and overall application stability.

Eight functional tests were performed and
reported as successful.

### 9.2 Functional Testing Results

| Test ID | Test Description | Expected Result | Status |
|---|---|---|---|
| T01 | Dashboard loading | Dashboard opens without Python or Streamlit errors | Pass |
| T02 | Interactive filtering | Age and smoking filters update respondent statistics | Pass |
| T03 | Reset filters | Reset button restores default filter selections | Pass |
| T04 | CSV download | Downloaded CSV contains currently filtered records | Pass |
| T05 | Model predictions | Random Forest predictions update when filters change | Pass |
| T06 | Model evaluation | Held-out test metrics and confusion matrix remain unchanged when filters change | Pass |
| T07 | Explainable AI | SHAP and LIME images display correctly | Pass |
| T08 | Research conclusions | Research conclusions and limitations display correctly | Pass |

### 9.3 Testing Outcomes

All eight functional tests were reported as
successfully completed.

The dashboard loaded without application errors,
and interactive filtering updated the displayed
respondent statistics.

The CSV export functionality produced filtered
data, and the validated Random Forest predictions
responded to changes in the selected filters.

The held-out test performance metrics remained
unchanged during filtering because they represent
the independent model evaluation dataset.

The SHAP and LIME visualisations, research
conclusions, and limitations were displayed
successfully.

### 9.4 Testing Limitations

The completed tests focused on functional
behaviour within the development environment.

Additional testing is recommended for:

- Performance with multiple simultaneous users.
- Deployment on different operating systems.
- Accessibility and usability.
- Large-scale data processing.
- Compatibility with different browser versions.
- Independent verification of model predictions.

The testing results demonstrate functional
operation in the tested environment but do
not establish production readiness.


## 10. Research Limitations

### 10.1 Self-Reported Health Information

The project uses the Behavioral Risk Factor
Surveillance System (BRFSS) 2015 dataset.

Health information in this dataset was collected
through survey responses rather than direct
clinical examination.

Consequently, responses may be affected by
recall errors, misunderstanding of questions,
and reporting inaccuracies.

The diabetes classification target represents
self-reported diabetes status rather than
independently verified medical diagnoses.

### 10.2 Dataset Representativeness

The analysis uses BRFSS 2015 survey records
collected in the United States.

The findings may not generalise to populations
in other countries or different time periods.

Although the BRFSS dataset provides survey
weights, the dashboard's descriptive analyses
and machine learning evaluation are unweighted.

Therefore, the reported percentages should
not be interpreted as population-representative
prevalence estimates.

### 10.3 Missing Data and Preprocessing

Some selected health indicators contained
missing or invalid responses.

Missing predictor values were addressed
through imputation within the machine
learning preprocessing pipeline.

However, imputation introduces assumptions
and may not fully represent the original
distribution of missing observations.

Respondents with invalid or missing diabetes
target responses were excluded from the
binary classification dataset.

This exclusion may introduce selection bias.

### 10.4 Class Imbalance

The cleaned dataset contained:

- 57,256 diabetes-positive records.
- 372,104 diabetes-negative records.

This imbalance can affect classification
performance and the interpretation of
accuracy.

For this reason, precision, recall,
F1-score, and ROC-AUC were considered
alongside accuracy.

### 10.5 Model Performance Limitations

The validated Random Forest classifier
achieved a recall of 61.03% and a
precision of 34.19% on the held-out
test dataset.

Although the model identified approximately
61% of respondents reporting diabetes,
many positive predictions were incorrect.

The selected classification threshold
of 0.20 was chosen using validation
F1-score rather than clinical requirements.

The model has not undergone external
or clinical validation.

Therefore, it should not be used for
medical diagnosis, screening decisions,
or individual treatment recommendations.

### 10.6 Explainable AI Limitations

SHAP and LIME were used to investigate
the validated model's predictions.

The preliminary SHAP analysis used
100 sampled validation records.

LIME was used to explain one
individual prediction.

These limited explanations may not
represent the model's behaviour across
the entire dataset.

Furthermore, SHAP and LIME explain
statistical model behaviour rather
than causal relationships.

### 10.7 Limited Predictor Variables

The classification models used six
selected health indicators.

Other potentially relevant factors,
including additional demographic,
behavioural, and socioeconomic variables,
were not incorporated into the models.

Consequently, the model may not capture
all factors associated with self-reported
diabetes.

### 10.8 Generalisability and Future Validation

The project evaluated model performance
using a held-out portion of the same
BRFSS 2015 dataset.

Although this approach supports
internal evaluation, it does not
establish performance on independent
datasets or populations.

Future research should investigate
external validation, subgroup fairness,
survey-weighted analysis, and
additional datasets.

The dashboard is intended for
educational and exploratory public
health research purposes only.


## 11. Conclusions and Future Work

### 11.1 Project Summary

This project developed a Public Health Data Analytics
Dashboard for Risk Pattern Identification using the
Behavioral Risk Factor Surveillance System (BRFSS)
2015 dataset.

The project combined data preprocessing, exploratory
data analysis, machine learning classification,
interactive visualisation, and explainable
artificial intelligence.

The primary research focus was identifying patterns
associated with self-reported diabetes using
selected health indicators.

### 11.2 Achievement of Project Objectives

The project achieved its main implementation
objectives through the following activities:

- Analysed BRFSS 2015 health survey records.
- Examined missing values and prepared model features.
- Developed an interactive Streamlit dashboard.
- Implemented Logistic Regression and Random Forest.
- Compared models using validation data.
- Evaluated the selected model on held-out test data.
- Integrated preliminary SHAP and LIME explanations.
- Completed eight functional dashboard tests.

The resulting dashboard allows users to explore
health indicators and examine machine learning
predictions through interactive visualisations.

### 11.3 Machine Learning Findings

The Random Forest classifier was selected based
on validation F1-score.

The selected classification threshold was 0.20.

On the held-out test dataset containing 85,872
records, the model achieved:

- Accuracy: 79.14%
- Precision: 34.19%
- Recall: 61.03%
- F1-score: 0.4382
- ROC-AUC: 0.8102

The ROC-AUC result indicates useful discrimination
between the self-reported diabetes classes within
the evaluation dataset.

However, the relatively low precision demonstrates
that many positive classifications were incorrect.

These findings highlight the importance of
evaluating precision and recall alongside accuracy,
particularly when working with imbalanced data.

### 11.4 Public Health Analytics Findings

The exploratory dashboard provides visualisations
of self-reported diabetes patterns across age,
BMI, smoking status, general health, stroke history,
and heart attack history.

Preliminary SHAP analysis indicated that general
health status, BMI, and age group were influential
features in the selected model's predictions.

These results represent statistical associations
and model behaviour rather than evidence of
causal relationships.

### 11.5 Dashboard Contributions

The Streamlit dashboard provides a unified
interface for exploring health survey information
and machine learning results.

Its main contributions include:

- Interactive public health visualisations.
- Age group and smoking status filters.
- Filtered dataset statistics.
- CSV export functionality.
- Machine learning probability comparisons.
- Validated Random Forest classification results.
- Model performance and confusion matrix displays.
- SHAP and LIME explanation visualisations.
- Research findings and limitations.

These features support exploratory analysis
and improve the accessibility of the
project's analytical results.

### 11.6 Recommendations for Future Work

Several improvements are recommended for
future development.

**1. External Dataset Validation**

Evaluate the trained model using independent
datasets and more recent public health records
to assess generalisability.

**2. Survey-Weighted Analysis**

Incorporate BRFSS survey weights into
descriptive analysis to produce more
representative population estimates.

**3. Additional Predictors**

Investigate additional demographic,
behavioural, and socioeconomic variables
that may improve classification performance.

**4. Advanced Machine Learning Models**

Evaluate additional classification algorithms
and systematic hyperparameter optimisation
to investigate potential improvements.

**5. Model Fairness Evaluation**

Assess predictive performance across
demographic subgroups to identify
potential differences in model behaviour.

**6. Expanded Explainability**

Conduct SHAP and LIME analysis using
larger and more diverse samples to
better understand model behaviour.

**7. Dashboard Deployment and Usability**

Investigate cloud deployment, accessibility,
user experience, and application performance
under different usage conditions.

### 11.7 Final Conclusion

The project demonstrates how public health
survey data can be combined with interactive
visualisation and machine learning to support
exploratory risk pattern identification.

The developed dashboard successfully integrates
health analytics, model evaluation, and
preliminary explainable AI techniques.

Although the Random Forest model demonstrated
useful discrimination within the held-out
dataset, its limited precision, unweighted
analysis, and lack of external validation
restrict its practical application.

The system should therefore be regarded as
an educational and exploratory research tool
rather than a clinically validated
diabetes prediction system.

## 12. References

1. Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5–32. Available at: https://doi.org/10.1023/A:1010933404324

2. Centers for Disease Control and Prevention (CDC) (2017) *2015 BRFSS Survey Data and Documentation*. Available at: https://www.cdc.gov/brfss/annual_data/annual_2015.html (Accessed: 14 December 2026).

3. Centers for Disease Control and Prevention (CDC) (2026) *BRFSS Survey Data and Documentation*. Available at: https://www.cdc.gov/brfss/data_documentation/ (Accessed: 14 December 2026).

4. Fawcett, T. (2006) 'An introduction to ROC analysis', *Pattern Recognition Letters*, 27(8), pp. 861–874. Available at: https://doi.org/10.1016/j.patrec.2005.10.010

5. Little, R.J.A. and Rubin, D.B. (2002) *Statistical Analysis with Missing Data*. 2nd edn. Hoboken, NJ: John Wiley & Sons. Available at: https://doi.org/10.1002/9781119013563

6. Lundberg, S.M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', *Advances in Neural Information Processing Systems*, 30. Available at: https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

7. McKinney, W. (2010) 'Data structures for statistical computing in Python', *Proceedings of the 9th Python in Science Conference*, pp. 56–61. Available at: https://doi.org/10.25080/majora-92bf1922-00a

8. Pedregosa, F. et al. (2011) 'Scikit-learn: Machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830. Available at: https://jmlr.org/papers/v12/pedregosa11a.html

9. Ribeiro, M.T., Singh, S. and Guestrin, C. (2016) '"Why should I trust you?": Explaining the predictions of any classifier', *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 1135–1144. Available at: https://doi.org/10.1145/2939672.2939778

10. Streamlit (n.d.) *Streamlit Documentation*. Available at: https://docs.streamlit.io/ (Accessed: 14 December 2026).

11. Waskom, M.L. (2021) 'Seaborn: Statistical data visualization', *Journal of Open Source Software*, 6(60), article 3021. Available at: https://doi.org/10.21105/joss.03021

12. Wolpert, D.H. and Macready, W.G. (1997) 'No free lunch theorems for optimization', *IEEE Transactions on Evolutionary Computation*, 1(1), pp. 67–82. Available at: https://doi.org/10.1109/4235.585893
