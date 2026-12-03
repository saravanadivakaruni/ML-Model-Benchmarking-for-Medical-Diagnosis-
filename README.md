# ML Model Benchmarking for Medical Diagnosis

An exploratory machine learning project comparing supervised classification algorithms across biomedical and wearable-sensor datasets using Python, pandas, NumPy, and Scikit-learn.

The repository contains eight dataset-specific experiments across seven dataset families. It compares eight classifier implementations from seven algorithm families and evaluates their performance using classification reports, confusion matrices, and ROC/AUC analysis for binary-classification experiments.

> **Educational project only:** These experiments use public datasets and have not been clinically validated. They must not be used for medical diagnosis or treatment decisions.

## 1. Project Objectives

- Explore biomedical and wearable-sensor datasets.
- Prepare feature matrices and target labels for classification.
- Handle missing feature values in datasets that require imputation.
- Apply feature scaling to algorithms sensitive to feature magnitude.
- Train and compare supervised classification models.
- Evaluate predictions using classification metrics.
- Visualise ROC curves and AUC for binary-classification experiments.
- Improve reproducibility through fixed random seeds and documented data splits.

## 2. Experimental Scope

| Experiment | Dataset family | Experiment |
|---|---|---|
| 1 | Cervical Cancer Behaviour Risk | Cervical cancer behaviour-risk classification |
| 2 | Parkinson's Disease | Parkinson's status classification |
| 3 | SPECTF Heart | Heart diagnosis classification using the supplied train/test files |
| 4 | Breast Cancer Wisconsin (Diagnostic) | Breast cancer classification with missing-value imputation |
| 5 | Activity Recognition | d1p01M wearable-sensor activity recognition |
| 6 | Activity Recognition | d1p08F wearable-sensor activity recognition |
| 7 | Haberman's Survival | Survival-status classification |
| 8 | Mammographic Masses | Mammographic mass classification with missing-value imputation |

The two activity-recognition experiments use separate files from the same UCI wearable-sensor dataset family.

## 3. Algorithms

The experiments compare eight classifier implementations across seven algorithm families.

| Algorithm family | Scikit-learn estimator |
|---|---|
| Decision Tree | `DecisionTreeClassifier` |
| Random Forest | `RandomForestClassifier` |
| Naive Bayes | `GaussianNB` |
| Boosting | `AdaBoostClassifier` |
| Instance-based learning | `KNeighborsClassifier` |
| Support Vector Machines | `SVC` |
| Support Vector Machines | `LinearSVC` |
| Neural Networks | `MLPClassifier` |

## 4. Dataset Sources

The experiments use public datasets from the UCI Machine Learning Repository.

- [Activity Recognition with Healthy Older People Using a Batteryless Wearable Sensor](https://archive.ics.uci.edu/ml/datasets/Activity+recognition+with+healthy+older+people+using+a+batteryless+wearable+sensor)
- [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29)
- [Cervical Cancer Behaviour Risk](https://archive.ics.uci.edu/ml/datasets/Cervical+Cancer+Behavior+Risk)
- [Haberman's Survival](https://archive.ics.uci.edu/ml/datasets/Haberman%27s+Survival)
- [Mammographic Mass](https://archive.ics.uci.edu/ml/datasets/Mammographic+Mass)
- [Parkinson's Disease](https://archive.ics.uci.edu/ml/datasets/Parkinsons)
- [SPECTF Heart](https://archive.ics.uci.edu/ml/datasets/SPECTF+Heart)

## 5. Methodology

Each dataset has its own experiment script and notebook. Preprocessing is dataset-specific.

### Data preparation

- Load datasets with pandas and inspect columns, feature types, labels, and missing values.
- Use a reproducible 80:20 split for most experiments.
- Attempt stratification to preserve class proportions. Where stratification is not possible because of class counts, use a reproducible non-stratified split and print the reason.
- Retain the predefined training and testing files for SPECTF Heart.

### Preprocessing

- KNN imputation is used for the Breast Cancer Wisconsin and Mammographic Masses experiments.
- Imputers are fitted using training features only and then applied to the test features.
- Min-Max scaling is fitted using training features only and then applied to the test features.
- Target labels are not scaled.
- Tree-based models use prepared feature data without requiring the same scaling as distance- and margin-sensitive estimators.

### Model training and evaluation

The classifier implementations are trained on the training partition. Randomised estimators use fixed random states where supported. MLP is configured with an increased iteration limit. Warnings are left visible so convergence and preprocessing issues can be investigated.

Evaluation includes accuracy, precision, recall, F1-score, and confusion matrices. ROC curves and AUC are calculated for binary-classification experiments. Linear SVC uses its decision scores for ROC/AUC rather than a private probability-estimation method.

The two activity-recognition experiments are multiclass problems and are evaluated using classification reports and confusion matrices. Binary ROC/AUC is not used for those experiments.

## 6. Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | Correct and incorrect predictions by class |
| ROC curve | True-positive versus false-positive rates across thresholds |
| AUC | Ranking performance summarised across ROC thresholds |

For imbalanced datasets, class-specific precision, recall, and F1-score should be considered alongside accuracy.

## 7. Repository Structure

```text
ML-Model-Benchmarking-for-Medical-Diagnosis-/
│
├── Codes/
│   ├── Cervical Cancer Behavior Risk Data Set.ipynb
│   ├── Parkinsons.ipynb
│   ├── SPECTF Heart Data Set.ipynb
│   ├── breast-cancer-wisconsin.ipynb
│   ├── d1p01M.ipynb
│   ├── d1p08F.ipynb
│   ├── haberman.ipynb
│   ├── mammographic masses.ipynb
│   └── Python/
│       ├── Cervical Cancer Behavior Risk Data Set.py
│       ├── Parkinsons.py
│       ├── SPECTF Heart Data Set.py
│       ├── breast-cancer-wisconsin.py
│       ├── d1p01M.py
│       ├── d1p08F.py
│       ├── haberman.py
│       └── mammographic masses.py
│
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

Dataset CSV files are stored under `Codes/`.

## 8. Setup and Execution

### Prerequisites

- Python 3
- Jupyter Notebook
- pandas
- NumPy
- Scikit-learn
- Matplotlib

### Install

```bash
git clone https://github.com/saravanadivakaruni/ML-Model-Benchmarking-for-Medical-Diagnosis-.git
cd ML-Model-Benchmarking-for-Medical-Diagnosis-
python -m pip install -r requirements.txt
```

### Launch Jupyter

Run Jupyter from the `Codes` directory so the relative dataset paths resolve:

```bash
cd Codes
jupyter notebook
```

Open an experiment notebook and execute its cells in order.

### Run a Python script

Also from the `Codes` directory:

```bash
python "Python/Parkinsons.py"
```

Use the corresponding filename to run another experiment.

## 9. Results and Interpretation

Each experiment produces dataset-specific classification reports and visualisations.

Model performance depends on dataset size, feature distributions, missing values, class balance, and the train/test partition. No classifier is assumed to be the best across all datasets.

**Re-run status:** Preprocessing and evaluation code has been revised in this branch. Previous saved classification reports and plots are historical outputs and are not verified results from the corrected methodology. Re-execute each notebook before publishing refreshed metrics or claiming that one classifier performs best.

## 10. Limitations and Future Enhancements

### Current limitations

- Experiments use dataset-specific hold-out evaluations rather than a unified repeated cross-validation framework.
- Dataset sizes, class distributions, and feature spaces differ.
- Hyperparameter tuning is not comprehensive.
- Results are exploratory and have not been clinically validated.
- No production deployment or clinical decision-support functionality is provided.
- Dependency versions still need to be pinned after validation in a clean environment.

### Potential enhancements

- Add repeated stratified cross-validation where appropriate.
- Add systematic hyperparameter optimisation.
- Generate a consolidated comparison table from refreshed experiments.
- Add class-specific error analysis and threshold evaluation.
- Evaluate probability calibration where appropriate.
- Record tested dependency versions and execution environment details.
- Introduce a common experiment and evaluation framework across datasets.
- Explore explainability methods for model interpretation.

## 11. Author

**Saravana Divakaruni**

Python | Machine Learning | Data Analytics

[LinkedIn](https://www.linkedin.com/in/saravanadivakaruni/)

[GitHub](https://github.com/saravanadivakaruni)
