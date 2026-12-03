# ML Model Benchmarking for Medical Diagnosis

An exploratory machine learning project comparing supervised classification algorithms across biomedical and wearable-sensor datasets using Python, pandas, NumPy, and Scikit-learn.

The repository contains eight dataset-specific experiments across seven dataset families. Each experiment trains multiple classifiers and compares their results using classification reports, confusion matrices, and ROC/AUC analysis where binary classification applies.

> **Important:** This is an educational portfolio project based on public datasets. The experiments are not clinical studies, the models have not been clinically validated, and none of the models should be used for diagnosis or treatment decisions.

---

## 1. Project objectives

- Explore public biomedical and wearable-sensor datasets.
- Prepare feature matrices and target variables for classification.
- Handle missing feature values in experiments that require imputation.
- Apply feature scaling where required by distance-based and margin-based algorithms.
- Compare several supervised classification approaches.
- Evaluate class-specific performance as well as overall accuracy.
- Visualise confusion matrices and ROC curves for binary-classification experiments.
- Improve repeatability through fixed random states and leakage-safe preprocessing.

## 2. Experimental scope

The repository contains eight dataset-specific experiments across seven dataset families. The two activity-recognition experiments use separate files from the same wearable-sensor dataset collection.

| Experiment | Dataset |
|---|---|
| 1 | Cervical Cancer Behaviour Risk |
| 2 | Parkinson's |
| 3 | SPECTF Heart |
| 4 | Breast Cancer Wisconsin (Diagnostic) |
| 5 | Activity Recognition — d1p01M |
| 6 | Activity Recognition — d1p08F |
| 7 | Haberman's Survival |
| 8 | Mammographic Masses |

## 3. Algorithms

The experiments compare these eight classifier implementations:

| Algorithm | Scikit-learn estimator |
|---|---|
| Decision Tree | `DecisionTreeClassifier` |
| Random Forest | `RandomForestClassifier` |
| Gaussian Naive Bayes | `GaussianNB` |
| AdaBoost | `AdaBoostClassifier` |
| K-Nearest Neighbors | `KNeighborsClassifier` |
| Support Vector Classifier | `SVC` |
| Linear Support Vector Classifier | `LinearSVC` |
| Multi-Layer Perceptron | `MLPClassifier` |

## 4. Dataset sources

The experiments use public datasets from the UCI Machine Learning Repository:

- [Activity Recognition with Healthy Older People Using a Batteryless Wearable Sensor](https://archive.ics.uci.edu/ml/datasets/Activity+recognition+with+healthy+older+people+using+a+batteryless+wearable+sensor)
- [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29)
- [Cervical Cancer Behaviour Risk](https://archive.ics.uci.edu/ml/datasets/Cervical+Cancer+Behavior+Risk)
- [Haberman's Survival](https://archive.ics.uci.edu/ml/datasets/Haberman%27s+Survival)
- [Mammographic Masses](https://archive.ics.uci.edu/ml/datasets/Mammographic+Mass)
- [Parkinson's](https://archive.ics.uci.edu/ml/datasets/Parkinsons)
- [SPECTF Heart](https://archive.ics.uci.edu/ml/datasets/SPECTF+Heart)

## 5. Methodology

Each dataset has its own feature selection and classification workflow. The core process is:

1. Load the dataset and inspect its columns, data types, and missing values.
2. Define the feature matrix and target variable.
3. Create a reproducible 80:20 train/test split where a separate predefined test file is not supplied.
4. Use stratification when class counts permit; fall back to a reproducible non-stratified split when a class is too small for stratification.
5. Fit imputers and feature scalers on training data only.
6. Apply the fitted preprocessing objects to the test data using `transform`.
7. Train the selected classifiers using the training partition.
8. Evaluate the trained models on the held-out test partition.

The SPECTF Heart experiment uses the supplied training and testing files rather than creating a new random split.

### Preprocessing principles

- Missing feature values are handled in experiments that require imputation.
- Imputation parameters are learned from training data only.
- Min-Max scaling is fitted on the training features only.
- The same fitted scaler is applied to test features.
- Target labels are not scaled.
- Stochastic estimators use fixed random states where supported.
- Warnings are not globally suppressed, so convergence and preprocessing warnings remain visible for investigation.

## 6. Evaluation metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | Counts of correct and incorrect predictions by class |
| ROC curve | Relationship between true-positive and false-positive rates across thresholds |
| AUC | Summarises ranking performance across thresholds |

Precision, recall, and F1-score should be reviewed by class, particularly when a dataset has unequal class frequencies. Accuracy alone can hide poor performance on a minority class.

ROC/AUC plots are included for the binary-classification experiments. The two activity-recognition experiments are multiclass experiments and should be assessed using class-specific metrics and confusion matrices rather than the binary ROC block.

For LinearSVC, the ROC calculation uses `decision_function` scores rather than a private probability-estimation method.

## 7. Repository structure

```text
ML-Model-Benchmarking-for-Medical-Diagnosis-/
├── Codes/
│   ├── Cervical Cancer Behavior Risk Data Set.ipynb
│   ├── Parkinsons.ipynb
│   ├── SPECTF Heart Data Set.ipynb
│   ├── breast-cancer-wisconsin.ipynb
│   ├── d1p01M.ipynb
│   ├── d1p08F.ipynb
│   ├── haberman.ipynb
│   ├── mammographic masses.ipynb
│   ├── Python/
│   │   ├── Cervical Cancer Behavior Risk Data Set.py
│   │   ├── Parkinsons.py
│   │   ├── SPECTF Heart Data Set.py
│   │   ├── breast-cancer-wisconsin.py
│   │   ├── d1p01M.py
│   │   ├── d1p08F.py
│   │   ├── haberman.py
│   │   └── mammographic masses.py
│   └── Dataset CSV files
├── requirements.txt
├── README.md
└── LICENSE
```

## 8. Setup and execution

### Prerequisites

- Python 3
- Jupyter Notebook or JupyterLab
- The dataset CSV files included in the `Codes/` directory

### Step 1: Clone the repository

```bash
git clone https://github.com/saravanadivakaruni/ML-Model-Benchmarking-for-Medical-Diagnosis-.git
cd ML-Model-Benchmarking-for-Medical-Diagnosis-
```

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Launch Jupyter from the Codes directory

```bash
cd Codes
jupyter notebook
```

Open the relevant experiment notebook and execute its cells in order.

### Run a Python script

Run scripts from the `Codes/` directory so that their relative dataset paths resolve correctly. For example:

```bash
python "Python/Parkinsons.py"
```

Use the corresponding script name for the other experiments.

## 9. Results and interpretation

The original saved notebook outputs were generated during earlier exploratory runs. They should not be treated as performance results from the corrected preprocessing workflow.

After running the corrected notebooks, refresh the classification reports, confusion matrices, and ROC/AUC plots. A consolidated comparison table should be added only after all experiments have been rerun successfully.

Model performance is dataset-dependent. It can vary with sample size, feature distributions, missingness, class balance, and the composition of the training and test partitions. Results from one hold-out split do not establish generalisation to new populations.

## 10. Limitations and future enhancements

Current limitations:

- The experiments use dataset-specific hold-out evaluations rather than a common repeated cross-validation framework.
- Dataset sizes, class distributions, and feature sets differ.
- Hyperparameter tuning is not comprehensive.
- Some datasets are small, so a single train/test split can produce unstable class-specific estimates.
- The project is exploratory and does not include clinical validation or deployment.

Potential future enhancements:

- Introduce repeated stratified cross-validation where suitable.
- Add systematic hyperparameter tuning.
- Create a consolidated experiment-results table from fresh runs.
- Add class-wise error analysis and calibration assessment.
- Record tested package versions and experiment parameters.
- Add model explainability and dataset-shift analysis.

## 11. Author

**Saravana Divakaruni**

Python | Machine Learning | Data Analytics

[LinkedIn](https://www.linkedin.com/in/saravanadivakaruni/)

[GitHub](https://github.com/saravanadivakaruni)
