# ML Model Benchmarking for Medical Diagnosis

An exploratory machine-learning project comparing supervised classifiers across biomedical and wearable-sensor datasets using Python, pandas, NumPy, and Scikit-learn.

The repository contains eight dataset-specific experiments across seven dataset families. It compares eight classifier implementations from seven algorithm families and evaluates their performance using classification reports, confusion matrices, and ROC/AUC analysis for binary-classification experiments.

> **Educational project only:** These experiments use public datasets and have not been clinically validated. They must not be used for medical diagnosis, treatment, or clinical decision-making.

---

## 1. Project Objectives

- Explore biomedical and wearable-sensor datasets.
- Prepare feature matrices and target labels for classification.
- Handle missing feature values in datasets that require imputation.
- Apply feature scaling to algorithms sensitive to feature magnitude.
- Train and compare supervised classification models.
- Evaluate predictions using standard classification metrics.
- Visualise ROC curves and AUC for binary-classification experiments.
- Improve repeatability through fixed random seeds and documented train/test splits.

## 2. Experimental Scope

| Experiment | Dataset family | Experiment |
|---|---|---|
| 1 | Cervical Cancer Behaviour Risk | Cervical cancer behaviour-risk classification |
| 2 | Parkinson's Disease | Parkinson's status classification |
| 3 | SPECTF Heart | Heart diagnosis classification using supplied train/test files |
| 4 | Breast Cancer Wisconsin (Original) | Breast cancer classification with missing-value imputation |
| 5 | Activity Recognition | d1p01M wearable-sensor activity recognition |
| 6 | Activity Recognition | d1p08F wearable-sensor activity recognition |
| 7 | Haberman's Survival | Survival-status classification |
| 8 | Mammographic Masses | Mammographic mass classification with missing-value imputation |

The two activity-recognition experiments use separate files from the same UCI wearable-sensor dataset family. An additional obesity dataset CSV is retained under `Codes/` as an unused legacy resource; it is not part of the eight experiments documented here and is not consumed by the current notebooks or scripts.

## 3. Algorithms

The experiments compare eight classifier implementations across seven algorithm families.

| Algorithm family | Scikit-learn estimator |
|---|---|
| Decision Tree | DecisionTreeClassifier |
| Random Forest | RandomForestClassifier |
| Naive Bayes | GaussianNB |
| Boosting | AdaBoostClassifier |
| Instance-based learning | KNeighborsClassifier |
| Support Vector Machines | SVC |
| Support Vector Machines | LinearSVC |
| Neural Networks | MLPClassifier |

The two Support Vector Machine implementations are evaluated separately.

## 4. Dataset Sources

The experiments use public datasets from the UCI Machine Learning Repository.

- [Activity Recognition with Healthy Older People Using a Batteryless Wearable Sensor](https://archive.ics.uci.edu/ml/datasets/Activity+recognition+with+healthy+older+people+using+a+batteryless+wearable+sensor)
- [Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Original%29)
- [Cervical Cancer Behaviour Risk](https://archive.ics.uci.edu/ml/datasets/Cervical+Cancer+Behavior+Risk)
- [Haberman's Survival](https://archive.ics.uci.edu/ml/datasets/Haberman%27s+Survival)
- [Mammographic Mass](https://archive.ics.uci.edu/ml/datasets/Mammographic+Mass)
- [Parkinson's Disease](https://archive.ics.uci.edu/ml/datasets/Parkinsons)
- [SPECTF Heart](https://archive.ics.uci.edu/ml/datasets/SPECTF+Heart)

## 5. Methodology

Each dataset has its own experiment script and notebook. Preprocessing is dataset-specific rather than assumed to be identical for every dataset.

### 5.1 Data loading and exploration

- Load each dataset using pandas.
- Inspect columns, feature types, target labels, and missing values.
- Exclude non-predictive identifiers from model features where appropriate.

### 5.2 Train/test separation

- Most experiments use a reproducible 80:20 hold-out split.
- Stratification is attempted to preserve class proportions.
- If stratification is not possible because of class counts, the script falls back to a reproducible non-stratified split and prints the reason.
- SPECTF Heart uses its supplied training and testing files rather than creating a new random split.

### 5.3 Preprocessing

- KNN imputation is applied to Breast Cancer Wisconsin and Mammographic Masses.
- Imputers are fitted using training features only; the fitted imputer is then applied to the test features.
- Min-Max scaling is fitted on training features only and applied to the corresponding test features.
- Target labels are not scaled.
- Tree-based models use the prepared feature matrices without requiring the same scaling applied to distance- and margin-sensitive estimators.

### 5.4 Model training

Randomised estimators use a fixed random state where supported. The MLP estimator uses an increased iteration limit. Warnings remain visible so convergence or data issues are not silently hidden.

### 5.5 Evaluation

Classification results are evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

ROC curves and AUC are calculated for binary-classification experiments. LinearSVC uses its decision scores for ROC/AUC rather than a private probability-estimation method.

The two activity-recognition experiments are multiclass classification experiments and are evaluated using classification reports and confusion matrices. Binary ROC/AUC is not used for those experiments.

## 6. Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | Counts of correct and incorrect predictions by class |
| ROC curve | Relationship between true-positive and false-positive rates |
| AUC | Ranking performance summarised across ROC thresholds |

For imbalanced datasets, class-specific precision, recall, and F1-score should be considered alongside accuracy.

## 7. Repository Structure

- Codes: experiment notebooks and dataset CSV files.
- Codes/Python: matching Python scripts for the eight experiments.
- requirements.txt: core Python dependencies.
- .gitignore: local environment and generated-file exclusions.
- README.md: project overview, methodology, and execution instructions.

## 8. Setup and Execution

### Prerequisites

- Python 3
- Jupyter Notebook
- pandas
- NumPy
- Scikit-learn
- Matplotlib

### Step 1: Clone the repository

    git clone https://github.com/saravanadivakaruni/ML-Model-Benchmarking-for-Medical-Diagnosis-.git
    cd ML-Model-Benchmarking-for-Medical-Diagnosis-

### Step 2: Install dependencies

    python -m pip install -r requirements.txt

### Step 3: Validate and execute all eight notebooks

Run the static project checks from the repository root:

```bash
python scripts/validate_project.py
```

Execute every notebook from the repository root, with captured outputs and executed copies written under `results/`:

```bash
python scripts/run_notebooks.py
```

The notebook runner executes the notebooks in `Codes/` so their relative dataset paths resolve. The GitHub Actions workflow runs both the static checks and all eight notebooks, then uploads the executed notebooks and captured text outputs as the `executed-ml-notebooks` workflow artifact. Review warnings and the captured outputs before publishing a consolidated model comparison.

### Step 4: Launch Jupyter from the Codes directory

    cd Codes
    jupyter notebook

Open the required experiment notebook and execute its cells in order.

### Run a Python script

Run scripts from the Codes directory so the relative dataset paths resolve. For example:

    python "Python/Parkinsons.py"

Use the corresponding filename to run another experiment.

## 9. Results and Interpretation

All eight notebooks were executed successfully in GitHub Actions on 3 December 2026 using Python 3.11 and the dependencies in `requirements.txt`. The results below are taken from that completed run. They represent one dataset-specific hold-out evaluation per experiment, not cross-validation or clinical validation.

### 9.1 Best observed hold-out accuracy by experiment

| Experiment | Best observed accuracy | Model(s) | Weighted F1-score |
|---|---:|---|---:|
| Cervical Cancer Behaviour Risk | 93% | Random Forest, SVC, LinearSVC, MLP | 0.94 |
| Parkinson's Disease | 95% | AdaBoost, KNN | 0.95 |
| SPECTF Heart | 77% | Gaussian Naive Bayes | 0.77 |
| Breast Cancer Wisconsin | 99% | Random Forest | 0.99 |
| Activity Recognition d1p01M | 100% | Decision Tree | 1.00 |
| Activity Recognition d1p08F | 100% | Random Forest, AdaBoost | 1.00 |
| Haberman's Survival | 74% | Gaussian Naive Bayes | 0.65 |
| Mammographic Masses | 80% | AdaBoost, MLP | 0.80 |

Accuracy across the evaluated model/dataset combinations ranged from 49% to 100%. The highest observed accuracy is not evidence of generalisation: the d1p01M test partition contains 80 records, including a class with a single observation. The d1p08F test partition contains only 19 records, with classes of 1, 15, 1 and 2 records. Cervical Cancer Behaviour Risk has 15 test records. Some classifiers did not identify that rare class, which is reflected in class-level reports and macro averages.

### 9.2 Interpretation

- No single classifier was best across all eight experiments. The strongest observed model differed by dataset.
- Random Forest achieved the top accuracy on Breast Cancer Wisconsin and d1p08F, but not on SPECTF Heart, Haberman's Survival, or Mammographic Masses.
- Gaussian Naive Bayes achieved the top accuracy on SPECTF Heart and Haberman's Survival.
- Accuracy should be interpreted together with weighted and macro precision, recall, and F1-score, confusion matrices, class support, and the dataset's class distribution.
- The two wearable-sensor experiments are multiclass classification tasks; they are evaluated using classification reports and confusion matrices rather than binary ROC/AUC.

These are observed results from the corrected, fixed-seed hold-out experiments. They are not estimates of clinical performance and should not be used for diagnosis or treatment decisions. A more robust comparison would use repeated stratified cross-validation, class-specific error analysis, and a documented hyperparameter-tuning protocol.

### 9.3 Execution evidence

The GitHub Actions workflow named **Validate and execute ML experiments** completed successfully for commit `ce54a3f2e35e690a45d7261af5e2b03a66851bbf`. All eight notebook execution steps completed, and the workflow uploaded the executed notebooks and captured outputs as the `executed-ml-notebooks` artifact. The static validator also passed before notebook execution.


## 10. Limitations and Future Enhancements

### Current limitations

- Experiments use dataset-specific hold-out evaluations rather than a unified repeated cross-validation framework.
- Dataset sizes, class distributions, and feature spaces differ.
- Hyperparameter tuning is not comprehensive.
- Results are exploratory and have not been clinically validated.
- No production deployment or clinical decision-support functionality is provided.
- Dependency versions should be pinned after validating the project in a clean environment.

### Potential enhancements

- Add repeated stratified cross-validation where appropriate.
- Add systematic hyperparameter optimisation.
- Build a consolidated results table from freshly executed experiments.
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
