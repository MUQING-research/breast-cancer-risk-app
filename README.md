# Breast Cancer Classification Dashboard

A [Shiny for Python](https://shiny.posit.co/py/) application for exploring classification using LASSO feature selection and logistic regression on the Wisconsin Diagnostic Breast Cancer dataset.

[Open the live application](https://medictio.shinyapps.io/breast-cancer-classifier/)

Access requires an account. Register with an email address, confirm it through the verification email, then sign in. Passwords are verified by Supabase Auth and are not stored by the app.


> [!WARNING]
> For research and education only. The model has not been externally validated and must not be used to diagnose patients or guide treatment.

| Individual prediction | Decision threshold |
|---|---|
| ![Individual prediction](docs/assets/breast_cancer_app.png) | ![Decision threshold analysis](docs/assets/breast_cancer_threshold.png) |

## Data and model

The [Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic) contains 569 samples and 30 measurements from digitized images of breast mass aspirates. The model uses a stratified 80/20 split (455 training and 114 test samples; seed 42). LASSO selects seven predictors, followed by a regularized logistic regression. Scaling is fitted within the training folds.

The dashboard supports individual and batch predictions, interactive threshold analysis, and train/test performance and calibration views. The dataset encodes malignant as 0 and benign as 1; the application reports malignancy probability as `1 - P(benign)`.

## Performance

The checked-in model bundle reports ROC AUC of 0.9952 (train) and 0.9950 (test), and Brier scores of 0.0186 (train) and 0.0281 (test). Training results are apparent performance; test results are from the held-out split.

The default classification threshold is `P(malignant) ≥ 0.5000`. For comparison, the Youden threshold of approximately 0.4921 is selected from training predictions and locked before test evaluation. Malignancy is the positive class. Train denotes the training set; Test denotes the held-out test set.

| Metric | Train (0.5) | Test (0.5) | Train (Youden) | Test (Youden) |
|---|---:|---:|---:|---:|
| Accuracy | 0.9846 | 0.9737 | 0.9868 | 0.9649 |
| Sensitivity | 0.9647 | 0.9762 | 0.9706 | 0.9762 |
| Specificity | 0.9965 | 0.9722 | 0.9965 | 0.9583 |
| Positive predictive value | 0.9939 | 0.9535 | 0.9940 | 0.9318 |
| Negative predictive value | 0.9793 | 0.9859 | 0.9827 | 0.9857 |
| F1 score | 0.9791 | 0.9647 | 0.9821 | 0.9535 |

At 0.5000, the test set contains 41 true positives, 70 true negatives, 2 false positives, and 1 false negative. Predictive values depend on disease prevalence.

These estimates come from one split of a benchmark dataset and do not establish performance or calibration in a clinical population. The operating threshold can be explored in the application and is not a clinically validated decision rule.

## Run locally

Use Python 3.13 and activate a virtual environment before installing dependencies:

```bash
git clone https://github.com/MUQING-research/breast-cancer-risk-app.git
cd breast-cancer-risk-app
python -m venv .venv
# Activate .venv, then:
python -m pip install -r 04_model_deployment/requirements.txt
shiny run --reload 04_model_deployment/app.py
```

The app loads the precomputed bundle in `04_model_deployment/`; it contains no raw patient feature matrices. To rebuild the model and run checks, install the training requirements and run:

```bash
python 01_data_cleaning/clean_dataset.py
python 03_model_training_and_evaluation/train_and_export_model_bundle.py
python -m unittest discover -s 03_model_training_and_evaluation -p "test_*.py" -v
```

For shinyapps.io deployment, configure `rsconnect` and run `python 04_model_deployment/deploy.py --check` followed by `python 04_model_deployment/deploy.py`.

## Batch prediction

Upload a CSV with these case-sensitive column names, using the original dataset's measurement definitions:

```csv
area error,worst texture,worst area,worst smoothness,worst concavity,worst concave points,worst symmetry
```

The downloaded file includes `P_malignant`, `P_benign`, and `Prediction`; additional input columns are preserved.

## Repository

- `01_data_cleaning/`: dataset preparation.
- `02_data_preprocessing/`: training-only preprocessing.
- `03_model_training_and_evaluation/`: model training and tests.
- `04_model_deployment/`: Shiny runtime, dependencies, and model bundle.

Optional visitor analytics can use `IPINFO_TOKEN`, `SUPABASE_URL`, and `SUPABASE_KEY`; without Supabase credentials, visit data remain process-local. Prediction inputs and uploaded CSV contents are not persisted. Hosted visitors should be informed when location lookup is enabled.

Data source: [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B), UCI Machine Learning Repository; distributed by `sklearn.datasets.load_breast_cancer`.
