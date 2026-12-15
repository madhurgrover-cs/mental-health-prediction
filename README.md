# Mental Health Prediction

A machine learning project that predicts whether a student is at risk of depression from academic, lifestyle and family factors, plus a small Streamlit web app to try the model.

> **Disclaimer:** This project finds patterns in a survey dataset. It is **not** a medical or diagnostic tool. If you are struggling, please talk to someone you trust or a mental health professional (India: Tele-MANAS, 14416).

**Live app:** https://madhur-mental-health-prediction.streamlit.app/

---

## 1. Problem statement

Build a classification model that predicts an individual's mental health risk using factors such as age, gender, academic/work pressure, stress, sleep and lifestyle. Then analyse the data, find the most important factors, train and compare several models, and evaluate them.

## 2. Dataset

| | |
|---|---|
| Name | Student Depression Dataset (Kaggle) |
| Source | `kaggle.com/datasets/artemcheremuhin/student-depression-dataset` (copy of `adilshamim8/student-depression-dataset`) |
| Licence | CC0: Public Domain |
| Size | 27,901 rows × 18 columns |
| Target | `Depression` (1 = yes, 0 = no) |
| File | `dataset/student_depression_dataset.csv` |

**Why this dataset instead of the one provided?** The provided dataset only had a numeric `Mental_Health_Score`, so risk categories would have had to be invented. This dataset has a real yes/no target and covers the factors the problem statement asks for: age, gender, academic pressure, financial stress, sleep, diet, study hours and family history.

**Class balance:** 58.5% depression / 41.5% no depression. That is mildly imbalanced, so we report precision, recall, F1 and ROC-AUC, not just accuracy.

## 3. Project structure

```
mental-health-prediction/
├── dataset/
│   └── student_depression_dataset.csv
├── notebooks/
│   └── mental_health_prediction.ipynb   # full analysis
├── app.py                                # Streamlit app
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Workflow

1. **Load data**
2. **Data quality check:** 0 missing values and 0 duplicate rows. 3 rows have `?` in Financial Stress and 18 rows have "Others" as sleep duration.
3. **Cleaning:**
   - Removed those 21 bad rows.
   - Dropped `id`, `City` (52 values), `Degree` (28 values), and `Profession`, `Work Pressure` and `Job Satisfaction`. In those last three, more than 99.9% of rows have the same value, so they add no information.
   - 27,880 rows and 11 features remain.
4. **EDA:** class balance, plus the depression rate against academic pressure, financial stress, sleep and suicidal thoughts, and age.
5. **Preprocessing:** one-hot encoding (`pd.get_dummies`, `drop_first=True`), then a stratified 80/20 train/test split (`random_state=42`). Features are scaled with `StandardScaler` inside a pipeline for the models that need it.
6. **Model comparison:** 6 models, 5-fold cross-validation on the training set only.
7. **Final model:** trained on the training set and evaluated once on the held-out test set.
8. **Feature importance** from the model's coefficients.
9. **Check for leakage:** the model is retrained without the suicidal-thoughts feature.
10. **Prediction** for a new student, and the model is saved.

## 5. Model comparison (5-fold CV, training set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.8459** | 0.8564 | 0.8853 | **0.8706** | **0.9205** |
| XGBoost | 0.8455 | 0.8560 | 0.8851 | 0.8703 | 0.9187 |
| SVM (RBF) | 0.8444 | 0.8510 | 0.8901 | 0.8701 | 0.9107 |
| Random Forest | 0.8398 | 0.8520 | 0.8793 | 0.8654 | 0.9125 |
| KNN (k=15) | 0.8286 | 0.8292 | 0.8908 | 0.8589 | 0.8984 |
| Decision Tree (depth 6) | 0.8243 | 0.8383 | 0.8673 | 0.8525 | 0.8975 |

**Chosen model: Logistic Regression.** It has the highest F1 and ROC-AUC, although XGBoost and SVM are within 0.1% F1. Since performance is basically tied, we chose the simplest and most explainable model. Each feature gets a weight that shows whether it raises or lowers risk, and the model trains in about a second, which suits the web app.

## 6. Final results (held-out test set, 5,576 students)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| No depression | 0.83 | 0.80 | 0.82 |
| Depression | 0.86 | 0.89 | 0.87 |

- **Accuracy:** 0.85
- **ROC-AUC:** 0.924

**Confusion matrix:**

| | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 1848 | 463 |
| **Actual Yes** | 367 | 2898 |

Recall for the depression class is 0.89, so the model catches about 9 out of 10 at-risk students. This matters more than precision for a screening-style task.

## 7. Most important factors

From the Logistic Regression coefficients (on scaled features):

- **Increase risk:** suicidal thoughts (yes), academic pressure, financial stress, unhealthy diet, long work/study hours, sleeping less than 5 hours, family history of mental illness.
- **Decrease risk:** higher age, higher study satisfaction, sleeping more than 8 hours.
- **Almost no effect:** gender.

These are associations in this dataset, not proof of cause.

**Leakage check:** the suicidal-thoughts question is closely related to depression. Without it, the model still reaches **F1 = 0.83** (vs 0.87 with it), so the model is not relying on that one feature alone.

## 8. How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The notebook (`notebooks/mental_health_prediction.ipynb`) was built on Kaggle. To run it elsewhere, change the file path in cell 1 to `dataset/student_depression_dataset.csv`.

The app retrains the same Logistic Regression pipeline from the CSV when it starts (cached, about 1 second). This avoids scikit-learn version mismatches between Kaggle and Streamlit Cloud.

## 9. Limitations

- **The labels are self-reported or of uncertain origin, not clinical diagnoses.** The dataset's documentation does not explain how the `Depression` label was produced, so the model predicts that label, not a medical condition.
- **Students only, mostly from Indian cities.** The model may not generalise to other populations or countries.
- **Survey data:** answers such as pressure and satisfaction are subjective 1–5 ratings.
- **Correlation, not causation:** feature weights show associations only.
- **Mild class imbalance** (58/42). We handled this with a stratified split and F1/recall-focused metrics, but did not resample.
- **Basic hyperparameters only.** The top models were already tied, so heavy tuning was out of scope.

## 10. Tools

Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn, Kaggle Notebooks, Streamlit.
