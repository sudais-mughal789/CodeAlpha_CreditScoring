# CodeAlpha_CreditScoring

Credit scoring model that predicts whether a borrower will face serious financial distress (90+ days past due) within two years. Built as Task 1 of the CodeAlpha Machine Learning internship.

## Objective

Predict an individual's creditworthiness from past financial data using classification algorithms, and evaluate the models with Precision, Recall, F1-score and ROC-AUC.

## Dataset

"Give Me Some Credit" (training part of the Kaggle competition), loaded through OpenML.

- 150,000 borrowers, 10 features, 1 target
- Features include: income, debt ratio, credit line utilization, age, number of loans, number of dependents, and counts of 30-59, 60-89 and 90+ days late payments
- Target (SeriousDlqin2yrs): 1 = risky (10,026 borrowers, 6.68%), 0 = safe (139,974 borrowers)

## Approach

1. **Data exploration**: found impossible values (age 0, late-payment counts of 96/98 which are special codes, debt ratios in the hundreds of thousands).
2. **Cleaning**: ages under 18 and late-payment counts of 90 or more were set to missing. Missing values (MonthlyIncome: 29,731; NumberOfDependents: 3,924) were filled with the training-set median.
3. **Feature engineering**:
   - `IncomeMissing`: whether income was missing
   - `TotalLate`: total late payments across all three buckets
   - `EverLate`: whether the borrower was ever late
   - `IncomePerPerson`: monthly income divided by (dependents + 1)
4. **Outliers**: RevolvingUtilization, DebtRatio, MonthlyIncome and IncomePerPerson were capped at the 99th percentile of the training set.
5. **Split and scaling**: 80/20 stratified split, then StandardScaler fitted on the training set only.
6. **Models**: Logistic Regression, Decision Tree and Random Forest, all with balanced class weights.
7. **Evaluation**: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix and ROC curve.

## Why accuracy is not enough

Only 6.68% of borrowers are risky, so a useless model that labels everyone "safe" already reaches 93.3% accuracy. The models were therefore judged mainly on Recall, F1 and ROC-AUC.

## Results (test set: 30,000 borrowers, 2,005 risky)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.798 | 0.215 | 0.762 | 0.335 | 0.862 |
| Decision Tree | 0.755 | 0.189 | 0.805 | 0.306 | 0.856 |
| Random Forest | 0.825 | 0.240 | 0.746 | 0.363 | 0.867 |

**Selected model: Random Forest.** It has the best ROC-AUC (0.867), F1 and precision, while its recall is close to the other two.

Confusion matrix for the Random Forest:

| | Predicted: Safe | Predicted: Risky |
|---|---|---|
| Actual: Safe | 23,248 (TN) | 4,747 (FP) |
| Actual: Risky | 510 (FN) | 1,495 (TP) |

The model catches about 75% of risky borrowers (1,495 of 2,005). The cost is a low precision of 24%: many safe borrowers are flagged as risky.

## Key findings

- The most important features are credit line utilization, `TotalLate` and `EverLate`, followed by the number of 90+ day late payments and age.
- Two of the three top features (`TotalLate`, `EverLate`) were created during feature engineering. They are closely related to each other, so their importance is shared between them.

## Limitations

- Precision is low. A real lender would choose the decision threshold based on the cost of a missed defaulter versus a rejected good customer.
- Random Forest settings were fixed by hand and not tuned, and results come from a single train/test split.
- Learning project only. It must not be used for real lending decisions.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib. Built in Google Colab.

## How to run

1. Open the notebook in Google Colab or Jupyter.
2. Run all cells. The dataset is loaded directly from OpenML (`fetch_openml(data_id=45577)`), so no manual download is needed.
