# Credit Card Fraud Detection

Educational machine-learning project for ranking anonymized transactions for human review. No live payment integration, card numbers or automatic transaction blocking. Fraud scores are not calibrated probabilities.

## Setup
Use Python 3.11 or 3.12 in a virtual environment. From this project directory:

```bash
python -m pip install -r requirements.txt
```

## Real dataset
Download `creditcard.csv` from [ULB / Worldline Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/creditcard.csv`. The original dataset has 284,807 rows and 492 fraud cases, with Time, V1–V28 (anonymized features), Amount and Class (0 legitimate, 1 fraud). Do not publish the dataset without checking its terms. The real download was unavailable during project preparation; the included results are from synthetic data only.

```bash
python train.py
jupyter notebook
```
Open `credit_card_fraud.ipynb`, set `DEMO = False`, and Run All. The script and notebook use the same implementation; you need not train twice. Outputs appear in `outputs/real/`. The default illustrative costs are 25 units for a missed fraud and 1 for a false alarm. Change them with `python train.py --fn-cost 25 --fp-cost 1` or the notebook settings.

## Offline demonstration
```bash
python make_demo.py
python train.py --demo
python -m unittest discover -s tests -v
python predict.py --model outputs/demo/fraud_model.joblib --input data/demo_prediction_input.csv --output predictions.csv
```
The synthetic CSV deliberately contains 5 duplicates and 1 invalid transaction. It has no personal or financial information. Inference expects all 30 anonymized feature columns; any Class column is ignored. Only load trusted locally generated joblib files. The saved demo model is not a real fraud detector.

## Method
1. Validate numeric schema; remove nonfinite, invalid, conflicting and duplicate records. Keep legitimate extreme amounts instead of discarding potentially informative outliers.
2. Engineer log amount and cyclical elapsed-time features; Time is seconds since the first transaction, not actual clock time.
3. Stratified 60/20/20 training, validation, test split (seed 42).
4. Compare dummy prior, class-weighted logistic regression, SMOTE logistic regression and undersampled random forest with five-fold stratified CV. Scale and resample only inside each training fold; target minority/majority ratio 0.25 for both resampling approaches. Select by mean average precision. Dataset must contain at least 50 valid rows per class and less than 19% fraud.
5. Fit winning model on training data. Choose threshold by minimizing 25*FN + FP on validation scores. Never tune on test data.
6. Evaluate on untouched test data: accuracy, fraud precision/recall/F1, average precision (AP), trapezoidal PR-AUC, ROC-AUC and cost. AP and trapezoidal PR-AUC are distinct summaries.

## Recorded synthetic results
10,006 raw rows; 10,000 cleaned; 200 simulated frauds (2%). 6,000 train, 2,000 validation, 2,000 test. Selected model: undersampled random forest. Test ROC-AUC 0.9415; AP 0.4208; trapezoidal PR-AUC 0.4157. At the validation-selected threshold 0.3232, test recall is 77.5%, precision 12.45%, F1 0.2145, accuracy 88.65%. Test cost changes from 529 to 443 units versus threshold 0.5; always-legitimate cost is 1000. The lower accuracy reflects more alerts, including more false positives. No real-data performance claim is made.

![Precision-recall curve](outputs/demo/04_pr_curve.png)
![Confusion matrix](outputs/demo/06_confusion_matrix.png)
![Cost comparison](outputs/demo/07_cost_comparison.png)

## Outputs and tests
Seven PNG charts, metrics.json, cleaning_log.json, classification_report.csv, model_comparison.csv, validation_thresholds.csv, insights.txt, and saved model. Unit tests cover schema, invalid rows, feature engineering, threshold optimization, costs, samplers and inference.

## Limitations and deployment
Random stratified splits are useful for classroom evaluation but may overstate future-time results. Before any operational use, use time-ordered splits and independent data, investigate duplicate semantics, calibrate scores on independent data, evaluate actual fraud losses and review costs, monitor drift, and use human review. The demo prevalence differs from the original dataset. PCA features cannot be reconstructed from raw card details using this dataset alone. No live service is implemented.

## GitHub submission
Create an empty public repository named `credit-card-fraud-detection`, then run:
```bash
git init
git add .
git commit -m "Credit card fraud detection project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
git push -u origin main
```
Replace YOUR_USERNAME. Verify real results and update this README before submission. Do not commit private transaction data or credentials. Repository has not been created or pushed here.

## References
- [Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [Imbalanced-learn pipeline](https://imbalanced-learn.org/stable/references/generated/imblearn.pipeline.Pipeline.html)
- [SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)
- [Scikit-learn evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [GitHub basics](https://docs.github.com/en/get-started/start-your-journey/hello-world)
