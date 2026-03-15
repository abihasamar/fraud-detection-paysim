# Fraud Detection on Synthetic Financial Dataset (PaySim)
An end-to-end machine learning pipeline for detecting fraudulent financial transactions, built on the PaySim synthetic dataset. This project covers the full data science workflow — from exploratory analysis to model evaluation — with honest documentation of both findings and limitations.
## Project Overview
PaySim simulates mobile money transactions based on real transaction logs from an African financial institution. The goal is to classify transactions as fraudulent or legitimate using supervised machine learning.
**Dataset:** [PaySim Synthetic Financial Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)  
**Records:** 6.3 million transactions  
**Fraud rate:** 0.13% (severely imbalanced)  
**Tools:** Python, XGBoost, Scikit-learn, Pandas, Seaborn, Kaggle GPU (Tesla T4)
## What I Did & Why
### 1. Exploratory Data Analysis (EDA)
Before touching any model, I explored the data visually to understand patterns and guide feature engineering decisions.
**Key findings:**
- Fraud exists **only** in `CASH_OUT` and `TRANSFER` transaction types — PAYMENT, CASH_IN, and DEBIT have zero fraud cases
- `TRANSFER` has a 0.77% fraud rate vs CASH_OUT's 0.18% — 4x riskier per transaction
- Fraud transactions drain origin accounts to **near-zero balance** while starting with higher balances (fraudsters target accounts with money)
- Fraud amounts are capped at ~2M while legitimate transactions reach 92M
- Fraud frequency increases proportionally after step 400 (day 17 of 31)
### 2. Feature Engineering
Using EDA insights, I engineered features that capture accounting inconsistencies:
# Balance error features — detect when money movement doesn't add up
df['errorBalanceOrig'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']
df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']
# Large transaction flag — all fraud is below 2M in this dataset
df['isLargeTransaction'] = (df['amount'] > 2000000).astype(int)
```
**Dropped columns:**
- `nameOrig`, `nameDest` — high cardinality, no repeating fraud patterns in origin accounts; destination repeat pattern (44 accounts appearing exactly twice) was a simulator artifact
- `isFlaggedFraud` — rule-based simulator flag, would cause data leakage

**Filtered dataset** to CASH_OUT and TRANSFER only, reducing from 6.3M to 2.77M rows while retaining all 8,213 fraud cases.

### 3. Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```
Used `stratify=y` to maintain fraud ratio across both splits. Split performed **before** any imbalance handling to prevent data leakage.

### 4. Handling Class Imbalance
Rather than oversampling (SMOTE), used XGBoost's built-in `scale_pos_weight` parameter:

```python
scale_pos_weight = 2,762,196 / 8,213 = 336
```

This tells the model that missing a fraud case is 336x more costly than a false alarm, forcing it to prioritize fraud detection without generating synthetic samples.

### 5. Model Training
Used XGBoost with GPU acceleration on Kaggle (Tesla T4) — trained 2.2M rows in **3 seconds**.

```python
model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=336,
    tree_method='hist',
    device='cuda'
)
```

---

## Results

| Metric | Score |
|--------|-------|
| Fraud Precision | 0.87 |
| Fraud Recall | 1.00 |
| Fraud F1 | 0.93 |
| AUC-ROC | 0.9987 |
| AUPRC | 0.9941 |

**Confusion Matrix:**
```
                Predicted Legit    Predicted Fraud
Actual Legit        552,191              248
Actual Fraud              5            1,638
```

- Caught **1,638 out of 1,643** fraud cases (missed only 5)
- Only **248 false alarms** out of 552,439 legitimate transactions

### Feature Importance
| Feature | Importance |
|---------|------------|
| errorBalanceOrig | 0.683 |
| newbalanceOrig | 0.164 |
| oldbalanceOrg | 0.043 |
| isLargeTransaction | 0.042 |
| amount | 0.023 |

`errorBalanceOrig` alone drives 68% of decisions — confirming that accounting inconsistencies are the strongest fraud signal.

---

## Honest Limitations

These results look exceptional, and that requires an honest explanation:

**1. PaySim is synthetic and too clean**
PaySim was designed as a practice dataset with consistent, learnable fraud patterns. Real fraud is far more complex, adaptive, and unpredictable. These results do not reflect what you would expect on real banking data.

**2. errorBalanceOrig is a simulator artifact**
In PaySim, fraudulent transactions have a known bug where account balances are not updated correctly, making `errorBalanceOrig = 0` a near-perfect fraud tag for 99.3% of fraud cases. In real banking systems, balances always update correctly, so this feature would not exist in production.

**3. The dataset is not a real benchmark**
Anyone who applies a proper ML pipeline to PaySim gets similar results. The high AUC reflects the dataset's simplicity, not exceptional modeling.

## What I Actually Learned
- Building a complete end-to-end ML pipeline on a large dataset (6.3M rows)
- Why accuracy is a meaningless metric for imbalanced classification
- The difference between AUC-ROC and AUPRC, and why AUPRC is more honest for imbalanced data
- How `scale_pos_weight` handles class imbalance without synthetic oversampling
- Feature engineering driven by domain understanding rather than blind trial and error
- How to critically evaluate results and identify when performance is too good to be real
- GPU-accelerated training with XGBoost on Kaggle

