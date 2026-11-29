# LoanWise-AI Data Directory

## Dataset 1: Primary Dataset (Mandatory – Assigned Kaggle Dataset)

- **Dataset Name:** Loan Prediction Problem Dataset
- **Kaggle Publisher:** `altruistdelhite04`
- **Kaggle Dataset Identifier:** `altruistdelhite04/loan-prediction-problem-dataset`
- **Dataset Version:** `1`
- **KaggleHub Download Path:** `C:\Users\prava\.cache\kagglehub\datasets\altruistdelhite04\loan-prediction-problem-dataset\versions\1`
- **Storage Policy:** Original CSV files are preserved unmodified in `data/raw/dataset_1/`. This dataset must remain separate throughout the project, and the test split must never be used for training or model selection.

### Stored Files

| Split | Path | Size (Bytes) | Dimensions (Rows × Columns) | Duplicate Rows |
|---|---|---:|---:|---:|
| Training | `data/raw/dataset_1/train_u6lujuX_CVtuZ9i.csv` | 38,013 | 614 × 13 | 0 |
| Testing | `data/raw/dataset_1/test_Y3wMUE5_7gLdaTN.csv` | 21,957 | 367 × 12 | 0 |

### Validation Summary

- **Both CSV files exist:** Confirmed (`train_u6lujuX_CVtuZ9i.csv` and `test_Y3wMUE5_7gLdaTN.csv`).
- **Training columns (13):** `Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, `Loan_Status`
- **Testing columns (12):** `Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`
- **Target column absent in test split:** Confirmed (`Loan_Status` is not present in `test_Y3wMUE5_7gLdaTN.csv`).
- **Target distribution (`Loan_Status` in training split):**
  - `Y` (Approved): 422 rows (`68.73%`)
  - `N` (Rejected): 192 rows (`31.27%`)
- **Differences from expected schema:** None in filenames, row/column counts, column names, or target presence. Note on parsed types: `Dependents` is string-typed because it contains `'3+'`, `CoapplicantIncome` is `float64` (unlike integer `ApplicantIncome`), and `Credit_History` is `float64` (`1.0`/`0.0`) due to `NaN` missing values.

### Data Dictionary

| Column | Role | Observed Type (Train) | Train Missing | Test Missing | Unique Values (Train) | Allowed / Observed Values & Description |
|---|---|---|---:|---:|---:|---|
| `Loan_ID` | Identifier (exclude from training) | `str` | 0 | 0 | 614 | Unique loan application ID (e.g., `LP001002`) |
| `Gender` | Feature (Categorical) | `str` | 13 | 11 | 2 | Applicant gender: `Male`, `Female` |
| `Married` | Feature (Categorical) | `str` | 3 | 0 | 2 | Marital status: `Yes`, `No` |
| `Dependents` | Feature (Categorical/Ordinal) | `str` | 15 | 10 | 4 | Number of dependents: `0`, `1`, `2`, `3+` |
| `Education` | Feature (Categorical) | `str` | 0 | 0 | 2 | Education level: `Graduate`, `Not Graduate` |
| `Self_Employed` | Feature (Categorical) | `str` | 32 | 23 | 2 | Self-employment status: `Yes`, `No` |
| `ApplicantIncome` | Feature (Numeric) | `int64` | 0 | 0 | 505 | Primary applicant monthly income |
| `CoapplicantIncome` | Feature (Numeric) | `float64` | 0 | 0 | 287 | Co-applicant monthly income |
| `LoanAmount` | Feature (Numeric) | `float64` | 22 | 5 | 203 | Requested loan amount (in thousands) |
| `Loan_Amount_Term` | Feature (Numeric) | `float64` | 14 | 6 | 10 | Loan repayment term (in months, e.g., `360.0`) |
| `Credit_History` | Feature (Binary Numeric) | `float64` | 50 | 29 | 2 | Credit history meets guidelines (`1.0` = yes, `0.0` = no) |
| `Property_Area` | Feature (Categorical) | `str` | 0 | 0 | 3 | Property location: `Urban`, `Semiurban`, `Rural` |
| `Loan_Status` | Target (`train` only) | `str` | 0 | N/A | 2 | Loan approval outcome: `Y` (Approved), `N` (Rejected) |
