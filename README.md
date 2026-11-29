# LoanWise-AI

Intelligent Loan Eligibility Prediction and Explainable AI Platform.

## Project Structure

```text
LoanWise-AI/
├── frontend/
│   ├── app.py
│   ├── pages/
│   │   ├── dashboard.py
│   │   ├── eligibility.py
│   │   ├── explanations.py
│   │   └── history.py
│   └── assets/
├── backend/
│   ├── main.py
│   ├── schemas.py
│   └── services/
│       ├── prediction.py
│       └── explanation.py
├── ml/
│   ├── data_exploration.ipynb
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── model/
├── data/
│   ├── raw/
│   │   └── dataset_1/
│   │       ├── train_u6lujuX_CVtuZ9i.csv
│   │       └── test_Y3wMUE5_7gLdaTN.csv
│   └── README.md
├── docs/
│   └── project_report.pdf
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Primary Dataset (Dataset 1)

- **Source:** Kaggle (`altruistdelhite04/loan-prediction-problem-dataset`, Version `1`)
- **Files:** `data/raw/dataset_1/train_u6lujuX_CVtuZ9i.csv` (614 × 13) and `data/raw/dataset_1/test_Y3wMUE5_7gLdaTN.csv` (367 × 12)
- See [`data/README.md`](data/README.md) for full validation details and the data dictionary.

## Setup

```bash
pip install -r requirements.txt
```
