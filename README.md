# Loan Approval Prediction

Credit risk and loan approval classification on the German Credit dataset with fairness and ROC-AUC analysis.

## Project Architecture

```text
loan-approval-prediction-ml/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** UCI Statlog German Credit Dataset
- **Source:** OpenML `credit-g` v1 (1,000 loan applicants, 20 financial/demographic attributes)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `1000`
- **N Cols:** `21`
- **N Classes:** `2`
- **Missing Values:** `0`
- **Class Distribution:** `{'0': 300, '1': 700}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `RandomForest`

| Model | accuracy | precision | recall | f1 | roc_auc |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.705 | 0.7755 | 0.8143 | 0.7944 | 0.7594 |
| RandomForest | 0.76 | 0.7987 | 0.8786 | 0.8367 | 0.7799 |
| HistGradientBoosting | 0.745 | 0.7987 | 0.85 | 0.8235 | 0.764 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/loan-approval-prediction-ml.git
cd loan-approval-prediction-ml
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Historical dataset (1,000 records) may encode demographic biases requiring fairness audits.
- Asymmetric misclassification costs (false approvals vs. false rejections) require custom thresholding.

## Future Improvements

- Integrate Fairlearn demographic parity and equalized odds diagnostics.
- Apply cost-sensitive classification aligned with the 5:1 German Credit cost matrix.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-15`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
