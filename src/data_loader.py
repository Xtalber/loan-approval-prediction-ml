"""Data loader for Loan Approval Prediction (UCI Statlog German Credit)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = fetch_openml(name="credit-g", version=1, as_frame=True, parser="auto")
    df = ds.frame.copy()
    target_col = "class" if "class" in df.columns else df.columns[-1]
    df[target_col] = df[target_col].astype(str).str.lower().map(lambda v: 1 if "good" in v else 0)
    return df, target_col
