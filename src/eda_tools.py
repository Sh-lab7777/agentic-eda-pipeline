"""
eda_tools.py
------------
Core EDA (Exploratory Data Analysis) functions that the AI agent can call
as "tools". Each function operates on a pandas DataFrame that is held in
memory by the EDAAgent (see agent.py), and returns a JSON-serializable
result so it can be sent back to Claude as a tool_result.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend, no GUI needed
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(file_path)


def dataset_overview(df: pd.DataFrame) -> dict:
    """High-level shape, column names, dtypes, memory usage."""
    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
    }


def missing_value_report(df: pd.DataFrame) -> dict:
    """Count and percentage of missing values per column."""
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    result = {
        col: {"missing_count": int(missing_count[col]), "missing_pct": float(missing_pct[col])}
        for col in df.columns
        if missing_count[col] > 0
    }
    return result if result else {"message": "No missing values found in the dataset."}


def summary_statistics(df: pd.DataFrame) -> dict:
    """Descriptive statistics for numeric and categorical columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    categorical_df = df.select_dtypes(exclude=[np.number])

    numeric_stats = json.loads(numeric_df.describe().round(3).to_json()) if not numeric_df.empty else {}
    categorical_stats = {}
    for col in categorical_df.columns:
        vc = df[col].value_counts().head(5)
        categorical_stats[col] = {
            "unique_values": int(df[col].nunique()),
            "top_5_values": vc.to_dict(),
        }

    return {"numeric_summary": numeric_stats, "categorical_summary": categorical_stats}


def correlation_analysis(df: pd.DataFrame, method: str = "pearson") -> dict:
    """Correlation matrix for numeric columns, plus strongest correlated pairs."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return {"message": "Not enough numeric columns to compute correlations."}

    corr = numeric_df.corr(method=method).round(3)

    # find top correlated pairs (excluding self-correlation)
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], corr.iloc[i, j]))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    top_pairs = [{"feature_1": a, "feature_2": b, "correlation": float(c)} for a, b, c in pairs[:5]]

    # save a heatmap image
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)
    fig.colorbar(im)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    img_path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    fig.savefig(img_path)
    plt.close(fig)

    return {"top_correlated_pairs": top_pairs, "heatmap_saved_to": img_path}


def detect_outliers(df: pd.DataFrame, column: str) -> dict:
    """Detect outliers in a numeric column using the IQR method."""
    if column not in df.columns:
        return {"error": f"Column '{column}' not found in dataset."}
    if not np.issubdtype(df[column].dtype, np.number):
        return {"error": f"Column '{column}' is not numeric."}

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = df[(df[column] < lower) | (df[column] > upper)]

    return {
        "column": column,
        "lower_bound": round(float(lower), 3),
        "upper_bound": round(float(upper), 3),
        "n_outliers": int(len(outliers)),
        "outlier_pct": round(len(outliers) / len(df) * 100, 2),
    }


def plot_distribution(df: pd.DataFrame, column: str) -> dict:
    """Save a histogram (numeric) or bar chart (categorical) for a column."""
    if column not in df.columns:
        return {"error": f"Column '{column}' not found in dataset."}

    fig, ax = plt.subplots(figsize=(7, 5))
    if np.issubdtype(df[column].dtype, np.number):
        ax.hist(df[column].dropna(), bins=30, color="#3b82f6", edgecolor="white")
        ax.set_title(f"Distribution of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
    else:
        vc = df[column].value_counts().head(15)
        ax.bar(vc.index.astype(str), vc.values, color="#3b82f6")
        ax.set_title(f"Value counts of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        plt.xticks(rotation=45, ha="right")

    fig.tight_layout()
    safe_name = "".join(c if c.isalnum() else "_" for c in column)
    img_path = os.path.join(OUTPUT_DIR, f"distribution_{safe_name}.png")
    fig.savefig(img_path)
    plt.close(fig)

    return {"column": column, "plot_saved_to": img_path}


def save_final_report(markdown_content: str) -> dict:
    """Save the agent's final EDA report as a markdown file."""
    report_path = os.path.join(OUTPUT_DIR, "eda_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)
    return {"report_saved_to": report_path}
