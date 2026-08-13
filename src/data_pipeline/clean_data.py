"""
Task 1 — Data Preparation, adapted into the GenAI project structure.

Loads the raw FAA SDR CSVs from data/raw/, combines + cleans them, and
saves a cleaned dataset to data/processed/cleaned_dataset.csv.

NOTE: source dates are unambiguous ISO (YYYY-MM-DD). Parse them with
plain pd.to_datetime(errors="coerce", utc=True) — NOT dayfirst=True with
format="mixed", which silently swaps day/month (e.g. 2026-05-12 becomes
2026-12-05).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config

RAW_HIST_FILENAME = "Concated_Final_Cleaned_Dataset.csv"   # 2021-2025
RAW_CURRENT_FILENAME = "Cleaned_Output_FAA-SDR-2026.csv"   # current year


def load_and_clean(raw_dir: Path = config.DATA_RAW_DIR) -> pd.DataFrame:
    df_hist = pd.read_csv(raw_dir / RAW_HIST_FILENAME, index_col=0)
    df_curr = pd.read_csv(raw_dir / RAW_CURRENT_FILENAME, index_col=0)
    if "OperatorControlNumber" not in df_curr.columns:
        df_curr["OperatorControlNumber"] = np.nan

    df = pd.concat([df_hist, df_curr], ignore_index=True, sort=False)

    for col in ["DifficultyDate", "SubmissionDate"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True).dt.tz_localize(None)

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.upper()

    df = df[~df["PartCondition"].isin(["UNKNOWN", "NONE", "NAN"])]
    df = df[~df["PartName"].isin(["UNKNOWN", "NONE", "NAN"])]
    df = df[df["Discrepancy"].notna() & (df["Discrepancy"].str.len() > 3)]

    df["Year"] = df["DifficultyDate"].dt.year
    df["Month"] = df["DifficultyDate"].dt.month
    df["YearMonth"] = df["DifficultyDate"].dt.to_period("M")
    df = df[df["Year"].between(2020, 2026)]
    return df


def main():
    df = load_and_clean()
    out_path = config.DATA_PROCESSED_DIR / "cleaned_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved cleaned dataset ({df.shape[0]:,} rows) to {out_path}")


if __name__ == "__main__":
    main()
