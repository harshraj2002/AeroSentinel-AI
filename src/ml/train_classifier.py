"""
Task 4 — Critical Issue Classification & Modeling, adapted into the
GenAI project structure. See PROJECT_SUMMARY_Task4_Task5.md for the full
methodology write-up; this module keeps the same rubric/model, just
reorganized to read from data/processed/cleaned_dataset.csv and write
into models/ + data/processed/.
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve, f1_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config
from src.data_pipeline.clean_data import load_and_clean

sns.set_style("whitegrid")

SEVERE_OUTCOME_KW = [
    "FIRE", "SMOKE", "FUMES", "EXPLOD", "UNCONTAINED", "SHUTDOWN", "SHUT DOWN",
    "LOSS OF CONTROL", "LOSS OF POWER", "LOSS OF THRUST", "IN-FLIGHT SEPARATION",
    "INFLT SEPARATION", "EMERGENCY", "RAPID DECOMPRESSION", "FLAMEOUT", "FLAMED OUT",
    "RUNAWAY", "DEPARTED", "OVERTEMP", "THERMAL RUNAWAY",
]
FAILURE_KW = [
    "FAILED", "FAILURE", "CRACKED", "FRACTURED", "BROKEN", "RUPTURED", "SEIZED",
    "INOPERATIVE", "MALFUNCTION", "DISCONNECTED", "SEPARATED", "BURST",
]
MODERATE_KW = ["LEAK", "CORROSION", "CORRODED", "OVERHEATED", "WORN", "LOOSE"]
CAT_COLS = ["AircraftMake", "PartName", "StageOfOperationCode", "SubmitterTypeCode", "SDRType"]


def _has_any(text, kws):
    return any(k in text for k in kws)


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    combined_text = df["Discrepancy"].fillna("") + " " + df["PartCondition"].fillna("")
    tier1 = combined_text.apply(lambda t: _has_any(t, SEVERE_OUTCOME_KW))
    tier2 = combined_text.apply(lambda t: _has_any(t, FAILURE_KW))
    engine_system = df["SDRType"].eq("G")
    inflight_discovery = df["HowDiscoveredCode"].isin(["V", "E"])
    df["Critical"] = (tier1 | (tier2 & (engine_system | inflight_discovery))).astype(int)

    severity_weights = {kw: 3 for kw in SEVERE_OUTCOME_KW}
    severity_weights.update({kw: 2 for kw in FAILURE_KW})
    severity_weights.update({kw: 1 for kw in MODERATE_KW})
    df["SeverityScore"] = combined_text.apply(lambda t: sum(w for kw, w in severity_weights.items() if kw in t))
    df["SeverityTier"] = pd.cut(df["SeverityScore"], bins=[-1, 0, 2, 100], labels=["Low", "Medium", "High"])
    return df


def _bucket_top_n(series, n=25):
    top = series.value_counts().head(n).index
    return series.where(series.isin(top), "OTHER")


def build_features(df: pd.DataFrame):
    df["AircraftTotalTime"] = pd.to_numeric(df["AircraftTotalTime"], errors="coerce").fillna(0)
    df["AircraftTotalCycles"] = pd.to_numeric(df["AircraftTotalCycles"], errors="coerce").fillna(0)

    for c in CAT_COLS:
        df[c + "_b"] = _bucket_top_n(df[c].fillna("UNKNOWN"))
    cat_cols_b = [c + "_b" for c in CAT_COLS]

    tfidf = TfidfVectorizer(max_features=350, stop_words="english", ngram_range=(1, 2), min_df=5)
    X_text = tfidf.fit_transform(df["Discrepancy"])

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    X_cat = encoder.fit_transform(df[cat_cols_b])

    X_num = csr_matrix(df[["AircraftTotalTime", "AircraftTotalCycles"]].values)
    X = hstack([X_text, X_cat, X_num]).tocsr()

    feature_names = (
        list(tfidf.get_feature_names_out()) + list(encoder.get_feature_names_out())
        + ["AircraftTotalTime", "AircraftTotalCycles"]
    )
    return X, feature_names, tfidf, encoder, cat_cols_b


def main():
    print("Loading + cleaning data...")
    df = load_and_clean()
    df = add_labels(df)
    print(f"Critical rate: {df['Critical'].mean():.2%}")

    print("Building features...")
    X, feature_names, tfidf, encoder, cat_cols_b = build_features(df)
    y = df["Critical"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
    lr.fit(X_train, y_train)

    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=14, min_samples_split=10, min_samples_leaf=4,
        max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=42,
    )
    rf.fit(X_train, y_train)

    y_pred_lr, y_pred_rf = lr.predict(X_test), rf.predict(X_test)
    y_prob_lr, y_prob_rf = lr.predict_proba(X_test)[:, 1], rf.predict_proba(X_test)[:, 1]
    f1_lr, f1_rf = f1_score(y_test, y_pred_lr), f1_score(y_test, y_pred_rf)
    auc_lr, auc_rf = roc_auc_score(y_test, y_prob_lr), roc_auc_score(y_test, y_prob_rf)

    report_path = config.DATA_PROCESSED_DIR / "task4_model_report.txt"
    with open(report_path, "w") as f:
        f.write("Logistic Regression\n" + classification_report(y_test, y_pred_lr) + f"ROC-AUC: {auc_lr:.4f}\n\n")
        f.write("Random Forest\n" + classification_report(y_test, y_pred_rf) + f"ROC-AUC: {auc_rf:.4f}\n")
    print(f"F1  -> LR: {f1_lr:.3f} | RF: {f1_rf:.3f}")
    print(f"AUC -> LR: {auc_lr:.3f} | RF: {auc_rf:.3f}")
    print("Saved model report to", report_path)

    # Plots (kept minimal here; see notebooks/ or the original Task4 script
    # for the full evaluation-plot suite)
    cm = confusion_matrix(y_test, y_pred_rf)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Critical", "Critical"]).plot(cmap="Blues")
    plt.title("Confusion Matrix - Random Forest")
    plt.tight_layout()
    plt.savefig(config.DATA_PROCESSED_DIR / "task4_confusion_matrix.png", dpi=150)
    plt.close()

    # Score the full dataset and persist everything the GenAI tools/agents need
    df = df.reset_index(drop=True)
    df["RiskScore"] = rf.predict_proba(X)[:, 1]
    df.to_csv(config.LABELED_DATASET_PATH, index=False)

    joblib.dump(
        {"tfidf": tfidf, "encoder": encoder, "rf_model": rf, "cat_cols": CAT_COLS, "cat_cols_b": cat_cols_b},
        config.CRITICAL_MODEL_PATH,
    )
    print("Saved labeled dataset to", config.LABELED_DATASET_PATH)
    print("Saved model to", config.CRITICAL_MODEL_PATH)


if __name__ == "__main__":
    main()
