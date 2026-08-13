"""
LangChain tools that the specialist agents call. Each tool wraps something
we already built in Task 1-5 (the cleaned dataset, the trained Random
Forest classifier, the monthly control-chart CSV, and the early-warning
alerts CSV) plus the new vector store for semantic search.

Deliberately NOT an open "run arbitrary pandas code" tool — every tool
here does one well-defined, safe thing. That's both safer and easier for
a small local Ollama model to use correctly than a free-form code agent.
"""
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from langchain_core.tools import tool

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config


# ---------------------------------------------------------------------
# Cached data/model loaders (loaded once per process, not per call)
# ---------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_dataset() -> pd.DataFrame:
    df = pd.read_csv(config.LABELED_DATASET_PATH, low_memory=False)
    df["YearMonth"] = pd.PeriodIndex(df["YearMonth"], freq="M")
    return df


@lru_cache(maxsize=1)
def _load_model_bundle() -> dict:
    return joblib.load(config.CRITICAL_MODEL_PATH)


@lru_cache(maxsize=1)
def _load_monthly_trend() -> pd.DataFrame:
    return pd.read_csv(config.MONTHLY_TREND_PATH)


@lru_cache(maxsize=1)
def _load_alerts() -> pd.DataFrame:
    return pd.read_csv(config.ALERTS_PATH)


def _get_vectorstore():
    from src.genai.vectorstore import load_vectorstore
    return load_vectorstore()


# ---------------------------------------------------------------------
# DATA ANALYTICS TOOLS (used by the Data Analytics Agent)
# ---------------------------------------------------------------------
@tool
def get_dataset_summary() -> str:
    """Return high-level summary statistics of the FAA SDR dataset: total
    number of reports, date range, overall critical-issue rate, and the
    top 5 aircraft models and part names by report volume."""
    df = _load_dataset()
    top_models = df["AircraftModel"].value_counts().head(5).to_dict()
    top_parts = df["PartName"].value_counts().head(5).to_dict()
    return (
        f"Total reports: {len(df):,}\n"
        f"Date range: {df['YearMonth'].min()} to {df['YearMonth'].max()}\n"
        f"Overall critical rate: {df['Critical'].mean():.1%}\n"
        f"Top 5 aircraft models by volume: {top_models}\n"
        f"Top 5 parts by volume: {top_parts}"
    )


@tool
def get_top_parts(n: int = 10, critical_only: bool = False) -> str:
    """Return the top N part names by report count. If critical_only is
    True, ranks by count of CRITICAL reports only instead of all reports."""
    df = _load_dataset()
    if critical_only:
        df = df[df["Critical"] == 1]
    counts = df["PartName"].value_counts().head(n)
    return "\n".join(f"{part}: {count}" for part, count in counts.items())


@tool
def get_monthly_trend(part_name: Optional[str] = None, aircraft_model: Optional[str] = None) -> str:
    """Return the monthly report count and critical-issue rate trend,
    optionally filtered to a specific part_name and/or aircraft_model.
    Use this to answer questions like 'how has X trended over time'."""
    df = _load_dataset()
    if part_name:
        df = df[df["PartName"].str.contains(part_name.upper(), na=False)]
    if aircraft_model:
        df = df[df["AircraftModel"].str.contains(aircraft_model.upper(), na=False)]
    if df.empty:
        return "No reports found matching those filters."

    trend = df.groupby("YearMonth").agg(
        reports=("Critical", "size"), critical_rate=("Critical", "mean")
    ).reset_index()
    trend["YearMonth"] = trend["YearMonth"].astype(str)
    # keep the response compact: last 12 months
    trend = trend.tail(12)
    lines = [f"{r.YearMonth}: {r.reports} reports, {r.critical_rate:.1%} critical" for r in trend.itertuples()]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# RISK / EARLY-WARNING TOOLS (used by the Risk Agent)
# ---------------------------------------------------------------------
@tool
def get_current_alerts(top_n: int = 10) -> str:
    """Return the current top emerging-risk aircraft/part combinations from
    the Task 5 Early Warning System — i.e. combinations whose critical rate
    over the last 3 months is meaningfully higher than their own prior
    6-month baseline."""
    alerts = _load_alerts().head(top_n)
    if alerts.empty:
        return "No active early-warning alerts."
    lines = []
    for r in alerts.itertuples():
        lines.append(
            f"{r.Group}: recent rate {r.RecentCriticalRate:.1%} vs baseline "
            f"{r.BaselineCriticalRate:.1%} (lift +{r.Lift:.1%}, n={r.RecentVolume})"
        )
    return "\n".join(lines)


@tool
def get_fleet_anomaly_status() -> str:
    """Return the fleet-wide monthly critical-issue rate control-chart
    status for the most recent month: whether it is currently flagged as
    an anomalous spike relative to the rolling 6-month baseline."""
    monthly = _load_monthly_trend().tail(6)
    lines = []
    for r in monthly.itertuples():
        flag = "ANOMALY" if getattr(r, "anomaly", False) else "normal"
        lines.append(f"{r.YearMonth_str}: rate={r.critical_rate:.1%}, baseline={r.roll_mean:.1%} [{flag}]")
    return "\n".join(lines)


@tool
def score_discrepancy(
    discrepancy_text: str,
    part_name: str = "UNKNOWN",
    aircraft_model: str = "UNKNOWN",
    aircraft_make: str = "UNKNOWN",
    stage_of_operation: str = "UNKNOWN",
    submitter_type: str = "UNKNOWN",
    sdr_type: str = "A",
    aircraft_total_time: float = 0.0,
    aircraft_total_cycles: float = 0.0,
) -> str:
    """Score a NEW (not-yet-in-the-dataset) discrepancy report with the
    trained Random Forest critical-issue classifier and return its
    predicted risk score (0-1 probability of being a critical issue).
    Use this when the user describes a new/hypothetical maintenance issue
    and wants to know how risky it looks."""
    bundle = _load_model_bundle()
    tfidf, encoder, rf = bundle["tfidf"], bundle["encoder"], bundle["rf_model"]
    cat_cols_b = bundle["cat_cols_b"]

    row = pd.DataFrame([{
        "Discrepancy": discrepancy_text,
        "AircraftMake_b": aircraft_make.upper(),
        "PartName_b": part_name.upper(),
        "StageOfOperationCode_b": stage_of_operation.upper(),
        "SubmitterTypeCode_b": submitter_type.upper(),
        "SDRType_b": sdr_type.upper(),
        "AircraftTotalTime": aircraft_total_time,
        "AircraftTotalCycles": aircraft_total_cycles,
    }])

    X_text = tfidf.transform(row["Discrepancy"])
    X_cat = encoder.transform(row[cat_cols_b])
    X_num = csr_matrix(row[["AircraftTotalTime", "AircraftTotalCycles"]].values)
    X = hstack([X_text, X_cat, X_num]).tocsr()
    risk = float(rf.predict_proba(X)[0, 1])

    tier = "HIGH" if risk >= 0.6 else ("MEDIUM" if risk >= 0.3 else "LOW")
    return f"Predicted risk score: {risk:.2f} ({tier} risk of being a critical issue)"


# ---------------------------------------------------------------------
# ROOT-CAUSE / SEMANTIC SEARCH TOOL (used by the RAG Agent)
# ---------------------------------------------------------------------
@tool
def search_similar_reports(query: str, k: int = 5, critical_only: bool = False) -> str:
    """Semantically search historical SDR discrepancy narratives for ones
    similar to the query text, to support root-cause analysis. Returns up
    to k matching reports with their part, aircraft model, and criticality.
    Set critical_only=True to only retrieve reports already labeled Critical."""
    vs = _get_vectorstore()
    filt = {"critical": True} if critical_only else None
    results = vs.similarity_search(query, k=k, filter=filt)
    if not results:
        return "No similar historical reports found."
    lines = []
    for i, doc in enumerate(results, 1):
        m = doc.metadata
        lines.append(
            f"{i}. [{m.get('aircraft_model')} | {m.get('part_name')} | "
            f"critical={m.get('critical')}] {doc.page_content[:300]}"
        )
    return "\n".join(lines)


DATA_AGENT_TOOLS = [get_dataset_summary, get_top_parts, get_monthly_trend]
RISK_AGENT_TOOLS = [get_current_alerts, get_fleet_anomaly_status, score_discrepancy]
RAG_AGENT_TOOLS = [search_similar_reports]
