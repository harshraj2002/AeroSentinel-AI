"""
Central configuration for the AeroSentinel AI project.
All values can be overridden via environment variables / a .env file.
Defaults assume a local, free, no-API-key stack: Ollama + Chroma.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional; env vars still work if exported manually

ROOT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------
# Ollama (free, local LLM + embeddings — no API key required)
# ---------------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))

# ---------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
VECTOR_STORE_DIR = ROOT_DIR / "data" / "vector_store"
MODELS_DIR = ROOT_DIR / "models"

LABELED_DATASET_PATH = DATA_PROCESSED_DIR / "faa_sdr_labeled_dataset.csv"
MONTHLY_TREND_PATH = DATA_PROCESSED_DIR / "task5_monthly_fleet_trend.csv"
ALERTS_PATH = DATA_PROCESSED_DIR / "task5_early_warning_alerts.csv"
CRITICAL_MODEL_PATH = MODELS_DIR / "critical_issue_model.joblib"

CHROMA_COLLECTION_NAME = "faa_sdr_discrepancies"

# Cap on how many unique discrepancy narratives get embedded into the
# vector store. Local embedding via Ollama is CPU-bound and slow on a
# free / no-GPU setup, so we dedupe + cap by default. Raise this (or set
# VECTORSTORE_MAX_DOCS=-1 for "no cap") once you've confirmed embedding
# throughput on your machine.
VECTORSTORE_MAX_DOCS = int(os.getenv("VECTORSTORE_MAX_DOCS", "15000"))

for _dir in [DATA_RAW_DIR, DATA_PROCESSED_DIR, VECTOR_STORE_DIR, MODELS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)
