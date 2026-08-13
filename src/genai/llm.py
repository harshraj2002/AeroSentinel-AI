"""
Factory functions for the local, free Ollama LLM and embedding model.

Prerequisite (one-time, on the machine that will run this project):
    1. Install Ollama:            https://ollama.com/download
    2. Pull a chat model:         ollama pull llama3.1:8b
    3. Pull an embedding model:   ollama pull nomic-embed-text
    4. Make sure the Ollama server is running (it starts automatically
       on most installs): ollama serve

Everything below talks to Ollama over HTTP on localhost — no API key,
no cloud bill.
"""
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config


def get_llm(temperature: float | None = None) -> ChatOllama:
    """Return a chat-capable local LLM via Ollama."""
    return ChatOllama(
        base_url=config.OLLAMA_BASE_URL,
        model=config.OLLAMA_CHAT_MODEL,
        temperature=temperature if temperature is not None else config.LLM_TEMPERATURE,
    )


def get_embeddings() -> OllamaEmbeddings:
    """Return a local embedding model via Ollama (used by the vector store)."""
    return OllamaEmbeddings(
        base_url=config.OLLAMA_BASE_URL,
        model=config.OLLAMA_EMBED_MODEL,
    )
