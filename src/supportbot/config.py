"""Settings, read once from the environment (and an optional, git-ignored .env file)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

KNOWLEDGE = ROOT / "knowledge"
MODELS_DIR = ROOT / "models"
HANDOFF_FILE = ROOT / "handoffs" / "handoffs.jsonl"
HELP_URL = "https://help.fernhollow.example/articles/"

LANGUAGES = {
    "en": "English",
    "tr": "Turkish",
    "ru": "Russian",
    "uk": "Ukrainian",
    "de": "German",
    "nl": "Dutch",
}

# "anthropic" or "openai" (any OpenAI-compatible endpoint: Ollama, Azure OpenAI, vLLM...).
# Default: Claude when a key is present, otherwise a small local model through Ollama.
LLM_PROVIDER = os.getenv("LLM_PROVIDER") or (
    "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai"
)
LLM_MODEL = os.getenv("LLM_MODEL") or {
    "anthropic": "claude-opus-5-6",
    "openai": "gemma3:270m-it-qat",
}.get(LLM_PROVIDER, "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or "http://localhost:11434/v1"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "ollama"
