import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "pdf_rag"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # runs locally (Chroma ONNX), no API key needed
CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
FETCH_K = 20  # candidates considered before MMR picks TOP_K diverse chunks
MAX_HISTORY_TURNS = 3


def validate_env() -> None:
    """Fail fast with a friendly message if the Groq key is missing."""
    if not os.getenv("GROQ_API_KEY", "").strip():
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and set "
            "GROQ_API_KEY=<your key>."
        )
