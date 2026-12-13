from langchain_chroma import Chroma

from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    FETCH_K,
    TOP_K,
    validate_env,
)
from src.embeddings import get_embeddings


def get_vectorstore(must_exist: bool = True) -> Chroma:
    """Open the persisted Chroma store (must_exist=False lets ingestion create it)."""
    validate_env()
    if must_exist and (not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir())):
        raise FileNotFoundError(
            "No vector index found. Run `python main.py --ingest` first."
        )
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME,
    )


def get_retriever(only_pdf=None):
    """Retriever over all PDFs, or only the PDF with this filename."""
    kwargs = {"k": TOP_K, "fetch_k": FETCH_K}
    if only_pdf:
        kwargs["filter"] = {"source": only_pdf}
    return get_vectorstore().as_retriever(search_type="mmr", search_kwargs=kwargs)
