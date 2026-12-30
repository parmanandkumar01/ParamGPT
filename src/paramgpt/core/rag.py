"""Thread-scoped RAG pipeline: safe uploads, chunking, and ChromaDB retrieval."""

import uuid
from pathlib import Path
from typing import Any

import docx2txt
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from paramgpt.config import (
    ALLOWED_UPLOAD_EXTENSIONS,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    GOOGLE_API_KEY,
    MAX_UPLOAD_SIZE_MB,
    RAG_TOP_K,
    UPLOADS_DIR,
    configure_ssl,
    ensure_directories,
)

# ======================== Constants & Lazy State ========================

COLLECTION_NAME: str = "paramgpt_docs"
TEXT_EXTENSIONS: tuple[str, ...] = (".txt", ".md", ".py", ".csv")

_embeddings: GoogleGenerativeAIEmbeddings | None = None
_vectorstore: Chroma | None = None


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create and cache Gemini embeddings lazily on first RAG call."""
    global _embeddings

    if _embeddings is None:
        if not GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Please add it to your .env file."
            )

        configure_ssl()
        _embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    return _embeddings


def get_vectorstore() -> Chroma:
    """Create and cache the persistent ChromaDB vector store lazily."""
    global _vectorstore

    if _vectorstore is None:
        ensure_directories()
        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=CHROMA_DIR.as_posix(),
        )

    return _vectorstore


# ======================== Safe Upload & Text Extraction ========================


def sanitize_filename(filename: str) -> str:
    """Strip directory paths (prevents path traversal) and clean spaces."""
    clean_name = Path(filename or "uploaded_file").name.strip()
    if not clean_name:
        raise ValueError("Uploaded filename cannot be empty.")

    return clean_name.replace(" ", "_")


def save_uploaded_file(
    filename: str,
    file_bytes: bytes,
    uploads_dir: Path = UPLOADS_DIR,
) -> tuple[Path, str]:
    """Validate and save uploaded bytes with a UUID prefix on disk.

    Returns:
        (saved_disk_path, clean_display_name)
    """
    display_name = Path(filename or "uploaded_file").name.strip()
    suffix = Path(display_name).suffix.lower()

    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(ALLOWED_UPLOAD_EXTENSIONS)
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed: {allowed}")

    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise ValueError(f"File exceeds {MAX_UPLOAD_SIZE_MB} MB upload limit.")

    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(display_name)
    saved_path = uploads_dir / f"{uuid.uuid4()}_{safe_name}"
    saved_path.write_bytes(file_bytes)

    return saved_path, display_name


def read_file_text(file_path: Path | str) -> str:
    """Extract plain text from PDF, DOCX, TXT, MD, PY, or CSV files."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(path.as_posix())
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    if suffix == ".docx":
        return str(docx2txt.process(path.as_posix()) or "")

    if suffix in TEXT_EXTENSIONS:
        return path.read_text(encoding="utf-8", errors="ignore")

    allowed = ", ".join(ALLOWED_UPLOAD_EXTENSIONS)
    raise ValueError(f"Unsupported file type '{suffix}'. Allowed: {allowed}")


# ======================== Indexing & Retrieval ========================


def add_document_to_rag(
    file_path: Path | str,
    thread_id: str,
    source_name: str | None = None,
    vectorstore: Any | None = None,
) -> dict[str, Any]:
    """Extract, chunk, and store a document scoped strictly to thread_id."""
    clean_thread_id = thread_id.strip()
    if not clean_thread_id:
        raise ValueError("thread_id cannot be empty.")

    path = Path(file_path)
    text = read_file_text(path)
    if not text.strip():
        raise ValueError("No readable text could be extracted from this file.")

    display_source = Path(source_name).name if source_name else path.name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(text)

    documents = [
        Document(
            page_content=chunk,
            metadata={
                "thread_id": clean_thread_id,
                "source": display_source,
            },
        )
        for chunk in chunks
    ]

    store = vectorstore if vectorstore is not None else get_vectorstore()
    store.add_documents(documents)

    return {
        "filename": display_source,
        "chunks": len(documents),
    }


def retrieve_from_rag(
    query: str,
    thread_id: str,
    k: int = RAG_TOP_K,
    vectorstore: Any | None = None,
) -> str:
    """Retrieve relevant document chunks strictly for the given thread_id."""
    clean_query = query.strip()
    if not clean_query:
        return "Search query cannot be empty."

    store = vectorstore if vectorstore is not None else get_vectorstore()
    documents = store.similarity_search(
        clean_query,
        k=k,
        filter={"thread_id": thread_id},
    )

    if not documents:
        return "No relevant uploaded document content found for this chat."

    results: list[str] = []
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "uploaded document")
        results.append(f"[Source {index}: {source}]\n{doc.page_content}")

    return "\n\n".join(results)
