"""Unit tests for paramgpt.core.rag (no live Google API calls)."""

from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document

from paramgpt.core.rag import (
    add_document_to_rag,
    read_file_text,
    retrieve_from_rag,
    save_uploaded_file,
)

# ======================== Fake Vector Store ========================


class FakeVectorStore:
    """Simple in-memory vector store supporting add_documents & thread filter."""

    def __init__(self) -> None:
        self.docs: list[Document] = []

    def add_documents(self, documents: list[Document]) -> None:
        self.docs.extend(documents)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        target_thread = (filter or {}).get("thread_id")
        matched = [
            doc
            for doc in self.docs
            if target_thread is None or doc.metadata.get("thread_id") == target_thread
        ]
        return matched[:k]


# ======================== Upload & Validation Tests ========================


def test_save_uploaded_file_prevents_path_traversal_and_bad_ext(
    tmp_path: Path,
) -> None:
    """save_uploaded_file should strip paths and reject unsupported extensions."""
    saved_path, display_name = save_uploaded_file(
        filename="../../secret notes.txt",
        file_bytes=b"hello rag",
        uploads_dir=tmp_path,
    )

    assert saved_path.parent == tmp_path
    assert saved_path.read_bytes() == b"hello rag"
    assert display_name == "secret notes.txt"
    assert ".." not in saved_path.name

    with pytest.raises(ValueError, match="Unsupported file type"):
        save_uploaded_file("malware.exe", b"nope", uploads_dir=tmp_path)


def test_read_file_text_supports_text_and_rejects_unknown(tmp_path: Path) -> None:
    """read_file_text should read text files and reject unknown extensions."""
    txt_file = tmp_path / "notes.md"
    txt_file.write_text("# ParamGPT Notes\nRAG test.", encoding="utf-8")
    assert "ParamGPT Notes" in read_file_text(txt_file)

    bad_file = tmp_path / "file.bin"
    bad_file.write_bytes(b"\x00\x01")
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_file_text(bad_file)


# ======================== Indexing & Thread Isolation Tests ========================


def test_add_and_retrieve_rag_isolates_threads(tmp_path: Path) -> None:
    """Chunks should keep clean source names and stay isolated per thread_id."""
    fake_store = FakeVectorStore()

    doc_t1 = tmp_path / "uuid_notes.txt"
    doc_t1.write_text(
        "ParamGPT uses ChromaDB for local vector search.", encoding="utf-8"
    )

    result = add_document_to_rag(
        file_path=doc_t1,
        thread_id="t1",
        source_name="architecture_notes.txt",
        vectorstore=fake_store,
    )

    assert result == {"filename": "architecture_notes.txt", "chunks": 1}

    t1_hits = retrieve_from_rag("ChromaDB", thread_id="t1", vectorstore=fake_store)
    t2_hits = retrieve_from_rag("ChromaDB", thread_id="t2", vectorstore=fake_store)

    assert "[Source 1: architecture_notes.txt]" in t1_hits
    assert "ChromaDB" in t1_hits
    assert t2_hits == "No relevant uploaded document content found for this chat."
