"""Sidebar file uploader component with per-thread deduplication."""

import hashlib
import logging

import streamlit as st

from paramgpt.config import ALLOWED_UPLOAD_EXTENSIONS, MAX_UPLOAD_SIZE_MB
from paramgpt.core.database import create_or_update_conversation
from paramgpt.core.rag import add_document_to_rag, save_uploaded_file

logger = logging.getLogger(__name__)


# ======================== Dedup Helper ========================


def make_file_fingerprint(filename: str, file_bytes: bytes) -> str:
    """Create a unique fingerprint to prevent re-indexing on Streamlit reruns."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"{filename}:{len(file_bytes)}:{digest}"


def get_thread_ingested_set(thread_id: str) -> set[str]:
    """Return the set of already-indexed file fingerprints for one thread."""
    if "ingested_files" not in st.session_state:
        st.session_state["ingested_files"] = {}

    ingested_by_thread: dict[str, set[str]] = st.session_state["ingested_files"]
    if thread_id not in ingested_by_thread:
        ingested_by_thread[thread_id] = set()

    return ingested_by_thread[thread_id]


# ======================== Uploader Renderer ========================


def render_file_uploader(active_thread_id: str) -> None:
    """Render a thread-scoped file uploader and index new files only once."""
    file_types = [ext.lstrip(".") for ext in ALLOWED_UPLOAD_EXTENSIONS]

    # Per-thread key resets the widget cleanly when switching chats
    uploaded_file = st.file_uploader(
        label="Upload document for RAG",
        type=file_types,
        accept_multiple_files=False,
        max_upload_size=MAX_UPLOAD_SIZE_MB,
        key=f"uploader_{active_thread_id}",
        help=f"Allowed: {', '.join(ALLOWED_UPLOAD_EXTENSIONS)} (max {MAX_UPLOAD_SIZE_MB} MB)",
    )

    if uploaded_file is None:
        return

    file_bytes = uploaded_file.getvalue()
    fingerprint = make_file_fingerprint(uploaded_file.name, file_bytes)
    ingested = get_thread_ingested_set(active_thread_id)

    if fingerprint in ingested:
        st.caption(f"Indexed: `{uploaded_file.name}`")
        return

    try:
        with st.spinner(f"Indexing {uploaded_file.name}..."):
            saved_path, display_name = save_uploaded_file(
                filename=uploaded_file.name,
                file_bytes=file_bytes,
            )
            create_or_update_conversation(
                thread_id=active_thread_id,
                first_message=f"Doc: {display_name}",
            )
            result = add_document_to_rag(
                file_path=saved_path,
                thread_id=active_thread_id,
                source_name=display_name,
            )

        ingested.add(fingerprint)
        st.toast(
            f"Indexed {result['filename']} ({result['chunks']} chunks)",
            icon="✅",
        )
        st.caption(f"Indexed: `{result['filename']}` ({result['chunks']} chunks)")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        logger.exception("Document ingestion failed")
        st.error(f"Could not index file: {error}")
