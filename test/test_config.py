"""Unit tests for paramgpt.config."""

import os
from pathlib import Path

import pytest

from paramgpt import config

# ======================== Path & URL Tests ========================


def test_base_dir_points_to_project_root() -> None:
    """BASE_DIR should contain pyproject.toml."""
    assert (config.BASE_DIR / "pyproject.toml").is_file()


def test_storage_paths_are_absolute_and_inside_base_dir() -> None:
    """All storage paths should be absolute Path objects inside BASE_DIR."""
    paths = (
        config.DATA_DIR,
        config.UPLOADS_DIR,
        config.CHROMA_DIR,
        config.CHAT_DB_PATH,
        config.CHECKPOINT_DB_PATH,
    )

    for path in paths:
        assert path.is_absolute()
        assert config.BASE_DIR in path.parents


def test_database_url_uses_sqlite_and_chat_db_path() -> None:
    """DATABASE_URL should point to CHAT_DB_PATH using SQLite."""
    assert config.DATABASE_URL.startswith("sqlite:///")
    assert config.CHAT_DB_PATH.as_posix() in config.DATABASE_URL


# ======================== Helper Function Tests ========================


def test_ensure_directories_creates_folders(tmp_path: Path) -> None:
    """ensure_directories should create missing folders safely."""
    test_data_dir = tmp_path / "data"
    test_uploads_dir = tmp_path / "uploads"
    test_chroma_dir = tmp_path / "chroma_db"

    config.ensure_directories(
        data_dir=test_data_dir,
        uploads_dir=test_uploads_dir,
        chroma_dir=test_chroma_dir,
    )

    assert test_data_dir.is_dir()
    assert test_uploads_dir.is_dir()
    assert test_chroma_dir.is_dir()

    # Calling a second time should not raise an error
    config.ensure_directories(
        data_dir=test_data_dir,
        uploads_dir=test_uploads_dir,
        chroma_dir=test_chroma_dir,
    )


def test_configure_ssl_sets_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """configure_ssl should point SSL env vars to an existing CA bundle."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

    ca_bundle = config.configure_ssl()

    assert Path(ca_bundle).is_file()
    assert os.environ["SSL_CERT_FILE"] == ca_bundle
    assert os.environ["REQUESTS_CA_BUNDLE"] == ca_bundle


# ======================== Constant Validation Tests ========================


def test_model_and_rag_constants_are_valid() -> None:
    """Core model and RAG constants should have sensible values."""
    assert isinstance(config.DEFAULT_MODEL, str)
    assert config.DEFAULT_MODEL != ""
    assert config.EMBEDDING_MODEL == "gemini-embedding-001"
    assert ".pdf" in config.ALLOWED_UPLOAD_EXTENSIONS
    assert config.CHUNK_OVERLAP < config.CHUNK_SIZE
    assert config.RAG_TOP_K > 0
