"""Shared pytest fixtures for ParamGPT tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from paramgpt.core.database import dispose_engine, init_db

# ======================== Database Fixtures ========================


@pytest.fixture
def temp_db_url(tmp_path: Path) -> Iterator[str]:
    """Provide a fresh isolated SQLite DB URL for each test."""
    db_path = tmp_path / "test_paramgpt.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    init_db(db_url=db_url)
    yield db_url

    # Clean up engine so SQLite connections never leak across tests
    dispose_engine(db_url)
