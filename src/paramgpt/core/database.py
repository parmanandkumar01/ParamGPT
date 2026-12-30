"""SQLite database models and CRUD helpers for ParamGPT."""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Engine, Integer, String, Text, create_engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    sessionmaker,
)

from paramgpt.config import DATABASE_URL, ensure_directories

# ======================== Time Helper ========================


def utc_now() -> datetime:
    """Return the current UTC timestamp (timezone-aware)."""
    return datetime.now(timezone.utc)


# ======================== Engine & Session Management ========================

# SQLAlchemy creates engines lazily (no file is created on import)
engine: Engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)

# Cache engines/sessionmakers by URL so tests can inject temp DB URLs cleanly
_ENGINES: dict[str, Engine] = {DATABASE_URL: engine}
_SESSION_MAKERS: dict[str, sessionmaker[Session]] = {
    DATABASE_URL: SessionLocal,
}


def get_engine(db_url: str | None = None) -> Engine:
    """Return a cached SQLAlchemy engine for db_url (or the default app DB)."""
    target_url = db_url or DATABASE_URL

    if target_url not in _ENGINES:
        connect_args = (
            {"check_same_thread": False} if target_url.startswith("sqlite") else {}
        )
        _ENGINES[target_url] = create_engine(
            target_url,
            connect_args=connect_args,
        )

    return _ENGINES[target_url]


def get_session(db_url: str | None = None) -> Session:
    """Create a new database session for db_url (or the default app DB)."""
    target_url = db_url or DATABASE_URL

    if target_url not in _SESSION_MAKERS:
        _SESSION_MAKERS[target_url] = sessionmaker(
            bind=get_engine(target_url),
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    return _SESSION_MAKERS[target_url]()


def dispose_engine(db_url: str) -> None:
    """Close and remove a cached engine (useful for test cleanup)."""
    _SESSION_MAKERS.pop(db_url, None)
    cached_engine = _ENGINES.pop(db_url, None)
    if cached_engine is not None:
        cached_engine.dispose()


# ======================== ORM Models ========================


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


class Conversation(Base):
    """Metadata for one chat conversation thread."""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    thread_id: Mapped[str] = mapped_column(String, unique=True, index=True)
    title: Mapped[str] = mapped_column(String, default="New Chat")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class ChatMessage(Base):
    """Single user or assistant message inside a conversation thread."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    thread_id: Mapped[str] = mapped_column(String, index=True)
    role: Mapped[str] = mapped_column(String)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class LongTermMemory(Base):
    """Saved user preferences or facts scoped to a conversation thread."""

    __tablename__ = "long_term_memory"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    thread_id: Mapped[str] = mapped_column(String, index=True)
    memory: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


# ======================== Helper Functions ========================


def make_conversation_title(first_message: str | None) -> str:
    """Create a short sidebar title from the first user message."""
    if not first_message:
        return "New Chat"

    clean_text = first_message.strip()
    if not clean_text:
        return "New Chat"

    if len(clean_text) > 40:
        return f"{clean_text[:40]}..."

    return clean_text


def init_db(db_url: str | None = None) -> None:
    """Create database tables if they do not already exist."""
    if db_url is None:
        ensure_directories()

    active_engine = get_engine(db_url)
    Base.metadata.create_all(bind=active_engine)


# ======================== Conversation CRUD ========================


def create_or_update_conversation(
    thread_id: str,
    first_message: str | None = None,
    db_url: str | None = None,
) -> None:
    """Create a conversation if missing, or refresh its updated_at timestamp."""
    db = get_session(db_url)

    try:
        conversation = (
            db.query(Conversation).filter(Conversation.thread_id == thread_id).first()
        )

        now = utc_now()

        if conversation is None:
            conversation = Conversation(
                thread_id=thread_id,
                title=make_conversation_title(first_message),
                created_at=now,
                updated_at=now,
            )
            db.add(conversation)
        else:
            conversation.updated_at = now

        db.commit()
    finally:
        db.close()


def list_conversations(db_url: str | None = None) -> list[Conversation]:
    """Return all conversations ordered from most recently updated to oldest."""
    db = get_session(db_url)

    try:
        return (
            db.query(Conversation)
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            .all()
        )
    finally:
        db.close()


# ======================== Chat Message CRUD ========================


def save_chat_message(
    thread_id: str,
    role: str,
    content: str,
    db_url: str | None = None,
) -> None:
    """Save one chat message and bump its parent conversation timestamp."""
    db = get_session(db_url)

    try:
        now = utc_now()

        message = ChatMessage(
            thread_id=thread_id,
            role=role,
            content=content,
            created_at=now,
        )
        db.add(message)

        conversation = (
            db.query(Conversation).filter(Conversation.thread_id == thread_id).first()
        )
        if conversation is not None:
            conversation.updated_at = now

        db.commit()
    finally:
        db.close()


def get_chat_history(
    thread_id: str,
    db_url: str | None = None,
) -> list[ChatMessage]:
    """Return all messages for one thread in chronological order."""
    db = get_session(db_url)

    try:
        return (
            db.query(ChatMessage)
            .filter(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .all()
        )
    finally:
        db.close()


# ======================== Long-Term Memory CRUD ========================


def save_memory(
    thread_id: str,
    memory: str,
    db_url: str | None = None,
) -> str:
    """Save one fact or preference into long-term memory for a thread."""
    clean_memory = memory.strip()
    if not clean_memory:
        return "Memory cannot be empty."

    db = get_session(db_url)

    try:
        item = LongTermMemory(
            thread_id=thread_id,
            memory=clean_memory,
            created_at=utc_now(),
        )
        db.add(item)
        db.commit()
        return "Memory saved successfully."
    finally:
        db.close()


def search_memory(
    thread_id: str,
    query: str = "",
    limit: int = 20,
    db_url: str | None = None,
) -> str:
    """Search memories by keyword, falling back to recent saved memories."""
    db = get_session(db_url)

    try:
        clean_query = query.strip()

        if clean_query:
            matched_memories = (
                db.query(LongTermMemory)
                .filter(
                    LongTermMemory.thread_id == thread_id,
                    LongTermMemory.memory.ilike(f"%{clean_query}%"),
                )
                .order_by(
                    LongTermMemory.created_at.desc(),
                    LongTermMemory.id.desc(),
                )
                .limit(limit)
                .all()
            )

            if matched_memories:
                return "\n".join(f"- {item.memory}" for item in matched_memories)

        # Fallback: return recent memories if query is blank or had no matches
        recent_memories = (
            db.query(LongTermMemory)
            .filter(LongTermMemory.thread_id == thread_id)
            .order_by(
                LongTermMemory.created_at.desc(),
                LongTermMemory.id.desc(),
            )
            .limit(limit)
            .all()
        )

        if not recent_memories:
            return "No saved memory found."

        return "\n".join(f"- {item.memory}" for item in recent_memories)
    finally:
        db.close()
