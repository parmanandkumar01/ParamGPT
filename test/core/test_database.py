"""Unit tests for paramgpt.core.database."""

from paramgpt.core.database import (
    create_or_update_conversation,
    get_chat_history,
    list_conversations,
    save_chat_message,
    save_memory,
    search_memory,
)

# ======================== Conversation Tests ========================


def test_create_and_list_conversations(temp_db_url: str) -> None:
    """Conversations should truncate long titles and handle blank input."""
    long_message = "A" * 50

    create_or_update_conversation("t1", "   ", db_url=temp_db_url)
    create_or_update_conversation("t2", long_message, db_url=temp_db_url)

    conversations = list_conversations(db_url=temp_db_url)

    assert len(conversations) == 2
    assert conversations[0].thread_id == "t2"
    assert conversations[0].title == f"{'A' * 40}..."
    assert conversations[1].thread_id == "t1"
    assert conversations[1].title == "New Chat"


def test_save_chat_message_updates_conversation_order(temp_db_url: str) -> None:
    """Saving a message should bump that conversation to the top."""
    create_or_update_conversation("t1", "First chat", db_url=temp_db_url)
    create_or_update_conversation("t2", "Second chat", db_url=temp_db_url)

    save_chat_message("t1", "user", "New message in t1", db_url=temp_db_url)

    conversations = list_conversations(db_url=temp_db_url)
    assert conversations[0].thread_id == "t1"


# ======================== Chat Message Tests ========================


def test_chat_history_order_and_thread_isolation(temp_db_url: str) -> None:
    """Messages should stay ordered and isolated per thread_id."""
    save_chat_message("t1", "user", "Hi", db_url=temp_db_url)
    save_chat_message("t1", "assistant", "Hello!", db_url=temp_db_url)
    save_chat_message("t2", "user", "Other thread", db_url=temp_db_url)

    history_t1 = get_chat_history("t1", db_url=temp_db_url)
    history_t2 = get_chat_history("t2", db_url=temp_db_url)
    history_empty = get_chat_history("missing", db_url=temp_db_url)

    assert [(m.role, m.content) for m in history_t1] == [
        ("user", "Hi"),
        ("assistant", "Hello!"),
    ]
    assert [(m.role, m.content) for m in history_t2] == [
        ("user", "Other thread"),
    ]
    assert history_empty == []


# ======================== Long-Term Memory Tests ========================


def test_save_and_search_memory_keyword_and_fallback(temp_db_url: str) -> None:
    """search_memory should filter by keyword, then fallback to recent."""
    assert search_memory("t1", "anything", db_url=temp_db_url) == (
        "No saved memory found."
    )
    assert save_memory("t1", "   ", db_url=temp_db_url) == ("Memory cannot be empty.")

    msg = save_memory("t1", "User loves Python and Streamlit", db_url=temp_db_url)
    assert msg == "Memory saved successfully."
    save_memory("t1", "User lives in India", db_url=temp_db_url)
    save_memory("t2", "Other thread Python secret", db_url=temp_db_url)

    # Case-insensitive keyword match (strictly scoped to thread t1)
    matched = search_memory("t1", "python", db_url=temp_db_url)
    assert "User loves Python and Streamlit" in matched
    assert "User lives in India" not in matched
    assert "Other thread Python secret" not in matched

    # No match -> fallback to recent memories in t1 only
    fallback = search_memory("t1", "nonexistent_term", db_url=temp_db_url)
    assert "User loves Python and Streamlit" in fallback
    assert "User lives in India" in fallback
    assert "Other thread Python secret" not in fallback
