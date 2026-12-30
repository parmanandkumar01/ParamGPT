"""Sidebar component for creating and switching conversations."""

from typing import Literal

import streamlit as st

from paramgpt.config import APP_ICON, APP_NAME
from paramgpt.core.database import list_conversations

# ======================== Constants ========================

NEW_CHAT_ACTION: str = "__new__"


# ======================== Sidebar Renderer ========================


def render_sidebar(active_thread_id: str) -> str | None:
    """Render the conversation sidebar and return the chosen action.

    Returns:
        - NEW_CHAT_ACTION when the user clicks "+ New chat".
        - An existing thread_id when the user clicks another chat.
        - None when no sidebar button was clicked.
    """
    with st.sidebar:
        st.title(f"{APP_ICON} {APP_NAME}")

        if st.button(
            label="+ New chat",
            key="new_chat_button",
            type="primary",
            width="stretch",
        ):
            return NEW_CHAT_ACTION

        st.divider()
        st.caption("Conversations")

        conversations = list_conversations()

        if not conversations:
            st.caption("No conversations yet. Start chatting!")
            return None

        for conversation in conversations:
            is_selected = conversation.thread_id == active_thread_id
            button_type: Literal["secondary", "tertiary"] = (
                "secondary" if is_selected else "tertiary"
            )

            if st.button(
                label=conversation.title,
                key=f"chat_{conversation.thread_id}",
                type=button_type,
                width="stretch",
            ):
                if not is_selected:
                    return conversation.thread_id

    return None
