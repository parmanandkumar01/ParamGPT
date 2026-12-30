"""Sidebar component for model selection, RAG uploads, and chat switching."""

from typing import Literal

import streamlit as st

from paramgpt.components.file_upload import render_file_uploader
from paramgpt.config import ALLOWED_MODELS, APP_ICON, APP_NAME
from paramgpt.core.database import list_conversations

# ======================== Constants ========================

NEW_CHAT_ACTION: str = "__new__"


# ======================== Sidebar Renderer ========================


def render_sidebar(
    active_thread_id: str,
    selected_model: str,
) -> tuple[str | None, str]:
    """Render sidebar controls and return (chat_action, chosen_model).

    chat_action:
        - NEW_CHAT_ACTION when "+ New chat" is clicked.
        - An existing thread_id when another chat is clicked.
        - None when no chat button was clicked.
    """
    selected_action: str | None = None
    chosen_model = selected_model

    with st.sidebar:
        st.title(f"{APP_ICON} {APP_NAME}")
        st.caption("Agentic AI • RAG • Web Search • Memory")

        if st.button(
            label="+ New chat",
            key="new_chat_button",
            type="primary",
            width="stretch",
        ):
            selected_action = NEW_CHAT_ACTION

        st.divider()
        st.caption("Model")

        default_index = (
            ALLOWED_MODELS.index(selected_model)
            if selected_model in ALLOWED_MODELS
            else 0
        )

        chosen_model = str(
            st.selectbox(
                label="Gemini model",
                options=list(ALLOWED_MODELS),
                index=default_index,
                key="model_selector",
                label_visibility="collapsed",
            )
        )

        st.divider()
        st.caption("Documents")
        render_file_uploader(active_thread_id)

        st.divider()
        st.caption("Conversations")

        conversations = list_conversations()

        if not conversations:
            st.caption("No conversations yet. Start chatting!")
        else:
            for conversation in conversations:
                is_selected = conversation.thread_id == active_thread_id
                button_type: Literal["secondary", "tertiary"] = (
                    "secondary" if is_selected else "tertiary"
                )
                label = f"● {conversation.title}" if is_selected else conversation.title

                if (
                    st.button(
                        label=label,
                        key=f"chat_{conversation.thread_id}",
                        type=button_type,
                        width="stretch",
                    )
                    and not is_selected
                ):
                    selected_action = conversation.thread_id

    return selected_action, chosen_model
