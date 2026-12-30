"""Thin Streamlit UI orchestrator for ParamGPT (Phase 8)."""

import uuid

import streamlit as st

from paramgpt.components.chat import handle_user_prompt, render_chat_area
from paramgpt.components.sidebar import NEW_CHAT_ACTION, render_sidebar
from paramgpt.config import (
    APP_ICON,
    APP_NAME,
    DEFAULT_MODEL,
    ensure_directories,
    setup_logging,
)
from paramgpt.core.agent import normalize_model_name
from paramgpt.core.database import init_db

# ======================== Startup & State Helpers ========================


@st.cache_resource
def bootstrap_app() -> bool:
    """Run one-time startup setup (logging, folders, and SQLite tables)."""
    setup_logging()
    ensure_directories()
    init_db()
    return True


def generate_thread_id() -> str:
    """Generate a unique ID for a new conversation thread."""
    return str(uuid.uuid4())


def set_active_thread_id(thread_id: str) -> None:
    """Store active thread_id in both session state and URL query params."""
    st.session_state["thread_id"] = thread_id
    st.query_params["thread_id"] = thread_id


def get_active_thread_id() -> str:
    """Read active thread_id from URL params, or create a new one."""
    query_thread_id = st.query_params.get("thread_id")

    if query_thread_id:
        clean_id = str(query_thread_id).strip()
        if clean_id:
            st.session_state["thread_id"] = clean_id
            return clean_id

    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = generate_thread_id()

    active_thread_id = str(st.session_state["thread_id"])
    st.query_params["thread_id"] = active_thread_id
    return active_thread_id


def get_selected_model() -> str:
    """Return the validated model stored in Streamlit session state."""
    current_model = st.session_state.get("selected_model", DEFAULT_MODEL)
    validated_model = normalize_model_name(current_model)
    st.session_state["selected_model"] = validated_model
    return validated_model


# ======================== Main App Flow ========================


def run_app() -> None:
    """Configure page, render sidebar & chat area, and handle submitted prompts."""
    # st.set_page_config must be the first Streamlit command
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=APP_ICON,
        layout="centered",
    )

    bootstrap_app()
    active_thread_id = get_active_thread_id()
    selected_model = get_selected_model()

    # Sidebar: new chat, model selector, RAG document upload, chat history
    selected_action, chosen_model = render_sidebar(
        active_thread_id=active_thread_id,
        selected_model=selected_model,
    )
    active_model = normalize_model_name(chosen_model)
    st.session_state["selected_model"] = active_model

    if selected_action == NEW_CHAT_ACTION:
        set_active_thread_id(generate_thread_id())
        st.rerun()

    if selected_action is not None:
        set_active_thread_id(selected_action)
        st.rerun()

    # Minimal top header
    st.caption(f"{APP_ICON} **{APP_NAME}**  •  Model: `{active_model}`")

    # Main chat history OR welcome screen with 4 starter prompt cards
    starter_prompt = render_chat_area(active_thread_id)

    # Keep st.chat_input at top level so it stays pinned to the bottom
    typed_prompt = st.chat_input("Ask ParamGPT anything...")

    active_prompt = typed_prompt or starter_prompt
    if active_prompt and active_prompt.strip():
        handle_user_prompt(
            user_prompt=active_prompt,
            thread_id=active_thread_id,
            model_name=active_model,
        )
