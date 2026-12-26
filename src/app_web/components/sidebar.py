
"""Sidebar navigation, article search, and optional authentication."""

import streamlit as st

from src.app_web.components.search_panel import render_search_panel
from src.services.auth_service import sign_in, sign_out


def _get_user_name(user) -> str:
    """Return the authenticated user's display name."""

    metadata = getattr(user, "user_metadata", None) or {}

    if isinstance(user, dict):
        metadata = user.get("user_metadata") or {}
        email = user.get("email")
    else:
        email = getattr(user, "email", None)

    if isinstance(metadata, dict):
        name = metadata.get("full_name") or metadata.get("name")
        if name:
            return name

    return email or "Authenticated user"


def render_auth_section() -> None:
    """Render optional login/logout controls."""

    st.markdown("# 🧠 wikiBOT")
    st.caption("Your Wikipedia research assistant")
    st.markdown("### 👤 Account")

    user = st.session_state.get("supabase_user")

    if user:
        st.markdown(f"**{_get_user_name(user)}**")
        st.caption("Logged in")

        if st.button(
            "Logout",
            key="logout_button",
            use_container_width=True,
        ):
            try:
                client = st.session_state.get("supabase_client")

                if client:
                    sign_out(client)

                st.session_state.pop("supabase_client", None)
                st.session_state.pop("supabase_user", None)

                # Prevent conversations from carrying across
                # authentication states.
                st.session_state.messages = []
                st.session_state.active_chat_id = None

                st.rerun()

            except Exception as error:
                st.error(f"Could not log out: {error}")

    else:
        if not st.session_state.get("show_login_form", False):
            st.markdown(
                """
                <style>
                div.stButton > button[kind="primary"] {
                    background-color: #2563EB;
                    color: white;
                    border: 1px solid #2563EB;
                }

                div.stButton > button[kind="primary"]:hover {
                    background-color: #1D4ED8;
                    border-color: #1D4ED8;
                    color: white;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "Login",
                key="login_button",
                type="primary",
                use_container_width=True,
            ):
                st.session_state.show_login_form = True
                st.rerun()

        else:
            with st.form("login_form"):
                email = st.text_input(
                    "Email",
                    placeholder="Enter your email",
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                )

                col1, col2 = st.columns(2)

                with col1:
                    submitted = st.form_submit_button(
                        "Login",
                        type="primary",
                        use_container_width=True,
                    )

                with col2:
                    cancelled = st.form_submit_button(
                        "Cancel",
                        use_container_width=True,
                    )

            if cancelled:
                st.session_state.show_login_form = False
                st.rerun()

            if submitted:
                if not email.strip() or not password:
                    st.error("Please enter both email and password.")
                else:
                    try:
                        client, authenticated_user = sign_in(
                            email=email,
                            password=password,
                        )

                        st.session_state.supabase_client = client
                        st.session_state.supabase_user = authenticated_user

                        st.session_state.show_login_form = False

                        # Anonymous conversations must not become
                        # part of the authenticated user's history.
                        st.session_state.messages = []
                        st.session_state.active_chat_id = None

                        st.rerun()

                    except Exception:
                        st.error(
                            "Login failed. Please check your credentials "
                            "or invitation status."
                        )


def render_sidebar(
    search_function,
    recent_searches: list[str],
) -> str | None:
    """Render the sidebar and return the selected article title."""

    with st.sidebar:

        st.divider()

        selected_article = render_search_panel(
            search_function=search_function,
            recent_searches=recent_searches,
        )

    return selected_article
