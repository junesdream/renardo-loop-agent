"""Login / sign-up screen before the app, and the logout button in the sidebar.

st.session_state.user_id holds the logged-in user. It is only ever set here, from auth.verify()
or auth.register(); every per-user call in the app (memory, sessions, searches) uses it.
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from renardo_loop_agent.core import auth

PASSWORDS_DIFFER = "The passwords do not match."
LOGIN_FAILED = "Unknown user name or wrong password."


def current_user() -> str | None:
    """The logged-in user_id, or None."""
    return st.session_state.get("user_id")


def _log_in(user_id: str) -> None:
    st.session_state.user_id = user_id
    st.session_state.login_error = None
    st.rerun()


def login_screen() -> None:
    """Log in or sign up; reruns into the app once a user is logged in."""
    st.title("Renardo Loop Agent")
    st.caption("Log in to keep your loops, taste and sessions separate from other users.")
    login_tab, signup_tab = st.tabs(["Log in", "Sign up"])
    with login_tab:
        name = st.text_input("User name", key="login_name")
        password = st.text_input("Password", type="password", key="login_password")
        if st.button("Log in", key="login_button", type="primary"):
            user_id = auth.verify(name, password)
            if user_id is None:
                st.session_state.login_error = LOGIN_FAILED
            else:
                _log_in(user_id)
    with signup_tab:
        new_name = st.text_input("User name", key="signup_name", help=auth.INVALID_NAME)
        new_password = st.text_input("Password", type="password", key="signup_password")
        repeat = st.text_input("Repeat password", type="password", key="signup_password2")
        if st.button("Sign up", key="signup_button"):
            if new_password != repeat:
                st.session_state.login_error = PASSWORDS_DIFFER
            else:
                try:
                    _log_in(auth.register(new_name, new_password))
                except auth.AuthError as exc:
                    st.session_state.login_error = str(exc)
    if st.session_state.get("login_error"):
        st.error(st.session_state.login_error)


def logout_section(before_logout: Callable[[], None]) -> None:
    """'Logged in as <name>' and Log out (in the sidebar). before_logout stops the music; then
    the whole browser session state is cleared, so nothing of this user stays on the page."""
    st.caption(f"Logged in as **{current_user()}**")
    if st.button("Log out", key="logout", width="stretch"):
        before_logout()
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
