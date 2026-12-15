"""Small Streamlit helpers shared by the pages."""

from __future__ import annotations

import streamlit as st


def pills(where, label: str, options: list, *, key: str, default, **kwargs):
    """A segmented control that always has one option selected.

    Streamlit's segmented control un-selects an option when it is clicked a second
    time. For tabs and settings that reads as "the button didn't work", so a second
    click simply keeps the current choice.
    """
    last = f"_last_{key}"
    st.session_state.setdefault(key, default)

    def keep() -> None:
        if st.session_state.get(key) is None:
            st.session_state[key] = st.session_state.get(last, default)

    value = where.segmented_control(label, options, key=key, on_change=keep, **kwargs)
    if value is None:
        value = st.session_state.get(last, default)
    st.session_state[last] = value
    return value
