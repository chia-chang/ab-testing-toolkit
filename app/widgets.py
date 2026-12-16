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


def field_error(where, text: str) -> None:
    """A short red note right under the box that needs fixing."""
    import html
    where.html(f'<div class="ab field-err" role="alert"><span class="ms" aria-hidden="true">error</span>'
               f'{html.escape(text)}</div>')


def highlight(keys: list[str]) -> None:
    """Outline the input boxes (by widget key) that need fixing."""
    if not keys:
        return
    sel = ", ".join(
        f".st-key-{k} [data-testid='stNumberInputContainer'], .st-key-{k} [data-testid='stTextInputRootElement']"
        for k in keys
    )
    inner = ", ".join(f".st-key-{k} input" for k in keys)
    st.html(f"<style>{sel} {{ border: 2px solid #a3625b !important; background: #f4e1dd !important; "
            f"border-radius: 10px; }} {inner} {{ background: #f4e1dd !important; color: #8a453d !important; }}</style>")


def fix_summary(items: list[str]) -> str:
    """Title and one-line body for the card that replaces the answer while inputs are invalid."""
    n = len(items)
    title = "Fix the highlighted box above." if n == 1 else f"Fix the {n} highlighted boxes above."
    return title, " · ".join(items)
