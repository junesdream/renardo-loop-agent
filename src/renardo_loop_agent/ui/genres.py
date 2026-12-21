"""The start screen's style overview: "What do you want to make?" with one card per style.

The styles, descriptions and typical BPM come from core/ui_defaults.style_overview() (the
arrangement templates, which must match the sound library's STYLES), so there is no second list.
`overview` only draws the cards and returns the style whose button was clicked in this run; what a
click does is up to the page: loop mode sends a starter prompt, arrangement mode preselects the
style in the form.
"""

from __future__ import annotations

import streamlit as st

from renardo_loop_agent.core import ui_defaults

HEADING = "What do you want to make?"
COLUMNS = 3


def overview(*, button_label: str, selected: str | None = None, disabled: bool = False) -> str | None:
    """Draw the style cards; returns the clicked style (or None). `selected` is highlighted."""
    st.subheader(HEADING)
    styles = ui_defaults.style_overview()
    picked: str | None = None
    for start in range(0, len(styles), COLUMNS):
        row = styles[start : start + COLUMNS]
        for column, info in zip(st.columns(COLUMNS), row, strict=False):
            with column, st.container(border=True):
                st.markdown(f"**{info.label}**")
                st.caption(info.description)
                st.caption(f"typically {info.bpm} BPM")
                clicked = st.button(
                    button_label,
                    key=f"genre_{info.name}",
                    type="primary" if info.name == selected else "secondary",
                    disabled=disabled,
                    width="stretch",
                )
                if clicked:
                    picked = info.name
    return picked
