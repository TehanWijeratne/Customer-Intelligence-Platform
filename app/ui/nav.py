"""Links between pages.

`streamlit_app.main()` registers each page here when it builds the navigation, so a
view can link to another page by its page ID (`paths.OVERVIEW`, `paths.DATA`, ...)
without importing the entry file. When a view runs on its own (in the tests), no pages
are registered and the link is shown as plain text instead.
"""

from __future__ import annotations

import streamlit as st

PAGES: dict[str, object] = {}

# Page IDs and the names shown in the menu (kept in step with each view's TITLE by a test).
TITLES = {
    "overview": "Executive Overview",
    "data_intelligence": "Data Intelligence",
    "model_performance": "Model Performance",
    "explainability": "Model Explainability",
    "comparison": "Experiment A vs B",
    "prediction_lab": "Prediction Laboratory",
    "methodology": "Methodology & Limitations",
}


def register(page_id: str, page) -> None:
    PAGES[page_id] = page


def link(page_id: str, label: str | None = None) -> None:
    """A link to another page of the app, e.g. 'See Model Performance'."""
    label = label or f"See {TITLES[page_id]}"
    page = PAGES.get(page_id)
    if page is None:
        st.markdown(f"→ {label}")
        return
    st.page_link(page, label=label, icon=":material/arrow_forward:")
