"""Customer Intelligence Platform: entry point.

Run from the repository root:
    streamlit run app/streamlit_app.py

The app reads saved research outputs from reports/ and never writes to reports/,
models/ or data/. The research code in src/churn is imported, never changed.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `app` and the research package `churn` importable, the same way scripts/ and
# tests/conftest.py do it. Needed later for unpickling the saved models.
_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import streamlit as st  # noqa: E402

from app.ui import nav, theme  # noqa: E402
from app.views import (comparison, data_intelligence, explainability,  # noqa: E402
                       methodology, model_performance, overview, prediction_lab)

APP_TITLE = "Customer Intelligence Platform"
APP_SUBTITLE = "Customer Churn Prediction & Explainability"
FOOTER = "Synthetic Kaggle dataset · research demo"


def _safe(render, title: str):
    """Run a page; show a short message instead of a stack trace if it fails."""
    def run() -> None:
        try:
            render()
        except Exception as err:  # noqa: BLE001 - page-level guard (architecture 3.6)
            st.error(f"Something went wrong while showing “{title}”. The other pages "
                     "still work.", icon=":material/error:")
            with st.expander("Details"):
                st.code(error_details(err), language=None)
    return run


def error_details(err: Exception) -> str:
    """The error type and message, with the folder the app runs from replaced by
    <project>: an OS error message names the full path of a file, and a public page
    shouldn't show where the app is installed."""
    text = f"{type(err).__name__}: {err}"
    for root in sorted({str(_ROOT), _ROOT.as_posix(), str(_ROOT).replace("\\", "\\\\")},
                       key=len, reverse=True):
        text = text.replace(root, "<project>")
    return text


def _page(module, url_path: str, icon: str, default: bool = False) -> st.Page:
    page = st.Page(_safe(module.render, module.TITLE), title=module.TITLE,
                   url_path=url_path, icon=icon, default=default)
    nav.register(module.__name__.rsplit(".", 1)[-1], page)   # for links between pages
    return page


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":material/insights:",
                       layout="wide", initial_sidebar_state="auto")
    theme.register_plotly_template()
    st.markdown(theme.PAGE_CSS, unsafe_allow_html=True)

    pages = {
        "Overview": [_page(overview, "overview", ":material/dashboard:", default=True)],
        "Research": [
            _page(data_intelligence, "data", ":material/table_chart:"),
            _page(model_performance, "performance", ":material/speed:"),
            _page(explainability, "explainability", ":material/psychology:"),
            _page(comparison, "a-vs-b", ":material/compare_arrows:"),
        ],
        "Laboratory": [_page(prediction_lab, "laboratory", ":material/science:")],
        "About": [_page(methodology, "methodology", ":material/menu_book:")],
    }

    # The built-in menu is hidden and drawn below with st.page_link, so the app title
    # can sit above it and the dataset line below it (st.navigation always draws its
    # menu first in the sidebar).
    current = st.navigation(pages, position="hidden")

    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        st.markdown(f'<div class="cip-sidebar-subtitle">{APP_SUBTITLE}</div>',
                    unsafe_allow_html=True)
        for group, group_pages in pages.items():
            st.markdown(f'<div class="cip-nav-group">{group}</div>', unsafe_allow_html=True)
            for page in group_pages:
                st.page_link(page)
        st.divider()
        st.markdown(f'<div class="cip-sidebar-footer">{FOOTER}</div>',
                    unsafe_allow_html=True)

    current.run()


# `streamlit run` executes this file as __main__; importing it (in tests) does not start
# the app.
if __name__ == "__main__":
    main()
