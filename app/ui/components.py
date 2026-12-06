"""Page building blocks used by every view.

All text placed inside HTML is escaped. Numbers and wording come from the caller; this
module only lays them out.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from app.core import artefacts, evidence, paths
from app.ui import theme


def page_header(title: str, purpose: str) -> None:
    st.title(title)
    if purpose:
        st.markdown(purpose)


def evidence_badge_html(code: str) -> str:
    lab = evidence.label(code)
    tip = html.escape(f"{lab.name}: {lab.meaning}", quote=True)
    return (f'<span class="cip-badge" title="{tip}" aria-label="{tip}">'
            f"{html.escape(lab.code)}</span>")


def evidence_badge(code: str, text: str = "") -> None:
    """Badge plus optional text on one line, e.g. [M] describes the model, not customers."""
    st.markdown(f"{evidence_badge_html(code)}{html.escape(text)}", unsafe_allow_html=True)


def experiment_tag_html(exp: str) -> str:
    e = paths.EXPERIMENTS[exp]
    colour = theme.EXPERIMENT_TEXT_COLOUR[exp]
    return (f'<span class="cip-tag" style="color:{colour}">'
            f"{html.escape(e['label'])} ({html.escape(e['source'])})</span>")


def notice(text: str) -> None:
    """The one notice style: the Laboratory notice and page-level caveats."""
    st.markdown(f'<div class="cip-notice" role="note">{html.escape(text)}</div>',
                unsafe_allow_html=True)


def source_line(*sources: str) -> None:
    """'Source: reports/...' under a chart or table."""
    if not sources:
        return
    label = "Source" if len(sources) == 1 else "Sources"
    items = ", ".join(f"<code>{html.escape(s)}</code>" for s in sources)
    st.markdown(f'<div class="cip-source">{label}: {items}</div>', unsafe_allow_html=True)


def unavailable(err: artefacts.ArtefactError) -> None:
    """Panel shown instead of a chart or table whose saved output can't be used."""
    st.warning(str(err), icon=":material/report:")


def metric_card(label: str, value: str, sub: str = "", exp: str | None = None) -> None:
    """Label, value, optional sub-line and experiment tag. No up/down arrows."""
    with st.container(border=True):
        if exp:
            st.markdown(experiment_tag_html(exp), unsafe_allow_html=True)
        st.metric(label, value)
        if sub:
            st.caption(sub)


def stat(label: str, value: str, sub: str = "") -> None:
    """A number with its label and a muted sub-line, for use inside a card.

    Plain HTML rather than st.metric, so a long value wraps instead of being cut off
    in a narrow column.
    """
    sub_html = f'<div class="cip-stat-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="cip-stat"><div class="cip-stat-label">{html.escape(label)}</div>'
                f'<div class="cip-stat-value cip-num">{html.escape(value)}</div>{sub_html}'
                "</div>", unsafe_allow_html=True)


def sources(*paths_: str) -> None:
    """Several source files, folded away under one line (used in cards)."""
    paths_ = tuple(dict.fromkeys(paths_))
    with st.expander(f"Sources ({len(paths_)} files)"):
        st.markdown("\n".join(f"- `{p}`" for p in paths_))


def experiment_heading(exp: str) -> None:
    st.markdown(f'<div class="cip-exp-heading">{experiment_tag_html(exp)}</div>',
                unsafe_allow_html=True)


def labelled(code: str, title: str, body: str = "") -> None:
    """A badge and a bold title on one line, then optional Markdown text.

    Used for findings, hypotheses and limitations, so every claim carries its label.
    """
    st.markdown(f'<div class="cip-claim">{evidence_badge_html(code)}'
                f"<strong>{html.escape(title)}</strong></div>", unsafe_allow_html=True)
    if body:
        st.markdown(body)


def guarded(render, *args) -> None:
    """Run one block of a page; if a saved number it needs is missing or contradicted,
    show the 'not available' panel instead of that block only.

    Blocks read all their facts before drawing anything, so a failure never leaves half
    a block on the page.
    """
    try:
        render(*args)
    except artefacts.ArtefactError as err:
        unavailable(err)


def figure_frame(artefact_id: str, exp: str | None, title: str, how_to_read: str,
                 alt: str) -> None:
    """A saved PNG with title, one-line reading note, alt text and source line.

    The alt text says what the image is; the visible note under it says how to read it.
    The image gets no caption of its own, so a screen reader doesn't hear the alt text
    twice.
    """
    st.subheader(title)
    try:
        fig = artefacts.figure(artefact_id, exp)
    except artefacts.ArtefactError as err:
        unavailable(err)
        return
    st.image(fig.data, alt=alt, width="stretch")
    st.caption(how_to_read)
    source_line(fig.source)


def planned_page(page_id: str, step: str, planned: list[str]) -> None:
    """Placeholder body used until a page is built (Phase 6.1).

    Shows what the page will contain and whether each saved output it needs is present
    and passes its checks. Nothing from the research is presented yet.
    """
    st.info(f"This page is a placeholder. Its content is built in step {step}.",
            icon=":material/construction:")
    st.markdown("**Planned content**")
    st.markdown("\n".join(f"- {item}" for item in planned))

    results = artefacts.check_all(page_id)
    if not results:
        return
    ok = sum(r.ok for r in results)
    st.markdown("**Saved outputs this page will read**")
    st.caption(f"{ok} of {len(results)} present and passing their checks "
               "(file type, required columns or keys, no identifiers).")
    table = pd.DataFrame({
        "Output": [r.source for r in results],
        "Status": ["OK" if r.ok else "Problem" for r in results],
        "Detail": [r.problem for r in results],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    for r in results:
        if not r.ok:
            st.warning(r.problem, icon=":material/report:")
