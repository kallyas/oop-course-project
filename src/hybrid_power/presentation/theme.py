"""Visual language of the dashboard: CSS polish and small HTML building blocks.

Colours, font and radii come from ``.streamlit/config.toml``; this module
adds what the theme cannot express (card surfaces, KPI groups, tab styling,
banners); the rules live in ``theme.css`` next to this module. Containers
become cards by giving them a key that starts with ``card`` - Streamlit
exposes every keyed container as ``.st-key-<key>``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from html import escape
from pathlib import Path
from typing import Literal

import streamlit as st

PRIMARY = "#0B4F6C"
INK = "#1B2733"
MUTED = "#5B6B7A"
LINE = "#DCE3E9"

#: Accent per KPI group: cost (primary), fuel & emissions (diesel amber),
#: reliability & renewables (solar green).
GROUP_ACCENTS = {"cost": PRIMARY, "fuel": "#D08A2E", "reliability": "#3E9B5F"}

Tone = Literal["good", "warn", "bad", "neutral"]

_CSS = (Path(__file__).with_name("theme.css")).read_text(encoding="utf-8")


def inject() -> None:
    """Add the dashboard stylesheet to the page."""
    st.html(f"<style>{_CSS}</style>")


def _md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def section(title: str, caption: str | None = None) -> None:
    """Small section heading with an optional inline caption."""
    tail = f"<span>{escape(caption)}</span>" if caption else ""
    _md(f'<div class="hp-section"><b>{escape(title)}</b>{tail}</div>')


def caption(text: str) -> None:
    """Muted one-line caption."""
    _md(f'<p class="hp-caption">{escape(text)}</p>')


def group_label(text: str) -> None:
    """Uppercase label at the top of a KPI group card."""
    _md(f'<div class="hp-group">{escape(text)}</div>')


def chips(items: Iterable[tuple[str, str | None]]) -> None:
    """Row of compact facts; each item is ``(text, dot colour or None)``."""
    parts = []
    for text, colour in items:
        dot = f'<i style="background:{colour}"></i>' if colour else ""
        parts.append(f'<span class="hp-chip">{dot}{text}</span>')
    _md(f'<div class="hp-chips">{"".join(parts)}</div>')


def banner(tag: str, headline: str, detail: str = "", tone: Tone = "good") -> None:
    """Status banner. ``headline`` and ``detail`` may contain trusted inline HTML."""
    extra = f'<div class="hp-detail">{detail}</div>' if detail else ""
    _md(
        f'<div class="hp-banner {tone}"><span class="hp-tag">{escape(tag)}</span>'
        f'<div><div class="hp-head">{headline}</div>{extra}</div></div>'
    )


def empty_state(title: str, text: str, steps: Sequence[tuple[str, str]]) -> None:
    """Dashed placeholder explaining what a panel will show once it has data."""
    cards = "".join(
        f'<div class="hp-step"><small>{i:02d}</small><b>{escape(head)}</b>'
        f"<span>{escape(body)}</span></div>"
        for i, (head, body) in enumerate(steps, start=1)
    )
    _md(
        f'<div class="hp-empty"><h4>{escape(title)}</h4><p>{escape(text)}</p>'
        f'<div class="hp-steps">{cards}</div></div>'
    )


def file_header(name: str, meta: str, description: str) -> None:
    """Name, size line and one-line description of a downloadable file."""
    _md(
        f'<div class="hp-file"><b>{escape(name)}</b><span>{escape(meta)}</span></div>'
        f'<p class="hp-desc">{escape(description)}</p>'
    )


def human_size(n_bytes: int) -> str:
    """``1536`` -> ``"1.5 KB"``."""
    size = float(n_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024 or unit == "MB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} MB"
