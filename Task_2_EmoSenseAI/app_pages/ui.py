"""Shared UI helpers for EmoSense pages."""

from __future__ import annotations

import streamlit as st


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def status_card(label: str, value: str, icon: str) -> None:
    with st.container(border=True):
        st.markdown(f":material/{icon}:")
        st.metric(label, value)


def empty_status(title: str, detail: str) -> None:
    st.info(detail, title=title)
