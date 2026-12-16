"""Overview page: counts and entry points for the browser."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import browse_lib as bl

st.title("Thesis browser")
st.caption(
    "Read-only view over the PDFs, plume movies and source code already on disk. "
    "Nothing here runs a simulation."
)

pdfs = bl.list_pdfs()
movies = bl.list_movies()
code = bl.list_code_files()

cols = st.columns(3)
with cols[0]:
    with st.container(border=True):
        st.metric("PDFs", len(pdfs))
        st.caption("Articles, slides and thesis chapters")
with cols[1]:
    with st.container(border=True):
        st.metric("Movies", len(movies))
        st.caption(
            f"{sum(1 for m in movies if m['kind'] == 'Video')} video, "
            f"{sum(1 for m in movies if m['kind'] == 'GIF')} GIF"
        )
with cols[2]:
    with st.container(border=True):
        st.metric("Code and text files", len(code))
        st.caption("Python, LaTeX, Markdown, configs and scripts")

st.markdown("#### Where to go")
st.markdown(
    "- **PDFs** — pick a document and read it inline; articles and slides are "
    "listed before the thesis chapters.\n"
    "- **Movies** — filter by run folder or format and play the 3-D plume "
    "animations.\n"
    "- **Code** — search paths and contents, then view a file with syntax "
    "highlighting and line numbers."
)

if st.button("Refresh file index", icon=":material/refresh:"):
    st.cache_data.clear()
    st.rerun()
