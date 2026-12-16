"""Entry point for the thesis browser.

Run from the repository root with::

    streamlit run BROWSER/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

st.set_page_config(
    page_title="Thesis browser",
    page_icon=":material/library_books:",
    layout="wide",
)

pages = [
    st.Page(BASE / "app_pages" / "overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page(BASE / "app_pages" / "pdfs.py", title="PDFs", icon=":material/picture_as_pdf:"),
    st.Page(BASE / "app_pages" / "movies.py", title="Movies", icon=":material/movie:"),
    st.Page(BASE / "app_pages" / "code.py", title="Code", icon=":material/code:"),
]

st.navigation(pages).run()
