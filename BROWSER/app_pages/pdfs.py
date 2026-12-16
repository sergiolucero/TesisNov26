"""PDF browsing page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import browse_lib as bl

st.title("PDFs")
st.caption("Articles, slides and thesis chapters, read inline.")

pdfs = bl.list_pdfs()
if not pdfs:
    st.info("No PDF files were found in this repository.")
    st.stop()

with st.container(horizontal=True, horizontal_alignment="left"):
    query = st.text_input(
        "Search PDF paths",
        placeholder="e.g. article, tesis, slides",
        key="pdf_query",
        width=280,
    )
    group = st.pills(
        "Group",
        ["All", "Articles & slides", "Thesis", "Other"],
        default="All",
        key="pdf_group",
        required=True,
    )
    if st.button("Refresh index", icon=":material/refresh:", key="pdf_refresh"):
        st.cache_data.clear()
        st.rerun()

group = group or "All"
filtered = bl.filter_pdfs(pdfs, query, group)

if not filtered:
    st.info("No PDF matches those filters.")
    st.stop()

selected_rel = st.selectbox(
    "Document",
    [r["rel"] for r in filtered],
    format_func=lambda rel: rel,
    key="pdf_selected",
)
selected = next(r for r in filtered if r["rel"] == selected_rel)
path = Path(selected["path"])

with st.container(horizontal=True, horizontal_alignment="left"):
    st.caption(
        f"`{selected_rel}` · {bl.human_size(selected['size'])} · "
        f"modified {bl.human_time(selected['mtime'])}"
    )

st.download_button(
    "Download PDF",
    data=bl.load_bytes(str(path)),
    file_name=path.name,
    mime="application/pdf",
    icon=":material/download:",
    key="pdf_download",
)

try:
    st.pdf(str(path), height=820, alt=f"PDF viewer showing {selected_rel}")
except Exception as exc:  # missing streamlit-pdf component or unreadable file
    st.error(
        "The inline PDF viewer is not available "
        "(`pip install streamlit-pdf`). Use the download button above. "
        f"Details: {exc}"
    )
