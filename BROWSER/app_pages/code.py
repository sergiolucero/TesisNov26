"""Code browsing page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import browse_lib as bl

st.title("Code")
st.caption("Source, LaTeX and configuration files in the repository.")

all_files = bl.list_code_files()
if not all_files:
    st.info("No code or text files were found in this repository.")
    st.stop()

top = st.columns([2.4, 1.6])
with top[0]:
    query = st.text_input(
        "Search paths and contents",
        placeholder="e.g. certify, wilson, make_slide_figs",
        type="search",
        key="code_query",
    )
with top[1]:
    group = st.pills(
        "Type",
        ["All", "Python", "LaTeX", "Prose", "Config", "Shell", "Web"],
        default="All",
        key="code_group",
        required=True,
    )

group = group or "All"
filtered = bl.search_code(query, group)

with st.container(horizontal=True, horizontal_alignment="left"):
    if query.strip():
        st.caption(f"{len(filtered)} matching of {len(all_files)} files")
    else:
        st.caption(f"{len(filtered)} of {len(all_files)} files")
    if st.button("Refresh index", icon=":material/refresh:", key="code_refresh"):
        st.cache_data.clear()
        st.rerun()

if not filtered:
    st.info("No file matches those filters. Content search needs at least two characters.")
    st.stop()

selected_rel = st.selectbox(
    "File",
    [r["rel"] for r in filtered],
    key="code_selected",
)
selected = next(r for r in filtered if r["rel"] == selected_rel)
path = Path(selected["path"])
loaded = bl.load_code_text(str(path))

head = st.columns([3.2, 1.0, 1.0])
with head[0]:
    st.markdown(f"**`{selected_rel}`**")
    st.caption(
        f"{bl.human_size(selected['size'])} · {loaded['total_lines']} lines · "
        f"{selected['language']} · {selected['group']}"
    )
with head[1]:
    wrap = st.checkbox("Wrap lines", value=False, key="code_wrap")
with head[2]:
    st.download_button(
        "Download",
        data=bl.load_bytes(str(path)),
        file_name=path.name,
        mime="text/plain",
        icon=":material/download:",
        key="code_download",
    )

if loaded["truncated"]:
    st.warning(
        f"Showing {loaded['shown_lines']} of {loaded['total_lines']} lines "
        f"(at most {bl.DEFAULT_MAX_LINES} lines / {bl.human_size(bl.DEFAULT_MAX_CHARS)}). "
        "Use Download for the complete file."
    )

st.code(
    loaded["text"] or "(empty or binary file)",
    language=selected["language"],
    line_numbers=True,
    wrap_lines=wrap,
)
