"""Movie browsing page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import browse_lib as bl

st.title("Movies")
st.caption("Plume animations and diagnostic clips from the runs already on disk.")

movies = bl.list_movies()
if not movies:
    st.info("No videos or GIFs were found in this repository.")
    st.stop()

top = st.columns([2.2, 1.4, 1.4])
with top[0]:
    query = st.text_input(
        "Search movie paths",
        placeholder="e.g. 2001, m256, paperGPU",
        key="movie_query",
    )
with top[1]:
    kind_label = st.segmented_control(
        "Format",
        ["All", "MP4 / video", "GIF"],
        default="All",
        key="movie_kind",
    )
with top[2]:
    folder = st.selectbox(
        "Folder",
        bl.movie_folders(movies),
        key="movie_folder",
    )

kind = {"All": "All", "MP4 / video": "Video", "GIF": "GIF"}.get(kind_label or "All", "All")
filtered = bl.filter_movies(movies, query, kind, folder)

with st.container(horizontal=True, horizontal_alignment="left"):
    st.caption(f"{len(filtered)} of {len(movies)} movies")
    if st.button("Refresh index", icon=":material/refresh:", key="movie_refresh"):
        st.cache_data.clear()
        st.rerun()

if not filtered:
    st.info("No movie matches those filters.")
    st.stop()

selected_rel = st.selectbox(
    "Movie",
    [r["rel"] for r in filtered],
    key="movie_selected",
)
selected = next(r for r in filtered if r["rel"] == selected_rel)
path = Path(selected["path"])

st.caption(
    f"`{selected_rel}` · {selected['kind']} · {bl.human_size(selected['size'])} · "
    f"modified {bl.human_time(selected['mtime'])}"
)

if selected["kind"] == "Video":
    with st.container(horizontal=True, horizontal_alignment="left"):
        loop = st.checkbox("Loop", value=True, key="movie_loop")
        muted = st.checkbox("Muted", value=True, key="movie_muted")
    mime = "video/webm" if path.suffix.lower() == ".webm" else "video/mp4"
    try:
        st.video(
            str(path),
            format=mime,
            loop=loop,
            muted=muted,
            alt=f"Plume animation {selected_rel}",
        )
    except Exception as exc:
        st.error(f"Could not play this video: {exc}")
else:
    st.image(
        str(path),
        alt=f"Plume animation {selected_rel}",
        width="content",
    )
