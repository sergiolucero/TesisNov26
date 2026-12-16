# BROWSER — local read-only browser for the thesis artifacts

A small Streamlit app for navigating what is already on disk:

- **PDFs** — articles, slides and thesis chapters rendered inline with `st.pdf`
- **Movies** — `.mp4`/`.webm` plume animations (native player) and `.gif` clips
- **Code** — Python, LaTeX, Markdown, configs and scripts, with path/content
  search, syntax highlighting, line numbers and download

It scans the repository at runtime and caches the index for 60 seconds. It is
read-only and never imports the simulator or runs a simulation (AGENTS.md rule 0).

## Run

From the repository root:

```bash
pip install -r BROWSER/requirements.txt   # streamlit + streamlit-pdf (needed by st.pdf)
streamlit run BROWSER/streamlit_app.py
```

Streamlit prints the local URL (normally http://localhost:8501). Use the
**Refresh file index** button on any page after new artifacts appear.

## Layout

| Path | Purpose |
|---|---|
| `streamlit_app.py` | Entry point and `st.navigation` menu |
| `app_pages/overview.py` | Counts and entry points |
| `app_pages/pdfs.py` | PDF picker and inline viewer |
| `app_pages/movies.py` | Movie filters and player |
| `app_pages/code.py` | Code search and viewer |
| `browse_lib.py` | Pure scanning/filtering helpers and cached wrappers |
| `requirements.txt` | App dependencies |

Tests live in `tests/test_browser_app.py`.
