"""Shared scanning, filtering and reading helpers for the thesis browser app.

The app is a read-only viewer over files already on disk (PDFs, plume movies and
source code).  It never imports the simulator or runs a job, so it is safe to use
on the laptop while Colab owns the GPU (AGENTS.md rule 0).

Pure functions take an explicit ``root`` and are unit-testable without Streamlit;
the cached wrappers at the bottom are what the pages call.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

# Directories that never hold anything we want to list.
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ipynb_checkpoints",
}

# Generated / archival trees that are large and not source code.
CODE_SKIP_DIRS = SKIP_DIRS | {
    "out",
    "out3d_colab",
    "runs",
    "ZIPS",
    "site",
    "TEX/build",
    "ARTICLE/figs",
    "ARTICLE2/figs",
    "SLIDES/figs",
}

PDF_PREFERENCE = [
    "ARTICLE2/article.pdf",
    "ARTICLE/article.pdf",
    "SLIDES/summary.pdf",
    "TEX/build/tesis.pdf",
    "TEX/tesis.pdf",
]

VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".m4v"}
GIF_SUFFIXES = {".gif"}

EXT_LANGUAGE = {
    ".py": "python",
    ".pyw": "python",
    ".tex": "latex",
    ".bib": "latex",
    ".md": "markdown",
    ".txt": "text",
    ".sh": "bash",
    ".bat": "batch",
    ".cmd": "batch",
    ".ps1": "powershell",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".hujson": "json",
    ".ipynb": "json",
    ".html": "html",
    ".htm": "html",
    ".js": "javascript",
    ".css": "css",
    ".xml": "xml",
    ".csv": "text",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".dockerfile": "dockerfile",
}

SPECIAL_NAMES = {
    "Dockerfile": "dockerfile",
    "Dockerfile.cpu": "dockerfile",
    "Dockerfile.gpu": "dockerfile",
    "Makefile": "makefile",
    "AGENTS.md": "markdown",
    "CLAUDE.md": "markdown",
}

MAX_CODE_BYTES = 1_500_000
DEFAULT_MAX_LINES = 1200
DEFAULT_MAX_CHARS = 250_000


def human_size(n: int) -> str:
    """Format a byte count compactly (B, KB, MB, GB)."""
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def human_time(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _is_skipped(rel_posix: str, skip_dirs: set[str]) -> bool:
    parts = rel_posix.split("/")
    for i in range(1, len(parts)):
        prefix = "/".join(parts[:i])
        if prefix in skip_dirs or parts[i - 1] in skip_dirs:
            return True
    return False


def _walk_files(root: Path, skip_dirs: set[str]):
    """Yield absolute file paths under ``root``, pruning skipped directories."""
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        if rel_dir == ".":
            rel_dir = ""
        kept = []
        for d in dirnames:
            child_rel = f"{rel_dir}/{d}" if rel_dir else d
            if d in skip_dirs or child_rel in skip_dirs:
                continue
            kept.append(d)
        dirnames[:] = kept
        for name in sorted(filenames):
            yield Path(dirpath) / name


def _entry(root: Path, path: Path) -> dict:
    stat = path.stat()
    rel = path.relative_to(root).as_posix()
    return {
        "rel": rel,
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }


# --------------------------------------------------------------------------
# PDFs
# --------------------------------------------------------------------------

def pdf_group(rel: str) -> str:
    if rel.startswith(("ARTICLE/", "ARTICLE2/", "SLIDES/")):
        return "Articles & slides"
    if rel.startswith("TEX/"):
        return "Thesis"
    return "Other"


def scan_pdfs(root: Path = ROOT) -> list[dict]:
    rows = []
    for path in _walk_files(root, SKIP_DIRS):
        if path.suffix.lower() != ".pdf":
            continue
        rows.append(_entry(root, path))
    prefs = {rel: i for i, rel in enumerate(PDF_PREFERENCE)}
    rows.sort(key=lambda r: (prefs.get(r["rel"], len(prefs)), r["rel"].lower()))
    for r in rows:
        r["group"] = pdf_group(r["rel"])
    return rows


def filter_pdfs(pdfs: list[dict], query: str = "", group: str = "All") -> list[dict]:
    q = query.strip().lower()
    out = []
    for r in pdfs:
        if group != "All" and r["group"] != group:
            continue
        if q and q not in r["rel"].lower():
            continue
        out.append(r)
    return out


# --------------------------------------------------------------------------
# Movies
# --------------------------------------------------------------------------

def scan_movies(root: Path = ROOT) -> list[dict]:
    rows = []
    for path in _walk_files(root, SKIP_DIRS):
        suffix = path.suffix.lower()
        if suffix in VIDEO_SUFFIXES:
            kind = "Video"
        elif suffix in GIF_SUFFIXES:
            kind = "GIF"
        else:
            continue
        row = _entry(root, path)
        row["kind"] = kind
        row["folder"] = Path(row["rel"]).parent.as_posix()
        rows.append(row)
    rows.sort(key=lambda r: (r["folder"].lower(), r["rel"].lower()))
    return rows


def filter_movies(
    movies: list[dict],
    query: str = "",
    kind: str = "All",
    folder: str = "All folders",
) -> list[dict]:
    q = query.strip().lower()
    out = []
    for r in movies:
        if kind != "All" and r["kind"] != kind:
            continue
        if folder != "All folders" and r["folder"] != folder:
            continue
        if q and q not in r["rel"].lower():
            continue
        out.append(r)
    return out


def movie_folders(movies: list[dict]) -> list[str]:
    return ["All folders"] + sorted({r["folder"] for r in movies}, key=str.lower)


# --------------------------------------------------------------------------
# Code / text
# --------------------------------------------------------------------------

def language_for(rel: str) -> str:
    name = Path(rel).name
    if name in SPECIAL_NAMES:
        return SPECIAL_NAMES[name]
    suffix = Path(rel).suffix.lower()
    return EXT_LANGUAGE.get(suffix, "text")


def group_for(rel: str) -> str:
    lang = language_for(rel)
    if lang == "python":
        return "Python"
    if lang == "latex":
        return "LaTeX"
    if lang in ("markdown", "text"):
        return "Prose"
    if lang == "bash":
        return "Shell"
    if lang in ("json", "yaml", "toml", "batch", "powershell", "dockerfile", "makefile", "xml"):
        return "Config"
    if lang in ("html", "javascript", "css"):
        return "Web"
    return "Other"


def scan_code_files(root: Path = ROOT) -> list[dict]:
    rows = []
    for path in _walk_files(root, CODE_SKIP_DIRS):
        if path.name in SPECIAL_NAMES:
            pass
        elif path.suffix.lower() not in EXT_LANGUAGE:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        if stat.st_size > MAX_CODE_BYTES:
            continue
        row = _entry(root, path)
        row["language"] = language_for(row["rel"])
        row["group"] = group_for(row["rel"])
        rows.append(row)
    rows.sort(key=lambda r: (r["rel"].startswith("."), r["rel"].lower()))
    return rows


def read_text_raw(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    if b"\x00" in raw[:4096]:
        return ""
    return raw.decode("utf-8", errors="replace")


def filter_code_files(
    files: list[dict],
    query: str = "",
    group: str = "All",
) -> list[dict]:
    q = query.strip().lower()
    out = []
    for r in files:
        if group != "All" and r["group"] != group:
            continue
        if not q:
            out.append(r)
            continue
        if q in r["rel"].lower():
            out.append(r)
            continue
        # Content search for queries of two or more characters.
        if len(q) >= 2:
            text = read_text_raw(r["path"]).lower()
            if q in text:
                out.append(r)
    return out


def read_text_for_display(
    path: str | Path,
    max_lines: int = DEFAULT_MAX_LINES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> dict:
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines()
    total_lines = len(lines)
    truncated = False
    if total_lines > max_lines:
        lines = lines[:max_lines]
        truncated = True
    shown = "\n".join(lines)
    if len(shown) > max_chars:
        shown = shown[:max_chars]
        truncated = True
    return {
        "text": shown,
        "truncated": truncated,
        "total_lines": total_lines,
        "shown_lines": len(lines),
        "size": len(raw),
    }


# --------------------------------------------------------------------------
# Cached wrappers used by the pages
# --------------------------------------------------------------------------

@st.cache_data(ttl=60, show_spinner=False)
def list_pdfs() -> list[dict]:
    return scan_pdfs()


@st.cache_data(ttl=60, show_spinner=False)
def list_movies() -> list[dict]:
    return scan_movies()


@st.cache_data(ttl=60, show_spinner=False)
def list_code_files() -> list[dict]:
    return scan_code_files()


@st.cache_data(ttl=60, show_spinner=False)
def search_code(query: str, group: str) -> list[dict]:
    return filter_code_files(scan_code_files(), query, group)


@st.cache_data(ttl=60, show_spinner=False)
def load_code_text(path: str) -> dict:
    return read_text_for_display(path)


@st.cache_data(ttl=60, show_spinner=False)
def load_bytes(path: str) -> bytes:
    return Path(path).read_bytes()
