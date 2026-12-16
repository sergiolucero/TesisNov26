#!/usr/bin/env python3
"""Tests for the BROWSER Streamlit app.

Pure scanning/filtering logic is tested directly; the four pages are rendered
headlessly with ``st.testing.v1.AppTest`` (no browser, no server).  No
simulation is imported or run.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BROWSER = ROOT / "BROWSER"
if str(BROWSER) not in sys.path:
    sys.path.insert(0, str(BROWSER))

try:
    import streamlit as st  # noqa: F401
    from streamlit.testing.v1 import AppTest

    HAVE_STREAMLIT = True
except Exception:  # streamlit is optional for the rest of the suite
    HAVE_STREAMLIT = False

if HAVE_STREAMLIT:
    import browse_lib as bl

needs_streamlit = unittest.skipUnless(HAVE_STREAMLIT, "streamlit not installed")


@needs_streamlit
class ScanTest(unittest.TestCase):
    def test_pdfs_include_the_articles_and_put_them_first(self):
        pdfs = bl.scan_pdfs()
        rels = [r["rel"] for r in pdfs]
        self.assertIn("ARTICLE2/article.pdf", rels)
        self.assertIn("ARTICLE/article.pdf", rels)
        self.assertEqual(rels[0], "ARTICLE2/article.pdf")
        self.assertIn("Articles & slides", {r["group"] for r in pdfs})

    def test_pdf_filter_by_group_and_query(self):
        pdfs = bl.scan_pdfs()
        thesis = bl.filter_pdfs(pdfs, "", "Thesis")
        self.assertTrue(thesis)
        self.assertTrue(all(r["group"] == "Thesis" for r in thesis))
        hits = bl.filter_pdfs(pdfs, "tesis", "All")
        self.assertTrue(any("tesis" in r["rel"].lower() for r in hits))
        self.assertEqual(len(bl.filter_pdfs(pdfs, "no-such-pdf-xyz", "All")), 0)

    def test_movie_scan_finds_video_and_gif_and_filters(self):
        movies = bl.scan_movies()
        kinds = {r["kind"] for r in movies}
        self.assertIn("GIF", kinds)
        self.assertTrue(any(r["rel"].endswith(".mp4") for r in movies))
        mp4 = bl.filter_movies(movies, kind="Video")
        self.assertTrue(mp4)
        self.assertTrue(all(r["kind"] == "Video" for r in mp4))
        gifs = bl.filter_movies(movies, kind="GIF")
        self.assertTrue(all(r["kind"] == "GIF" for r in gifs))
        folders = bl.movie_folders(movies)
        self.assertEqual(folders[0], "All folders")
        self.assertGreater(len(folders), 1)
        one = bl.filter_movies(movies, folder=folders[1])
        self.assertTrue(one)
        self.assertTrue(all(r["folder"] == folders[1] for r in one))

    def test_code_scan_and_language_group_mapping(self):
        files = bl.scan_code_files()
        rels = {r["rel"] for r in files}
        self.assertIn("SCRIPTS/certify_gpu.py", rels)
        self.assertIn("ARTICLE2/sections/01-problem.tex", rels)
        self.assertEqual(bl.language_for("SCRIPTS/certify_gpu.py"), "python")
        self.assertEqual(bl.group_for("TEX/results_3d.tex"), "LaTeX")
        self.assertEqual(bl.group_for("BROWSER/README.md"), "Prose")
        self.assertEqual(bl.group_for("configs/opt/full3d.yaml"), "Config")
        # hidden paths sort after the normal tree
        self.assertFalse(files[0]["rel"].startswith("."))

    def test_code_filter_by_path_content_and_group(self):
        files = bl.scan_code_files()
        by_path = bl.filter_code_files(files, "certify_gpu", "All")
        self.assertTrue(any(r["rel"] == "SCRIPTS/certify_gpu.py" for r in by_path))
        by_content = bl.filter_code_files(files, "wilson1927probable", "LaTeX")
        self.assertTrue(by_content)
        self.assertTrue(all(r["group"] == "LaTeX" for r in by_content))
        self.assertTrue(any(r["rel"] == "ARTICLE2/refs.bib" for r in by_content))
        py_only = bl.filter_code_files(files, "", "Python")
        self.assertTrue(py_only)
        self.assertTrue(all(r["group"] == "Python" for r in py_only))

    def test_text_display_truncates_by_lines_and_chars(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.py"
            p.write_text("a\nb\nc\nd\ne\n", encoding="utf-8")
            loaded = bl.read_text_for_display(p, max_lines=3, max_chars=1000)
            self.assertTrue(loaded["truncated"])
            self.assertEqual(loaded["total_lines"], 5)
            self.assertEqual(loaded["shown_lines"], 3)
            self.assertEqual(loaded["text"], "a\nb\nc")
            loaded2 = bl.read_text_for_display(p, max_lines=100, max_chars=3)
            self.assertTrue(loaded2["truncated"])
            self.assertEqual(loaded2["text"], "a\nb")

    def test_human_size(self):
        self.assertEqual(bl.human_size(512), "512 B")
        self.assertEqual(bl.human_size(2048), "2.0 KB")
        self.assertEqual(bl.human_size(5 * 1024 * 1024), "5.0 MB")


@needs_streamlit
class PagesTest(unittest.TestCase):
    def test_all_pages_render_and_widgets_work(self):
        at = AppTest.from_file(str(BROWSER / "streamlit_app.py"), default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "Thesis browser")

        at.switch_page("app_pages/pdfs.py").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "PDFs")
        self.assertEqual(at.selectbox(key="pdf_selected").value, "ARTICLE2/article.pdf")
        at.text_input(key="pdf_query").set_value("summary").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertIn("SLIDES/summary.pdf", at.selectbox(key="pdf_selected").options)

        at.switch_page("app_pages/movies.py").run(timeout=30)
        self.assertFalse(at.exception)
        opts = at.selectbox(key="movie_selected").options
        mp4 = next(o for o in opts if o.endswith(".mp4"))
        at.selectbox(key="movie_selected").select(mp4).run(timeout=30)
        self.assertFalse(at.exception)
        gif = next(o for o in opts if o.endswith(".gif"))
        at.selectbox(key="movie_selected").select(gif).run(timeout=30)
        self.assertFalse(at.exception)

        at.switch_page("app_pages/code.py").run(timeout=30)
        self.assertFalse(at.exception)
        at.text_input(key="code_query").set_value("wilson1927probable").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertIn("ARTICLE2/refs.bib", at.selectbox(key="code_selected").options)
        at.selectbox(key="code_selected").select("ARTICLE2/refs.bib").run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(any("refs.bib" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
