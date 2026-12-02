"""Movie gallery for the 3D groundwater-remediation runs.

Auto-discovers every ``out3d_colab/**/movies`` directory produced by
``full3D_colab_run.py`` and renders the plume movies, contact snapshots,
figures and metrics in a browsable page.

Run with:  streamlit run movies_gallery.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
RUNS_ROOT = ROOT / "out3d_colab"

CATEGORY_COLORS = {
    "2001 compliance": "green",
    "level3": "violet",
    "smoke / probe": "orange",
    "certify": "blue",
    "other": "gray",
}


# ---------------------------------------------------------------------------
# data layer
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30, show_spinner="Scanning out3d_colab for runs...")
def scan_runs() -> list[dict]:
    """One dict per run directory that has (or should have) a movies/ dir."""
    runs: list[dict] = []
    for dirpath, _dirnames, filenames in os.walk(RUNS_ROOT):
        if Path(dirpath).name != "movies":
            continue
        run_dir = Path(dirpath).parent
        rel = run_dir.relative_to(RUNS_ROOT).as_posix()
        entries = set(filenames)

        run = {
            "rel": rel,
            "name": run_dir.name,
            "mtime": os.path.getmtime(dirpath),
            "mp4": str(run_dir / "movies" / "plume3d.mp4") if "plume3d.mp4" in entries else None,
            "gif": str(run_dir / "movies" / "plume3d.gif") if "plume3d.gif" in entries else None,
            "contact": str(run_dir / "movies" / "plume3d_contact.png")
            if "plume3d_contact.png" in entries else None,
            "error": None,
            "n_frames": None,
            "figures": [],
            "metrics": None,
            "detached": None,
        }
        if "movie3d_error.txt" in entries:
            try:
                run["error"] = (run_dir / "movies" / "movie3d_error.txt").read_text().strip()
            except OSError:
                run["error"] = "movie3d_error.txt (unreadable)"
        manifest = run_dir / "movies" / "movie3d_manifest.json"
        if manifest.is_file():
            try:
                run["n_frames"] = json.loads(manifest.read_text()).get("n_frames")
            except (OSError, json.JSONDecodeError):
                pass
        figs_dir = run_dir / "figures"
        if figs_dir.is_dir():
            run["figures"] = sorted(
                str(figs_dir / f) for f in figs_dir.iterdir()
                if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}
            )
        metrics_file = run_dir / "metrics.json"
        if metrics_file.is_file():
            try:
                run["metrics"] = json.loads(metrics_file.read_text())
            except (OSError, json.JSONDecodeError):
                pass
        detached_file = run_dir / "detached_run.json"
        if detached_file.is_file():
            try:
                run["detached"] = json.loads(detached_file.read_text())
            except (OSError, json.JSONDecodeError):
                pass
        runs.append(run)
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def category_of(run: dict) -> str:
    cfg = (run.get("metrics") or {}).get("config") or {}
    grid = (run.get("metrics") or {}).get("grid") or {}
    if grid.get("nx") == 128 and grid.get("ny") == 64 and grid.get("nz") == 32:
        return "level3"
    compliance = cfg.get("compliance_xyz")
    if cfg.get("history_years", 0) > 0 or (
        isinstance(compliance, list) and compliance and compliance[0][0] < 100
    ):
        return "2001 compliance"
    if run["name"].startswith(("smoke", "probe")):
        return "smoke / probe"
    if "certify" in run["name"]:
        return "certify"
    return "other"


def grid_label(run: dict) -> str:
    g = (run.get("metrics") or {}).get("grid") or {}
    if g.get("nx"):
        return f"{g['nx']}\u00d7{g['ny']}\u00d7{g['nz']}"
    return "?"


def has_movie(run: dict) -> bool:
    return bool(run["mp4"] or run["gif"])


def in_flight(run: dict) -> bool:
    """Detached job recorded but no movie yet: search still running."""
    return run["detached"] is not None and not has_movie(run) and run["error"] is None


def metric_fields(run: dict) -> dict:
    m = run.get("metrics") or {}
    opt = m.get("opt") or {}
    test = opt.get("test") or {}
    no_pump = opt.get("no_pump_test") or {}
    res = m.get("resources") or {}
    return {
        "q_total": opt.get("total_pumping"),
        "q_active": opt.get("active_wells"),
        "f_star": opt.get("f_star"),
        "train_J": (opt.get("train") or {}).get("mean_J"),
        "test_J": test.get("mean_J"),
        "test_G": test.get("mean_G"),
        "test_rel": test.get("reliability"),
        "test_tau": test.get("mean_tau"),
        "no_pump_rel": no_pump.get("reliability"),
        "n_evals": opt.get("n_evaluations"),
        "per_eval_s": opt.get("per_eval_s"),
        "wall_s": m.get("wall_clock_s"),
        "gpu": res.get("device_name"),
        "dtype": res.get("dtype"),
        "backend": res.get("backend"),
        "q_star": opt.get("q_star"),
    }


def fmt(x, nd: int = 2) -> str:
    if x is None:
        return "\u2014"
    if isinstance(x, float):
        return f"{x:.{nd}f}".rstrip("0").rstrip(".") if abs(x) >= 0.01 or x == 0 else f"{x:.{nd}e}"
    return str(x)


def gates_bad(m: dict) -> list[str]:
    out = []
    for key, val in (m.get("gates") or {}).items():
        if isinstance(val, bool) and not val:
            out.append(key)
    return out


def gates_ok(m: dict) -> int:
    return sum(1 for v in (m.get("gates") or {}).values() if isinstance(v, bool) and v)


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------
def render_media(run: dict) -> None:
    if run["mp4"]:
        st.video(
            run["mp4"],
            loop=True,
            muted=True,
            alt=f"Plume evolution movie for run {run['name']}",
        )
    elif run["gif"]:
        st.image(
            run["gif"],
            width="stretch",
            alt=f"Plume evolution animation for run {run['name']}",
        )
    elif run["error"]:
        st.error(f"Movie render failed: {run['error'][:300]}")
    else:
        st.caption("No movie yet \u2014 run still in flight or movie disabled.")


def render_card(run: dict) -> None:
    cat = category_of(run)
    with st.container(border=True):
        col_h, col_b = st.columns([4, 1], vertical_alignment="center")
        with col_h:
            st.subheader(run["name"], anchor=False)
        with col_b:
            st.badge(cat, color=CATEGORY_COLORS.get(cat, "gray"))
        det = run.get("detached") or {}
        st.caption(
            f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(run['mtime']))}"
            f"  \u00b7  {grid_label(run)} grid"
            f"  \u00b7  {fmt(det.get('gpu'))} {fmt(det.get('dtype'))}"
            f"  \u00b7  {fmt(run['n_frames'])} frames"
        )
        render_media(run)
        if run["contact"]:
            st.image(
                run["contact"],
                width="stretch",
                alt=f"Final concentration contact view for run {run['name']}",
            )

        mf = metric_fields(run)
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("pumping q\u2217", fmt(mf["q_total"]), help="Total pumping rate of the optimized policy (m\u00b3/d)")
        mc2.metric("test reliability", fmt(mf["test_rel"]), help="Fraction of held-out scenarios below the 1 mg/L limit")
        mc3.metric("test J", fmt(mf["test_J"]), help="Mean objective on the test scenarios")
        mc4.metric("no-pump reliability", fmt(mf["no_pump_rel"]), help="Reliability of the do-nothing policy on the test scenarios")

        with st.expander("Figures and details"):
            if run["figures"]:
                for fig in run["figures"]:
                    st.image(
                        fig,
                        width="stretch",
                        alt=f"Figure {Path(fig).stem} for run {run['name']}",
                    )
            else:
                st.caption("No figures for this run.")
            m = run.get("metrics")
            if m:
                bad = gates_bad(m)
                st.markdown(f"**Gates** \u2014 {gates_ok(m)} passed, {len(bad)} failed")
                for key, val in (m.get("gates") or {}).items():
                    if isinstance(val, bool):
                        st.badge(key, color="green" if val else "red",
                                 icon=":material/check:" if val else ":material/close:")
                if mf["q_star"] is not None:
                    qs = ", ".join(fmt(q, 1) for q in mf["q_star"])
                    st.caption(f"q\u2217 = [{qs}] m\u00b3/d per well")
                kl = m.get("kl") or {}
                st.caption(
                    f"KL terms {fmt(kl.get('n_kl'))}  \u00b7  retained variance "
                    f"{fmt(kl.get('retained_variance'), 3)}  \u00b7  "
                    f"{fmt(mf['n_evals'])} evaluations in {fmt(mf['wall_s'], 0)} s "
                    f"({fmt(mf['per_eval_s'], 1)} s/eval)  \u00b7  "
                    f"{fmt(mf['backend'])} {fmt(mf['dtype'])} on {fmt(mf['gpu'])}"
                )


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TESIS \u2014 plume movie gallery",
    page_icon=":material/movie:",
    layout="wide",
)

runs = scan_runs()

with st.sidebar:
    st.title("Filters", anchor=False)
    search = st.text_input("Search run name", placeholder="e.g. 2001, level3, certify")
    categories = sorted({category_of(r) for r in runs})
    selected_cats = st.multiselect("Category", categories, default=[])
    only_movies = st.checkbox("Only runs with a movie", value=False)
    show_inflight = st.checkbox("Show runs still in flight", value=True)
    sort_newest = st.radio("Sort", ["Newest first", "Name"], horizontal=True)
    st.caption(
        "Auto-discovers `out3d_colab/**/movies`. Refreshes within 30 s "
        "of a new zip landing."
    )

if search:
    runs = [r for r in runs if search.lower() in r["name"].lower()]
if selected_cats:
    runs = [r for r in runs if category_of(r) in selected_cats]
if only_movies:
    runs = [r for r in runs if has_movie(r)]
if not show_inflight:
    runs = [r for r in runs if not in_flight(r)]
if sort_newest == "Name":
    runs = sorted(runs, key=lambda r: r["name"])

st.title("Groundwater remediation \u2014 movie gallery", anchor=False)
st.caption(
    "Every `full3D_colab_run.py` execution under `out3d_colab/` that produced "
    "or is producing a plume movie. The two in-flight 2001 level3 jobs "
    "appear automatically once their results zip lands."
)

all_runs = scan_runs()
with_movies = [r for r in all_runs if has_movie(r)]
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Runs", len(all_runs))
kpi2.metric("With movie", len(with_movies))
kpi3.metric("With mp4", sum(1 for r in all_runs if r["mp4"]))
kpi4.metric("Render errors", sum(1 for r in all_runs if r["error"]))
kpi5.metric("In flight", sum(1 for r in all_runs if in_flight(r)))

tab_gallery, tab_compare, tab_overview = st.tabs(
    ["Gallery", "Compare runs", "Overview"]
)

with tab_gallery:
    if not runs:
        st.caption("No runs match the current filters.")
    for pair in range(0, len(runs), 2):
        cols = st.columns(2)
        for col, run in zip(cols, runs[pair:pair + 2]):
            with col:
                render_card(run)

with tab_compare:
    names = sorted({r["name"] for r in all_runs if has_movie(r)})
    twins = ["run_paperGPU_2001_a100f64", "run_paperGPU_2001_t4f32"]
    chosen = st.multiselect(
        "Runs to compare (up to 2)",
        names,
        default=[t for t in twins if t in names][:2],
        max_selections=2,
    )
    if not chosen:
        st.caption("Select one or two runs to compare side by side.")
    else:
        pick = [next(r for r in all_runs if r["name"] == n) for n in chosen]
        cols = st.columns(len(pick))
        for col, run in zip(cols, pick):
            with col:
                st.subheader(run["name"], anchor=False)
                st.badge(category_of(run), color=CATEGORY_COLORS.get(category_of(run), "gray"))
                render_media(run)
                if run["contact"]:
                    st.image(
                        run["contact"],
                        width="stretch",
                        alt=f"Final concentration contact view for run {run['name']}",
                    )
                mf = metric_fields(run)
                st.metric("pumping q\u2217", fmt(mf["q_total"]))
                st.metric("test reliability", fmt(mf["test_rel"]))
                st.metric("test mean J", fmt(mf["test_J"]))
                st.metric("test mean G", fmt(mf["test_G"]))
                st.metric("no-pump reliability", fmt(mf["no_pump_rel"]))
        if len(pick) == 2:
            rows = []
            for key, label in [
                ("q_total", "pumping q\u2217"),
                ("test_J", "test mean J"),
                ("test_G", "test mean G"),
                ("test_rel", "test reliability"),
                ("no_pump_rel", "no-pump reliability"),
                ("wall_s", "wall clock (s)"),
            ]:
                rows.append({
                    "metric": label,
                    pick[0]["name"]: fmt(metric_fields(pick[0])[key], 4),
                    pick[1]["name"]: fmt(metric_fields(pick[1])[key], 4),
                })
            st.dataframe(rows, hide_index=True, width="stretch")

with tab_overview:
    table = []
    for run in all_runs:
        mf = metric_fields(run)
        m = run.get("metrics") or {}
        det = run.get("detached") or {}
        movie = "mp4" if run["mp4"] else ("gif" if run["gif"] else
                                         ("error" if run["error"] else "running"))
        table.append({
            "run": run["name"],
            "category": category_of(run),
            "grid": grid_label(run),
            "gpu": det.get("gpu") or (m.get("resources") or {}).get("device_name"),
            "dtype": det.get("dtype") or (m.get("resources") or {}).get("dtype"),
            "movie": movie,
            "q\u2217 (m\u00b3/d)": mf["q_total"],
            "test J": mf["test_J"],
            "test G": mf["test_G"],
            "test rel": mf["test_rel"],
            "no-pump rel": mf["no_pump_rel"],
            "gates failed": ", ".join(gates_bad(m)) or None,
            "wall (s)": mf["wall_s"],
        })
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "q\u2217 (m\u00b3/d)": st.column_config.NumberColumn(format="%.2f"),
            "test J": st.column_config.NumberColumn(format="%.1f"),
            "test G": st.column_config.NumberColumn(format="%.3f"),
            "test rel": st.column_config.NumberColumn(format="%.4f"),
            "no-pump rel": st.column_config.NumberColumn(format="%.4f"),
            "wall (s)": st.column_config.NumberColumn(format="%.0f"),
        },
    )
