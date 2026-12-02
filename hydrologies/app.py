"""Single-page gallery of the conductivity hydrologies.

Reads the nine KL-expansion log-hydraulic-conductivity realizations stored in
``hydrologies/conductivity/K_<preset>.npz`` (same seed 1000 = the first
training scenario) and renders them all on one page, one card per grid preset,
on a shared log10(K) colour scale -- the same scale used by
``SCRIPTS/plot_conductivity.py``, so every grid is directly comparable.

Run::

    streamlit run hydrologies/app.py

Sidebar controls (map vs vertical-section view, slice position, colormap,
log/linear scale) apply to the whole page at once.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "conductivity"

# exp(+-3.5 sigma) clip bounds of the random-field generator: every field
# lives inside this range, and all figures share it.
KMIN, KMAX = 1.7, 58.0

# Well geometry (full3D_colab_run.build_config): source and compliance point
# sit on the longitudinal centre line, y = ly / 2, z = lz / 2.
SOURCE_X = 30.0
COMPLIANCE_X = 185.0
Z_SCREEN_FRAC = 0.3  # vertical screen span of the wells (30 % of lz)

CMAPS = ["viridis", "magma", "plasma", "inferno", "cividis", "turbo"]


# ---------------------------------------------------------------------------
# data loading (cached: the npz files never change while the app runs)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading hydrology fields…")
def load_fields() -> dict[str, dict]:
    """Load every K_<preset>.npz, ordered by cell count (smallest first)."""
    fields: dict[str, dict] = {}
    for path in sorted(DATA.glob("K_*.npz")):
        preset = path.stem.removeprefix("K_")
        with np.load(path) as z:
            K = z["K"]  # (nz, ny, nx), float64, in m/d
            fields[preset] = dict(
                K=K,
                nx=int(z["nx"]),
                ny=int(z["ny"]),
                nz=int(z["nz"]),
                lx=float(z["lx"]),
                ly=float(z["ly"]),
                lz=float(z["lz"]),
                n_kl=int(z["n_kl"]),
                retained=float(z["retained"]),
                k_min=float(z["k_min"]),
                k_max=float(z["k_max"]),
            )
    return dict(sorted(fields.items(), key=lambda kv: np.prod(kv[1]["K"].shape)))


# ---------------------------------------------------------------------------
# rendering (cached per control setting: slider drags stay instant)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=256)
def render_slice(
    preset: str,
    view: str,
    frac: float,
    cmap: str,
    log_scale: bool,
) -> bytes:
    """Render one slice of one field to a PNG, on the shared colour scale."""
    f = load_fields()[preset]
    K, lx, ly, lz = f["K"], f["lx"], f["ly"], f["lz"]
    z_mid = lz / 2.0
    half_screen = 0.5 * Z_SCREEN_FRAC * lz

    if view == "map":
        kz = int(np.clip(frac / 100.0 * (f["nz"] - 1), 0, f["nz"] - 1))
        data = K[kz]  # (ny, nx)
        extent = [0.0, lx, 0.0, ly]
        xlabel, ylabel = "x [m]", "y [m]"
        sx, sy = SOURCE_X, ly / 2.0  # star / cross in the horizontal plane
        cx, cy = COMPLIANCE_X, ly / 2.0
    else:  # vertical section
        jy = int(np.clip(frac / 100.0 * (f["ny"] - 1), 0, f["ny"] - 1))
        data = K[:, jy, :]  # (nz, nx)
        extent = [0.0, lx, 0.0, lz]
        xlabel, ylabel = "x [m]", "z [m]"
        sx, sy = SOURCE_X, z_mid  # star / cross in the vertical plane
        cx, cy = COMPLIANCE_X, z_mid

    if log_scale:
        values = np.log10(data)
        vmin, vmax = np.log10(KMIN), np.log10(KMAX)
        cbar_label = "log₁₀ K_h [m/d]"
    else:
        values = data
        vmin, vmax = KMIN, KMAX
        cbar_label = "K_h [m/d]"

    fig, ax = plt.subplots(figsize=(3.6, 2.45), constrained_layout=True)
    img = ax.imshow(
        values,
        origin="lower",
        extent=extent,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        aspect="auto",
    )
    ax.plot(sx, sy, marker="*", ms=15, mfc="crimson", mec="k", mew=0.8)
    ax.plot(cx, cy, marker="x", ms=6, mfc="none", mec="k", mew=1.6)
    if view == "section":
        ax.axhline(z_mid - half_screen, color="w", ls="--", lw=1.0)
        ax.axhline(z_mid + half_screen, color="w", ls="--", lw=1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(labelsize=7)
    fig.colorbar(
        img,
        ax=ax,
        orientation="horizontal",
        fraction=0.06,
        pad=0.14,
        label=cbar_label,
    ).ax.tick_params(labelsize=6)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


def preset_title(preset: str) -> str:
    return preset.replace("_", " ")


# ---------------------------------------------------------------------------
# page setup
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Hydrologies", page_icon=":material/water:", layout="wide")

st.title("Hydrologies · conductivity fields", anchor=False)
st.caption(
    "Nine KL-expansion log-hydraulic-conductivity realizations (seed 1000, the "
    "first training scenario), one per grid preset, on one shared colour scale. "
    "The :red[★] marks the contaminant source and the ✕ the compliance point; "
    "dashed lines delimit the 30 % well screen."
)

# --- sidebar controls -------------------------------------------------------
with st.sidebar:
    st.header("View", anchor=False)
    view = st.segmented_control(
        "View",
        options=["map", "section"],
        default="map",
        format_func=lambda v: "Map slice (x–y)" if v == "map" else "Vertical section (x–z)",
    )
    slice_label = (
        "Slice depth [% of 20 m thickness]"
        if view == "map"
        else "Transect position [% of domain length]"
    )
    frac = st.slider(slice_label, 0.0, 100.0, 50.0, step=1.0)
    cmap = st.selectbox("Colormap", CMAPS, index=0)
    log_scale = st.toggle("Log₁₀ colour scale", value=True)
    st.caption(
        "Every field uses the shared scale "
        f"{KMIN:.1f}–{KMAX:.1f} m/d, so the grids are directly comparable."
    )

# --- KPI row -----------------------------------------------------------------
fields = load_fields()
n_fields = len(fields)
sizes = [f["K"].shape for f in fields.values()]
k_range = (
    min(f["k_min"] for f in fields.values()),
    max(f["k_max"] for f in fields.values()),
)
min_retained = min(f["retained"] for f in fields.values())

with st.container(horizontal=True):
    st.metric("Hydrology fields", f"{n_fields}", border=True)
    st.metric(
        "Grids",
        f"{sizes[0][2]}×{sizes[0][1]}×{sizes[0][0]} → "
        f"{sizes[-1][2]}×{sizes[-1][1]}×{sizes[-1][0]} cells",
        border=True,
    )
    st.metric(
        "K_h range (shared scale)",
        f"{k_range[0]:.1f}–{k_range[1]:.1f} m/d",
        border=True,
    )
    st.metric(
        "Log-K variance retained",
        f"≥ {min_retained:.3f}",
        delta=f"target 0.95",
        delta_color="off",
        border=True,
    )

# --- gallery: one bordered card per preset, three per row --------------------
cols = st.columns(3, border=True)
for i, (preset, f) in enumerate(fields.items()):
    with cols[i % 3]:
        st.subheader(
            f"{preset_title(preset)}  ·  {f['nx']}×{f['ny']}×{f['nz']}",
            anchor=False,
        )
        png = render_slice(preset, view, frac, cmap, log_scale)
        st.image(
            png,
            width="stretch",
            alt=f"{view} view of the {preset} conductivity field",
        )
        st.caption(
            f"{f['lx']:.0f}×{f['ly']:.0f}×{f['lz']:.0f} m  ·  "
            f"n_kl={f['n_kl']:,}  ·  retained σ²={f['retained']:.3f}  ·  "
            f"K_h ∈ [{f['k_min']:.2f}, {f['k_max']:.2f}] m/d"
        )

st.caption(f"Source data: `{DATA.relative_to(ROOT.parent)}/K_*.npz`")
