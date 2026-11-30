#!/usr/bin/env python3
"""make_telegram_figures.py
============================

Draw the two illustrations used by Appendix A (the Telegram control channel):

``TEX/figs/telegram_chat.png``
    A phone-shaped mock-up of the exchange: the operator sends ``/launch``, the
    bot confirms the validated argv, and an hour later the completion report
    arrives unprompted.

``TEX/figs/telegram_report.png``
    The report message itself, as the message card it is.

Both are drawn from **real strings**, not invented ones: the report text comes
from ``notify_runs.build_message`` applied to the ``paperGPU_big`` A100 driver
log.  Re-running this script after a run refreshes the figure with that run's
numbers.

    python SCRIPTS/make_telegram_figures.py
    python SCRIPTS/make_telegram_figures.py --log out3d_colab/big_a100.driver.log \\
        --label A100-paperGPU_big

Sizing note: matplotlib text is specified in points, so a bubble's height in
axes coordinates is ``n_lines * fontsize * linespacing / 72 / fig_height_in``.
Getting that conversion wrong makes text spill out of its box (the first version
of this script did), so every bubble measures its own text and the caller stacks
bubbles by the measured height.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "TEX" / "figs"

TELEGRAM_BLUE = "#2aabee"
BUBBLE_MINE = "#d9fdd3"
BUBBLE_BOT = "#ffffff"
HEADER = "#4a749c"
PAGE = "#d9e2e8"
INK = "#111111"
MUTED = "#6b7280"

MONO_ADVANCE = 0.60   # monospace glyph advance, in em
SANS_ADVANCE = 0.50   # rough average for proportional text


class Chat:
    """Bubble placement on an axes whose limits are 0..1 in both directions."""

    def __init__(self, ax, fig_w: float, fig_h: float):
        self.ax = ax
        self.w = fig_w
        self.h = fig_h

    def line_h(self, fontsize: float, spacing: float = 1.34) -> float:
        return fontsize * spacing / 72.0 / self.h

    def char_w(self, fontsize: float, mono: bool) -> float:
        return (MONO_ADVANCE if mono else SANS_ADVANCE) * fontsize / 72.0 / self.w

    def fits(self, width: float, fontsize: float, mono: bool) -> int:
        return max(8, int((width - 0.030) / self.char_w(fontsize, mono)))

    def bubble(self, *, y_top, x, width, text, facecolor, fontsize,
               mono=False, pad=0.013):
        """Draw a bubble whose top edge is at ``y_top``; return the height used."""
        cols = self.fits(width, fontsize, mono)
        lines: list[str] = []
        for para in text.split("\n"):
            if not para.strip():
                lines.append("")
            else:
                lines.extend(textwrap.wrap(para, cols, break_long_words=True) or [""])
        lh = self.line_h(fontsize)
        height = len(lines) * lh + 2.0 * pad
        self.ax.add_patch(FancyBboxPatch(
            (x, y_top - height), width, height,
            boxstyle=f"round,pad={pad},rounding_size=0.014",
            linewidth=0.9, edgecolor="#00000030", facecolor=facecolor, zorder=2))
        self.ax.text(x + pad + 0.004, y_top - pad,
                     "\n".join(lines), fontsize=fontsize,
                     family="monospace" if mono else "sans-serif",
                     color=INK, va="top", ha="left", zorder=3, linespacing=1.34)
        return height

    def stamp(self, x, y, text, ha="left"):
        self.ax.text(x, y, text, fontsize=6.0, color=MUTED, va="top", ha=ha)


def phone_frame(ax, title: str, subtitle: str):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.012, 0.012), 0.976, 0.976,
                                boxstyle="round,pad=0.004,rounding_size=0.03",
                                facecolor=PAGE, edgecolor="#b3bcc4",
                                linewidth=1.2, zorder=0))
    ax.add_patch(FancyBboxPatch((0.03, 0.912), 0.94, 0.070,
                                boxstyle="round,pad=0.004,rounding_size=0.014",
                                facecolor=HEADER, edgecolor="none", zorder=1))
    ax.add_patch(plt.Circle((0.075, 0.947), 0.024, color="#ffffff", zorder=2))
    ax.text(0.075, 0.947, "IP", ha="center", va="center", fontsize=6.4,
            color=HEADER, fontweight="bold", zorder=3)
    ax.text(0.112, 0.9605, title, fontsize=8.4, color="white", va="center",
            zorder=3)
    ax.text(0.112, 0.9345, subtitle, fontsize=6.2, color="#dce9f3", va="center",
            zorder=3)


def chat_figure(path: Path, log: Path, label: str) -> None:
    import notify_runs as nr

    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    report = nr.build_message(label, "ok", lines)
    head = report.split("--- last lines ---")[0].strip()
    keep = [l for l in head.splitlines()
            if any(k in l for k in ("[TESIS]", "calibration", "clamps",
                                    "multi-start 2/3", "q*", "train J",
                                    "test reliability"))]
    # the illustration shows the shape of the report; the full one is Fig. A.2
    short_report = "\n".join(keep) + "\n…"

    fig_w, fig_h = 4.0, 3.45
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=340)
    ax = fig.add_axes([0, 0, 1, 1])
    phone_frame(ax, "IvanaPasoliniBot", "bot")
    chat = Chat(ax, fig_w, fig_h)

    y = 0.895

    # --- the operator's command (outgoing, right aligned) ---------------
    chat.stamp(0.918, y, "18:41  ·  you", ha="right")
    y -= 0.026
    h = chat.bubble(x=0.30, y_top=y, width=0.655,
                    text="/launch paperGPU_big A100 float64 90 3",
                    facecolor=BUBBLE_MINE, fontsize=7.6, mono=True)
    y -= h + 0.045

    # --- the bot's confirmation (incoming, left aligned) ---------------
    h = chat.bubble(x=0.05, y_top=y, width=0.735,
                    text=("launched paperGPU_big_A100_float64\n"
                          "--gpu A100 --dtype float64 --budget 90\n"
                          "-- --preset paperGPU_big --n-starts 3 --keep\n"
                          "up to 6 attempts"),
                    facecolor=BUBBLE_BOT, fontsize=6.4, mono=True)
    chat.stamp(0.062, y - h - 0.016, "18:41")
    y -= h + 0.048

    # --- the report, delivered unprompted ------------------------------
    h = chat.bubble(x=0.05, y_top=y, width=0.79, text=short_report,
                    facecolor=BUBBLE_BOT, fontsize=6.3)
    chat.stamp(0.062, y - h - 0.016,
               "21:22  ·  delivered 2 h 41 min later, without being asked")
    if y - h - 0.03 < 0:
        print("[fig] warning: chat content overflows the phone frame",
              file=sys.stderr)

    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"[fig] {path.relative_to(ROOT)}  ({chat_lines(short_report)} lines)")


def chat_lines(text: str) -> int:
    return len(text.strip().splitlines())


def report_figure(path: Path, log: Path, label: str) -> None:
    import notify_runs as nr

    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    report = nr.build_message(label, "ok", lines)
    body: list[str] = []
    for para in report.split("\n"):
        body.extend(textwrap.wrap(para, 104, break_long_words=True) if para.strip()
                    else [""])

    fig_w = 8.6
    line_h_in = 6.8 * 1.40 / 72.0
    fig_h = max(3.2, len(body) * line_h_in + 0.75)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=340)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.008, 0.008), 0.984, 0.984,
                                boxstyle="round,pad=0.004,rounding_size=0.02",
                                facecolor="#ffffff", edgecolor="#c8ccd0",
                                linewidth=1.0))
    ax.text(0.030, 1 - 0.030 / fig_h, "IvanaPasoliniBot  ·  today",
            fontsize=6.6, color=MUTED, va="top", ha="left")
    ax.text(0.970, 1 - 0.030 / fig_h, "21:22  ✓✓",
            fontsize=6.6, color=TELEGRAM_BLUE, va="top", ha="right")

    y = 1 - 0.115 / fig_h
    for line in body:
        colour, weight = INK, "normal"
        if line.startswith("[TESIS]"):
            colour, weight = "#0b5d8a", "bold"
        elif line.startswith("q*") or line.startswith("test reliability"):
            weight = "bold"
        elif line.startswith("---"):
            colour = MUTED
        elif line.startswith("[3d]"):
            colour = "#333333"
        ax.text(0.028, y, line, fontsize=6.8, family="monospace", color=colour,
                va="top", ha="left", fontweight=weight)
        y -= line_h_in / fig_h

    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"[fig] {path.relative_to(ROOT)}  ({len(body)} lines)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="out3d_colab/big_a100.driver.log")
    ap.add_argument("--label", default="A100-paperGPU_big")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "SCRIPTS"))
    log = ROOT / args.log
    if not log.exists():
        print(f"[fig] no such log: {args.log}", file=sys.stderr)
        return 1
    FIGS.mkdir(parents=True, exist_ok=True)
    chat_figure(FIGS / "telegram_chat.png", log, args.label)
    report_figure(FIGS / "telegram_report.png", log, args.label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
