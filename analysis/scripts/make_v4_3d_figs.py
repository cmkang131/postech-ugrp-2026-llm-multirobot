#!/usr/bin/env python3
"""Generate 2 publication-grade 3D Sim2Real figures for Paper v4.

Reads dynamically from verified local source files:
  - Visual pipeline assets (4 verified images):
      * 20261123-phase3/rooms3/scenes/seed-3/map.png           [3D SIM]
      * 20261130-mujoco-pilot/results/rooms3-3robots-leader-run.jpg [3D SIM]
      * 20261130-mujoco-pilot/results/rooms3-llm-pilot-f96x8/leader-p00-a/0004-donor-first-wrist.jpg [3D SIM]
      * sim2real-work/ugrp1_far_raw_dec1.jpg                   [REAL]
  - Quantitative 3D pilot logs:
      * 20261130-mujoco-pilot/results/rooms3-llm-pilot-f96x8/SUMMARY.txt & */episode.json
  - Quantitative wide-start ACT + P5 stress logs:
      * sim2real-work/runs/ugrp1-act-wide-retrain/p5-centre/results/p5_final_report.txt
      * sim2real-work/runs/ugrp1-act-wide-retrain/RECORD.md (verified Rounds 1-3 & FA-7)

Writes outputs to analysis/figs_v4/.
"""
from __future__ import annotations

import json
import os
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

BASE = Path(os.environ.get("UGRP_ANALYSIS_DIR") or Path(__file__).resolve().parents[1])  # analysis/
OUT = BASE / "figs_v4"
OUT.mkdir(parents=True, exist_ok=True)

UGRP = Path(os.environ.get("UGRP_ROOT", "."))  # raw 3D/real image sources (not in this repository)
IMG_MAP = UGRP / "claude-work/20261123-phase3/rooms3/scenes/seed-3/map.png"
IMG_OVERHEAD = UGRP / "claude-work/20261130-mujoco-pilot/results/rooms3-3robots-leader-run.jpg"
IMG_WRIST_SIM = UGRP / "claude-work/20261130-mujoco-pilot/results/rooms3-llm-pilot-f96x8/leader-p00-a/0004-donor-first-wrist.jpg"
IMG_WRIST_REAL = UGRP / "sim2real-work/ugrp1_far_raw_dec1.jpg"

PILOT_DIR = UGRP / "claude-work/20261130-mujoco-pilot/results/rooms3-llm-pilot-f96x8"
P5_REPORT = UGRP / "sim2real-work/runs/ugrp1-act-wide-retrain/p5-centre/results/p5_final_report.txt"
P0_REPORT = UGRP / "sim2real-work/runs/ugrp1-act-wide-retrain/p0-decode/results/p0_report_output.txt"
RECORD_MD = UGRP / "sim2real-work/runs/ugrp1-act-wide-retrain/RECORD.md"

# Cohesive palette matching make_v31_figs.py
C_CMAS = "#1E5AA8"      # Deep Cobalt
C_GROUP = "#19976B"     # Emerald Teal
C_OWN = "#D64545"       # Warm Vermilion
C_INTENT = "#7C4DFF"    # Royal Violet
C_AMBER = "#D97706"     # Warm Amber
C_SKY = "#0284C7"       # Cerulean
C_ROSE = "#C93B7E"      # Rose Magenta
C_SLATE = "#334155"
C_GRID = "#E2E8F0"
C_MUTED = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.edgecolor": C_SLATE,
    "axes.linewidth": 0.8,
    "xtick.color": C_SLATE,
    "ytick.color": C_SLATE,
    "text.color": "#1E293B",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "legend.fontsize": 7.8,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFCFF",
    "savefig.facecolor": "white",
})


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return p, max(0.0, min(p, cen - rad)), min(1.0, max(p, cen + rad))


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    pdf_path = OUT / f"{stem}.pdf"
    png_path = OUT / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


def crop_overhead(im: Image.Image) -> np.ndarray:
    """Crop excess dark top/bottom borders from MuJoCo overhead render cleanly."""
    arr = np.asarray(im)
    h, w = arr.shape[:2]
    # Keep 20%..78% vertically so the 3-room layout fills the panel cleanly
    return arr[int(h * 0.21):int(h * 0.77), :, :]


def make_fig6_pipeline():
    """4-panel visual pipeline: 2D->3D map, MuJoCo 3-room overhead, MuJoCo wrist, Real MasterPi wrist."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.75))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.885, bottom=0.095, wspace=0.06, hspace=0.26)

    fig.text(
        0.025, 0.972,
        "3D MuJoCo Physics Environment & Physical MasterPi Sim2Real Visual Pipeline",
        fontsize=11.3, fontweight="bold", color="#0F172A", ha="left", va="top",
    )
    fig.text(
        0.975, 0.972, "3D SIM / REAL", fontsize=8.4, fontweight="bold", color="white",
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0F766E", edgecolor="none"),
    )
    fig.text(
        0.025, 0.012,
        "Verified local captures: (A)-(C) MuJoCo 3.16.0 (STRUCTURAL_ONLY_DYNAMICS_UNCALIBRATED); (D) physical Hiwonder MasterPi ugrp1 wrist camera (Dec 1, 30 mm cube, specular desk glare).",
        fontsize=7.3, color=C_MUTED, ha="left", va="bottom",
    )

    panels = [
        (
            axes[0, 0], np.asarray(Image.open(IMG_MAP)),
            "(A) Byte-Verified 2D→3D Scene Conversion (seed-3, 1×3)",
            "3D SIM", C_CMAS,
            "3 rooms (2.65×2.70 m), 1.10 m doors, pad cap=1, Sign 11–13",
        ),
        (
            axes[0, 1], crop_overhead(Image.open(IMG_OVERHEAD)),
            "(B) 3D MuJoCo 3-Robot Overhead Execution (r1, r2, r3)",
            "3D SIM", C_CMAS,
            "Dual ceiling cams (max xy 6.6 mm, yaw 0.083 rad); 34×40×32 mm boxes",
        ),
        (
            axes[1, 0], np.asarray(Image.open(IMG_WRIST_SIM)),
            "(C) 3D MuJoCo Wrist RGB View (leader-p00-a, Donor)",
            "3D SIM", C_CMAS,
            "Clean synthetic lighting + south-wall ArUco target; ACT step4000",
        ),
        (
            axes[1, 1], np.asarray(Image.open(IMG_WRIST_REAL)),
            "(D) Physical MasterPi Wrist RGB View (ugrp1, Real Desk)",
            "REAL", C_OWN,
            "Specular desk glare, wood grain & clutter; 0 verified real lifts",
        ),
    ]

    for ax, img, title, badge, bcolor, sub in panels:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94A3B8" if badge == "3D SIM" else C_OWN)
            sp.set_linewidth(1.1 if badge == "3D SIM" else 1.5)
        ax.set_title(title, fontsize=9.1, fontweight="bold", loc="left", pad=5, color="#0F172A")
        ax.text(
            0.98, 0.95, badge, transform=ax.transAxes,
            fontsize=7.5, fontweight="bold", color="white", ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=bcolor, edgecolor="white", linewidth=0.6),
        )
        ax.set_xlabel(sub, fontsize=7.6, color=C_SLATE, labelpad=3)

    save_fig(fig, "fig6_3d_sim2real_pipeline_v4")


def parse_f96x8() -> list[dict]:
    """Read f96x8 SUMMARY.txt + each episode.json dynamically."""
    summary_text = (PILOT_DIR / "SUMMARY.txt").read_text(encoding="utf-8")
    tok_map: dict[str, tuple[int, int, int]] = {}
    for line in summary_text.splitlines():
        m = re.match(
            r"^(\S+)\s+(completed|incomplete).*?rounds\s+(\d+)\s+calls\s+(\d+)\s+tok\s+(\d+)\s+\|\s+deliv\s+(\d+)\s+grasp\s+(\d+)/(\d+)",
            line.strip(),
        )
        if m:
            ep = m.group(1)
            tok_map[ep] = (int(m.group(5)), int(m.group(7)), int(m.group(8)))

    order = [
        ("leader-p00-a", "CMAS\n(leader-a)", C_CMAS),
        ("leader-p00-b", "CMAS\n(leader-b*)", "#93B4E0"),
        ("per_robot-p00-a", "OWN\n(per_rob-a)", C_OWN),
        ("per_robot-p00-b", "OWN\n(per_rob-b)", C_OWN),
        ("mission-p00-a", "INTENT\n(mission-a)", C_INTENT),
        ("mission-p00-b", "INTENT\n(mission-b)", C_INTENT),
    ]
    rows = []
    for ep, label, color in order:
        d = json.loads((PILOT_DIR / ep / "episode.json").read_text(encoding="utf-8"))
        tok, g_ok, g_tot = tok_map[ep]
        rows.append({
            "ep": ep,
            "label": label,
            "color": color,
            "completed": bool(d["completed"]),
            "delivered": int(d["delivered"]),
            "calls": int(d["totals"]["calls"]),
            "tokens": tok,
            "sim_s": float(d["totals"]["sim_s"]),
            "grasp_ok": g_ok,
            "grasp_tot": g_tot,
        })
    return rows


def parse_p5_report() -> dict[str, tuple[int, int, int]]:
    """Parse lift/full/n from p5_final_report.txt dynamically."""
    text = P5_REPORT.read_text(encoding="utf-8")
    out: dict[str, tuple[int, int, int]] = {}
    for m in re.finditer(
        r"^==\s+(\w+):\s+episodes\s+(\d+)\s+lift\s+(\d+)/(\d+).*?full\(lift\+release\)\s+(\d+)/(\d+)",
        text,
        re.M,
    ):
        tag = m.group(1)
        out[tag] = (int(m.group(3)), int(m.group(5)), int(m.group(2)))
    return out


def make_fig7_pilot_and_gap():
    """2-panel quantitative 3D & Sim2Real chart."""
    pilot = parse_f96x8()
    p5 = parse_p5_report()

    # Verify Round 1-3 baselines directly from RECORD.md
    rec = RECORD_MD.read_text(encoding="utf-8")
    assert "old step4000 (round 1)" in rec and "2 / 0 / 0" in rec
    assert "wide1 step8000, no mask (round 1)" in rec and "6 / 0 / 0" in rec
    assert "wide-eval lift (physical lift) | 7/40 | 8/40" in rec

    fig = plt.figure(figsize=(11.5, 5.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.30], left=0.065, right=0.98, top=0.84, bottom=0.205, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    fig.text(
        0.015, 0.968,
        "3D MuJoCo Live LLM Pilot Efficiency & Wide-Start ACT Sim2Real Rotation Cliff",
        fontsize=11.2, fontweight="bold", color="#0F172A", ha="left", va="top",
    )
    fig.text(
        0.985, 0.968, "3D SIM + REAL BENCH", fontsize=8.3, fontweight="bold", color="white",
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0F766E", edgecolor="none"),
    )
    fig.text(
        0.015, 0.014,
        "Sources: f96x8/episode.json & SUMMARY.txt (Super 120B, seed=3, n=2/struct); ugrp1-act-wide-retrain RECORD.md & p5_final_report.txt (40 held-out starts 91000-91039).\n"
        "*Last bar in (B) plots D (11/40, lat +14%); E (lat -14%) = 9/40. Real bench (ugrp1, n=84): fwd +40% (15.3 mm), rot 2-3x, ACT lat 1.0-1.1 s; 0 verified real lifts.",
        fontsize=7.0, color=C_MUTED, ha="left", va="bottom", linespacing=1.35,
    )

    # --- Panel A: f96x8 3D MuJoCo live LLM pilot (Tokens bars + Calls markers on twin axis) ---
    style_ax(ax1, "y")
    xs = np.arange(len(pilot))
    toks_k = [r["tokens"] / 1000.0 for r in pilot]
    calls = [r["calls"] for r in pilot]
    colors = [r["color"] for r in pilot]

    bars = ax1.bar(xs, toks_k, width=0.58, color=colors, edgecolor="#1E293B", linewidth=0.75, zorder=3)
    # Hatch the incomplete stalled CMAS-b bar
    for i, r in enumerate(pilot):
        if not r["completed"]:
            bars[i].set_hatch("///")
            bars[i].set_edgecolor(C_CMAS)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([r["label"] for r in pilot], fontsize=7.6)
    ax1.set_ylabel("Total LLM Tokens per Episode (k)", color="#0F172A")
    ax1.set_ylim(0, 31.5)
    ax1.set_title("(A) 3D MuJoCo Live LLM Pilot (f96x8, seed=3, 5/6 Done)", loc="left", pad=8)

    for i, r in enumerate(pilot):
        tag = f"{r['tokens']/1000:.1f}k\n({r['calls']}c)"
        if not r["completed"]:
            tag += "\nSTALL 1/3"
        ax1.text(
            xs[i], toks_k[i] + 0.55, tag,
            ha="center", va="bottom", fontsize=7.1,
            fontweight="bold" if r["completed"] else "normal",
            color=C_OWN if not r["completed"] else "#0F172A",
        )

    # Secondary overlay box summarizing 3D milestones & 2D<->3D ratio
    note_a = (
        "3D Milestones [3D SIM]:\n"
        "• 2-room handover gate: 21/24 (87.5%)\n"
        "• 3-room fixed-plan (c2): 2/3 passed\n"
        "• f96x8 grasps: 32/41 lifts (78.0%)\n"
        "• CMAS-a vs OWN: 4.5× fewer calls,\n"
        "  3.0–3.4× fewer tokens (n=2 pilot)"
    )
    ax1.text(
        0.025, 0.96, note_a, transform=ax1.transAxes,
        ha="left", va="top", fontsize=7.1, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
    )

    # --- Panel B: Wide-start ACT progression & P5 Sim2Real rotation-gain cliff ---
    style_ax(ax2, "y")
    stages = [
        ("Base\nstep4k", 2, 0, 40, "#94A3B8"),
        ("wide1\nunmask", 6, 0, 40, "#64748B"),
        ("histmask\nstep8k", p5["base"][0], p5["base"][1], p5["base"][2], C_SKY),
        ("P0\nsnap35", 8, 7, 40, "#38BDF8"),
        ("P5 nom\n(rot 1.0×)", p5["p5nom"][0], p5["p5nom"][1], p5["p5nom"][2], C_GROUP),
        ("P5 lat\n+14%", p5["p5g3"][0], p5["p5g3"][1], p5["p5g3"][2], C_GROUP),
        ("P5 rot\n1.5×", p5["p5g5"][0], p5["p5g5"][1], p5["p5g5"][2], "#10B981"),
        ("P5 f/s\n1.5×", p5["p5g1"][0], p5["p5g1"][1], p5["p5g1"][2], "#10B981"),
        ("P5 rot\n2.0×", p5["p5g6"][0], p5["p5g6"][1], p5["p5g6"][2], C_AMBER),
        ("P5 rot\n2.5×", p5["p5g2"][0], p5["p5g2"][1], p5["p5g2"][2], C_OWN),
        ("P5 D+E\nfull gap*", p5["p5d"][0], p5["p5e"][0], 40, "#991B1B"),
    ]

    x2 = np.arange(len(stages))
    lifts = [s[1] / s[3] * 100.0 for s in stages]
    yerr_lo, yerr_hi = [], []
    for _, k, _, n, _ in stages:
        p, lo, hi = wilson(k, n)
        yerr_lo.append((p - lo) * 100.0)
        yerr_hi.append((hi - p) * 100.0)

    # Shaded Real MasterPi rotation-gain danger zone (rot 2.0x .. D+E full gap)
    ax2.axvspan(7.55, 10.55, color="#FEE2E2", alpha=0.55, zorder=1)
    ax2.text(
        9.05, 118.5, "REAL MasterPi rot gap\n(2–3× at spd 40)",
        ha="center", va="top", fontsize=7.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.7),
    )

    # Pre-registered pass line (24/40 = 60%)
    ax2.axhline(60.0, color=C_SLATE, linestyle="--", linewidth=0.95, zorder=2)
    ax2.text(-0.45, 62.2, "P5 pre-reg pass (24/40 = 60%)", fontsize=7.0, color=C_SLATE, ha="left", va="bottom")

    for i, (lbl, k, aux, n, col) in enumerate(stages):
        ax2.bar(x2[i], lifts[i], width=0.62, color=col, edgecolor="#1E293B", linewidth=0.7, zorder=3)
        ax2.errorbar(
            x2[i], lifts[i], yerr=[[yerr_lo[i]], [yerr_hi[i]]],
            fmt="none", ecolor="#1E293B", elinewidth=0.9, capsize=2.2, zorder=4,
        )
        # Annotate exact k/40
        txt = f"{k}/40" if i < len(stages) - 1 else "11|9\n/40"
        y_pos = lifts[i] + yerr_hi[i] + 2.0
        ax2.text(x2[i], y_pos, txt, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0F172A")

    # Mark full-success=0 for Base & wide1 explicitly
    ax2.annotate(
        "full 0/40\n(copy-hist)", xy=(0.15, 21.0), xytext=(0.55, 45.0),
        fontsize=6.8, color=C_SLATE, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.75),
    )

    # Vertical divider between ACT-only and P5 RGB pre-align
    ax2.axvline(3.5, color="#64748B", linestyle=":", linewidth=1.0, zorder=2)
    ax2.text(3.65, 118.5, "RGB pre-align + ACT (P5)", fontsize=7.5, fontweight="bold", color=C_GROUP, ha="left", va="top")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[0] for s in stages], fontsize=7.0)
    ax2.set_ylabel("Physical Lift Rate (%) on 40 Held-Out Starts")
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(0, 123)
    ax2.set_xlim(-0.6, 10.6)
    ax2.set_title("(B) Wide-Start ACT Diagnosis & Sim2Real Gain-Cliff Stress Test", loc="left", pad=8)

    save_fig(fig, "fig7_3d_pilot_and_gap_v4")


if __name__ == "__main__":
    make_fig6_pipeline()
    make_fig7_pilot_and_gap()
