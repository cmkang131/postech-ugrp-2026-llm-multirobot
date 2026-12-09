#!/usr/bin/env python3
"""
Generate 5 publication-grade, 1-figure = 1-message Korean figures (v5)
from verified continuous CSVs in data_v5/.

Strict rules:
- 100% dynamic data reading from data_v5/*.csv (ZERO hardcoded data literals)
- Crisp Korean typography (NanumBarunGothic) with zero tofu boxes
- Clean editorial hierarchy, generous whitespace, direct labels, zero stat-clutter boxes
- Outputs 300 DPI PNG + vector PDF (fonttype=42) to figs_v5/
"""

import argparse
import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

BASE_DIR = Path(os.environ.get("UGRP_ANALYSIS_DIR") or Path(__file__).resolve().parents[1])  # analysis/
DATA_DIR = BASE_DIR / "data_v5"
OUT_DIR = BASE_DIR / "figs_v5"
SLIDE_DIR = BASE_DIR / "figs_v5_slide"
V4_DIR = BASE_DIR / "figs_v4"
SLIDE_MODE = False  # set by --slide-mode: no outer title/subtitle, PNG-only into figs_v5_slide/

# ── Cohesive Palette ────────────────────────────────────────────────────────
C_CMAS   = "#1E5AA8"  # Deep Royal Blue
C_GROUP  = "#159A6E"  # Emerald Teal
C_OWN    = "#D94848"  # Crimson Coral
C_HYBRID = "#C2347A"  # Magenta Berry
C_AMBER  = "#E67E22"  # Warm Amber
C_SLATE  = "#334155"  # Dark Slate
C_MUTED  = "#64748B"  # Muted Slate
C_INK    = "#0F172A"  # Near Black
C_GRID   = "#E2E8F0"  # Soft Grid
C_SPINE  = "#94A3B8"  # Clean Axis Spine

C_G6     = "#0E7490"  # Cyan-Teal for k=6
C_G2     = "#65A30D"  # Olive-Green for k=2
C_GEMMA  = "#7C3AED"  # Violet for Gemma-4 31B
C_LIGHT  = "#94A3B8"  # Cool Gray for Lightning

# ── Global Typography & Style ───────────────────────────────────────────────
def configure_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["NanumBarunGothic", "NanumGothic", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": C_GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "axes.axisbelow": True,
        "xtick.color": C_SLATE,
        "ytick.color": C_SLATE,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 10.5,
        "axes.labelcolor": C_SLATE,
        "axes.labelweight": "bold",
        "axes.titlesize": 11.2,
        "axes.titlecolor": C_INK,
        "axes.titleweight": "bold",
    })


def add_header(fig, title: str, subtitle: str, x: float = 0.045):
    if SLIDE_MODE:  # slides carry their own title; never draw the outer suptitle/subtitle
        return
    fig.text(
        x, 0.962, title,
        fontsize=14.5, fontweight="bold", color=C_INK, ha="left", va="top"
    )
    fig.text(
        x, 0.903, subtitle,
        fontsize=10.0, fontweight="normal", color=C_MUTED, ha="left", va="top"
    )


def _atomic_savefig(fig, path: Path, **kw):
    """Write to a temp file in the same dir, then os.replace -> never writes through an existing (hard-linked) inode."""
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    fig.savefig(tmp, **kw)
    os.replace(tmp, path)


def save_fig(fig, stem: str):
    check_layout(fig, stem)
    if SLIDE_MODE:
        SLIDE_DIR.mkdir(parents=True, exist_ok=True)
        png_path = SLIDE_DIR / f"{stem.replace('_v5', '_slide')}.png"
        _atomic_savefig(fig, png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        print(f"Saved {png_path.relative_to(BASE_DIR)}")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    _atomic_savefig(fig, png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    _atomic_savefig(fig, pdf_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {png_path.relative_to(BASE_DIR)} and {pdf_path.relative_to(BASE_DIR)}")


LAYOUT_REPORT = []


def check_layout(fig, stem: str):
    """Pairwise bbox test of every visible, non-empty Text artist (titles, labels, ticks, annotations, legend)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = mpl.text.Text.get_window_extent(t, r)  # text box only (Annotation's own extent also unions its arrow)
        if bb.width < 1 or bb.height < 1:
            continue
        texts.append((t, bb))
    hits = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i][1], texts[j][1]
            ov_w = min(a.x1, b.x1) - max(a.x0, b.x0)
            ov_h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ov_w > 1.0 and ov_h > 1.0:
                hits.append((texts[i][0].get_text()[:40], texts[j][0].get_text()[:40], round(ov_w), round(ov_h)))
    LAYOUT_REPORT.append((stem, len(texts), hits))


def fmt_pct(v: float, decimals: int = 0) -> str:
    return f"{v * 100:.{decimals}f}%"


def main_limit_k() -> int:
    """Output-token limit (k) of the main N-scaling runs: phase-CSV row whose folders include the N-scaling CMAS folder."""
    ep = pd.read_csv(DATA_DIR / "fig1_cactus_episodes.csv")
    ph = pd.read_csv(DATA_DIR / "fig2_phase_curves.csv")
    folder = ep[ep["structure"] == "CMAS"]["folder"].iloc[0]
    return int(ph[ph["folders"].str.split(";").apply(lambda fs: folder in fs)]["limit_k"].iloc[0])


def cactus_xy(df_sub: pd.DataFrame, x_max: float):
    """Build exact anytime step curve: fraction of all n episodes completed with calls <= B."""
    n = len(df_sub)
    succ_calls = np.sort(df_sub.loc[df_sub["success"] == 1, "calls"].to_numpy(dtype=float))
    xs = [0.0]
    ys = [0.0]
    done = 0
    for c in succ_calls:
        done += 1
        xs.append(c)
        ys.append(done / n * 100.0)
    if xs[-1] < x_max:
        xs.append(x_max)
        ys.append(ys[-1])
    return np.array(xs), np.array(ys)


# =============================================================================
# FIGURE 1: Team Scaling (Success + Calls) & Budget-Constrained Cactus Curve
# =============================================================================
def make_fig1():
    df_sc = pd.read_csv(DATA_DIR / "fig1_scaling_continuous.csv")
    df_ep = pd.read_csv(DATA_DIR / "fig1_cactus_episodes.csv")
    df_n12 = df_ep[df_ep["group"] == "super_n12_16k"].copy()

    # Dynamic stats for annotations (all picks derived from the CSV, no fixed N)
    n_cactus = int(df_n12["robots"].iloc[0])
    last = {st: df_sc[df_sc["structure"] == st].sort_values("robots").iloc[-1] for st in ["CMAS", "GROUP", "OWN"]}
    g18, o15, c18 = last["GROUP"], last["OWN"], last["CMAS"]
    g12 = df_sc[(df_sc["structure"] == "GROUP") & (df_sc["robots"] == n_cactus)].iloc[0]
    o12 = df_sc[(df_sc["structure"] == "OWN") & (df_sc["robots"] == n_cactus)].iloc[0]
    ratio_12 = o12["median_calls"] / g12["median_calls"]
    model_name = df_n12["model"].iloc[0]
    map_set = df_sc["map_set"].iloc[0]
    # output-token limit of these runs: looked up from the phase CSV row that lists the same CMAS folder
    lim_k = main_limit_k()
    n_max_ep = int(df_sc["n"].max())
    partial_rows = df_sc[df_sc["n"] < n_max_ep]
    partial_note = " · ".join(
        f"N={int(r['robots'])} {r['structure']} n={int(r['n'])}/{n_max_ep} 부분 완료" for _, r in partial_rows.iterrows()
    )

    # Budget cutoff where GROUP k=3 hits 100%
    g3_ep = df_n12[df_n12["structure"] == "GROUP_k3"]
    own_ep = df_n12[df_n12["structure"] == "OWN"]
    cmas_ep = df_n12[df_n12["structure"] == "CMAS"]
    g3_max_calls = int(g3_ep.loc[g3_ep["success"] == 1, "calls"].max())
    g3_final_pct = g3_ep["success"].mean() * 100.0
    own_at_g3max = int(((own_ep["success"] == 1) & (own_ep["calls"] <= g3_max_calls)).sum())
    own_n = len(own_ep)
    own_pct_at_g3max = own_at_g3max / own_n * 100.0
    cmas_final_pct = cmas_ep["success"].mean() * 100.0
    n_min, n_max = int(df_sc["robots"].min()), int(df_sc["robots"].max())
    n_full = n_max_ep

    fig = plt.figure(figsize=(15.4, 5.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    fig.subplots_adjust(left=0.05, right=0.975, top=0.77, bottom=0.14)

    add_header(
        fig,
        "팀이 커지면 중앙 계획(CMAS)은 무너지고, 분산(OWN)은 비용이 폭증한다",
        f"{model_name} ({lim_k}k, {map_set}) · N={n_min}~{n_max}대 완주율·비용 확장 및 {n_cactus}대 예산 제약 완주 곡선"
        + (f" ({partial_note})" if partial_note else ""),
        x=0.05
    )

    styles = {
        "CMAS":  dict(color=C_CMAS,  marker="o", lw=2.5, ms=6.8, label="CMAS (중앙)"),
        "GROUP": dict(color=C_GROUP, marker="s", lw=2.8, ms=6.8, label="GROUP (k=3)"),
        "OWN":   dict(color=C_OWN,   marker="^", lw=2.3, ms=6.8, label="OWN (완전 분산)"),
    }

    # ── Panel A: Success Rate vs Robots N ──
    for struct in ["OWN", "CMAS", "GROUP"]:
        sub = df_sc[df_sc["structure"] == struct].sort_values("robots")
        st = styles[struct]
        x = sub["robots"].to_numpy()
        y = sub["success_rate"].to_numpy() * 100.0
        lo = sub["wilson_lo"].to_numpy() * 100.0
        hi = sub["wilson_hi"].to_numpy() * 100.0
        ax1.fill_between(x, lo, hi, color=st["color"], alpha=0.09, zorder=1)
        ax1.plot(
            x, y, color=st["color"], marker=st["marker"], lw=st["lw"],
            markersize=st["ms"], markeredgecolor="white", markeredgewidth=0.9, zorder=3
        )

    # Direct line-end labels on Panel A (anchored at each series' last data point)
    k_grp = int(df_n12[df_n12["structure"] == "GROUP_k3"]["k"].iloc[0])  # k of the plotted GROUP series
    def nlab(r):
        return f" (n={int(r['n'])})" if int(r["n"]) < n_full else ""
    ax1.annotate(f"GROUP (k={k_grp})\n{fmt_pct(g18['success_rate'])}{nlab(g18)}", (g18["robots"], g18["success_rate"] * 100),
                 xytext=(7, 0), textcoords="offset points",
                 color=C_GROUP, fontsize=9.2, fontweight="bold", va="center", ha="left")
    ax1.annotate(f"OWN\n{fmt_pct(o15['success_rate'])}{nlab(o15)}", (o15["robots"], o15["success_rate"] * 100),
                 xytext=(7, 4), textcoords="offset points",
                 color=C_OWN, fontsize=9.0, fontweight="bold", va="center", ha="left")
    ax1.annotate(f"CMAS\n{fmt_pct(c18['success_rate'])}{nlab(c18)}", (c18["robots"], c18["success_rate"] * 100),
                 xytext=(7, 0), textcoords="offset points",
                 color=C_CMAS, fontsize=9.2, fontweight="bold", va="center", ha="left")

    ax1.set_title("A. 팀 규모별 완주율", loc="left", pad=10)
    ax1.set_xlabel("로봇 수 N (대)")
    ax1.set_ylabel("완주율 (%)")
    n_ticks = sorted(df_sc["robots"].unique())
    x_pad = (n_max - n_min) * 0.055
    ax1.set_xticks(n_ticks)
    ax1.set_xlim(n_min - x_pad, n_max + (n_max - n_min) * 0.34)
    ax1.set_ylim(-5, 112)
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    # ── Panel B: Median LLM Calls (log) vs Robots N ──
    for struct in ["CMAS", "GROUP", "OWN"]:
        sub = df_sc[df_sc["structure"] == struct].sort_values("robots")
        st = styles[struct]
        x = sub["robots"].to_numpy()
        y = sub["median_calls"].to_numpy()
        q25 = sub["q25_calls"].to_numpy()
        q75 = sub["q75_calls"].to_numpy()
        ax2.fill_between(x, q25, q75, color=st["color"], alpha=0.12, zorder=1)
        ax2.plot(
            x, y, color=st["color"], marker=st["marker"], lw=st["lw"],
            markersize=st["ms"], markeredgecolor="white", markeredgewidth=0.9, zorder=3
        )

    ax2.set_yscale("log")
    ax2.set_title("B. 팀 규모별 LLM 호출 비용 (로그)", loc="left", pad=10)
    ax2.set_xlabel("로봇 수 N (대)")
    ax2.set_ylabel("에피소드당 중앙값 LLM 호출 수")
    ax2.set_xticks(n_ticks)
    ax2.set_xlim(n_min - x_pad, n_max + (n_max - n_min) * 0.34)
    ax2.set_yticks([t for t in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
                    if df_sc["q25_calls"].min() * 0.7 <= t <= df_sc["q75_calls"].max() * 1.3])
    ax2.get_yaxis().set_major_formatter(mticker.ScalarFormatter())

    # Direct line-end labels on Panel B
    ax2.annotate(f"OWN\n{o15['median_calls']:.1f}회", (o15["robots"], o15["median_calls"]),
                 xytext=(7, 6), textcoords="offset points",
                 color=C_OWN, fontsize=9.2, fontweight="bold", va="center", ha="left")
    ax2.annotate(f"GROUP\n{g18['median_calls']:.1f}회", (g18["robots"], g18["median_calls"]),
                 xytext=(7, 0), textcoords="offset points",
                 color=C_GROUP, fontsize=9.2, fontweight="bold", va="center", ha="left")
    c_fail_note = "\n(대부분 실패)" if c18["success_rate"] < 0.5 else ""
    ax2.annotate(f"CMAS\n{c18['median_calls']:.1f}회{c_fail_note}", (c18["robots"], c18["median_calls"]),
                 xytext=(7, 0), textcoords="offset points",
                 color=C_CMAS, fontsize=8.8, fontweight="bold", va="center", ha="left")

    # Crisp 1-arrow callout on Panel B
    ax2.annotate(
        f"GROUP (k={k_grp}): {int(g18['robots'])}대까지 {fmt_pct(g18['success_rate'])}\nN={int(g12['robots'])} 기준 OWN 대비 {ratio_12:.1f}× 절감",
        xy=(g12["robots"], g12["median_calls"]),
        xytext=(0.03, 0.97), textcoords="axes fraction", va="top",
        fontsize=8.8, fontweight="bold", color=C_GROUP,
        arrowprops=dict(arrowstyle="->", color=C_GROUP, lw=1.3, connectionstyle="arc3,rad=0.14")
    )
    ax2.set_ylim(df_sc["q25_calls"].min() * 0.7, df_sc["q75_calls"].max() * 2.4)

    # ── Panel C: Anytime Budget-Constrained Completion Curve (N=12) ──
    x_max = float(df_n12["calls"].max()) * 1.05
    for struct, st_key, label in [
        ("CMAS", "CMAS", "CMAS"),
        ("GROUP_k3", "GROUP", "GROUP (k=3)"),
        ("OWN", "OWN", "OWN"),
    ]:
        sub = df_n12[df_n12["structure"] == struct]
        xs, ys = cactus_xy(sub, x_max)
        st = styles[st_key]
        ax3.step(xs, ys, where="post", color=st["color"], lw=st["lw"], zorder=3)
        # Subtle filled area under GROUP to emphasize dominance
        if struct == "GROUP_k3":
            ax3.fill_between(xs, 0, ys, step="post", color=C_GROUP, alpha=0.07, zorder=1)

    # Vertical dashed guide at g3_max_calls showing GROUP vs OWN gap
    ax3.axvline(g3_max_calls, color=C_GROUP, ls=":", lw=1.4, alpha=0.8, zorder=2)
    ax3.scatter([g3_max_calls], [g3_final_pct], color=C_GROUP, s=55, zorder=5, edgecolor="white", lw=1.0)
    ax3.scatter([g3_max_calls], [own_pct_at_g3max], color=C_OWN, s=55, zorder=5, edgecolor="white", lw=1.0)
    ax3.annotate(
        "", xy=(g3_max_calls, g3_final_pct - 2.5), xytext=(g3_max_calls, own_pct_at_g3max + 3.0),
        arrowprops=dict(arrowstyle="<->", color=C_SLATE, lw=1.2)
    )
    ax3.text(
        g3_max_calls - x_max * 0.015, (own_pct_at_g3max + cmas_final_pct) / 2.0,
        f"예산 {g3_max_calls}호출:\nGROUP {g3_final_pct:.0f}%\nvs OWN {own_pct_at_g3max:.0f}%",
        color=C_INK, fontsize=8.5, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFFFFF", ec=C_GRID, alpha=0.95)
    )

    # Direct curve labels on Panel C
    # Labels anchored on the curves themselves: GROUP at its median-success budget, OWN at its 75%-point
    g3_succ = np.sort(g3_ep.loc[g3_ep["success"] == 1, "calls"].to_numpy(dtype=float))
    own_succ = np.sort(own_ep.loc[own_ep["success"] == 1, "calls"].to_numpy(dtype=float))
    g_mid = g3_succ[len(g3_succ) // 2]
    ax3.annotate(f"GROUP (k={k_grp})", (g_mid, (len(g3_succ) // 2 + 1) / len(g3_ep) * 100),
                 xytext=(-8, 6), textcoords="offset points",
                 color=C_GROUP, fontsize=9.3, fontweight="bold", ha="right", va="bottom")
    o_idx = int(len(own_succ) * 0.75)
    ax3.annotate("OWN", (own_succ[o_idx], (o_idx + 1) / own_n * 100),
                 xytext=(8, -4), textcoords="offset points",
                 color=C_OWN, fontsize=9.3, fontweight="bold", ha="left", va="top")
    ax3.annotate(f"CMAS ({cmas_final_pct:.0f}% 정지)", (x_max, cmas_final_pct),
                 xytext=(-4, 5), textcoords="offset points",
                 color=C_CMAS, fontsize=8.9, fontweight="bold", ha="right", va="bottom")

    ax3.set_title(f"C. {n_cactus}대 예산 제약 완주 곡선 (비용 포함 분리)", loc="left", pad=10)
    ax3.set_xlabel("허용 LLM 호출 예산 B (회)")
    ax3.set_ylabel("예산 이내 완주율 P(성공 ∧ 호출≤B)")
    ax3.set_xlim(0, x_max)
    ax3.set_ylim(-5, 112)
    ax3.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5, integer=True))
    ax3.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    save_fig(fig, "fig1_scaling_v5")


# =============================================================================
# FIGURE 2: Token Demand Survival Curve S(L) + Staggered Phase Transitions
# =============================================================================
def make_fig2():
    df_km = pd.read_csv(DATA_DIR / "fig2_token_demand_ecdf.csv")
    df_ph = pd.read_csv(DATA_DIR / "fig2_phase_curves.csv")

    km_step = df_km[df_km["record_type"] == "km_step"].copy()
    km_grid = df_km[df_km["record_type"] == "km_grid"].copy()

    ref_k = float(main_limit_k())
    nim_all = df_ph[df_ph["series"] == "NIM"]
    nim_lims = sorted(nim_all["limit_k"].unique())
    cuts = [int(v) for v in nim_lims[1:-1]]  # interior tested limits (exclude lowest/highest)
    km_lo, km_hi = float(km_grid["limit_k"].min()), float(km_grid["limit_k"].max())
    k_of = {st: int(km_grid[km_grid["structure"] == st]["k"].iloc[0]) for st in ["CMAS", "GROUP", "OWN"]}
    # Dynamic S(ref) values for callout
    s16 = {
        st: km_grid[(km_grid["structure"] == st) & (km_grid["limit_k"] == ref_k)]["km_survival"].iloc[0]
        for st in ["CMAS", "GROUP", "OWN"]
    }
    n_tot = {
        st: int(km_grid[km_grid["structure"] == st]["n_total"].iloc[0])
        for st in ["CMAS", "GROUP", "OWN"]
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.subplots_adjust(left=0.06, right=0.96, top=0.77, bottom=0.14, wspace=0.26)

    add_header(
        fig,
        "출력 한도를 낮추면 CMAS가 먼저, 그다음 GROUP이 무너진다",
        f"{nim_all['model'].iloc[0]}, 로봇 {int(nim_all['robots'].iloc[0])}대({nim_all['map_set'].iloc[0]}) · 라운드 1 출력 토큰 수요 생존곡선(n={sum(n_tot.values())}호출)과 한도별 완주율 상전이",
        x=0.06
    )

    colors = {"CMAS": C_CMAS, "GROUP": C_GROUP, "OWN": C_OWN}
    markers = {"CMAS": "o", "GROUP": "s", "OWN": "^"}

    # ── Panel A: Exact KM Survival Curve S_hat(L) = P(output > L) ──
    for cut in cuts:
        ax1.axvline(cut, color=C_SPINE, ls="--", lw=1.0, alpha=0.75, zorder=1)
        ax1.text(cut, 103.5, f"{cut}k", color=C_MUTED, fontsize=8.8, fontweight="bold", ha="center", va="bottom")

    for struct in ["CMAS", "GROUP", "OWN"]:
        sub = km_step[(km_step["structure"] == struct) & (km_step["limit_k"] > km_lo)].sort_values("limit_k")
        g4 = km_grid[(km_grid["structure"] == struct) & (km_grid["limit_k"] == km_lo)]["km_survival"].iloc[0] * 100.0
        xs = np.concatenate([[km_lo], sub["limit_k"].to_numpy(), [km_hi]])
        ys = np.concatenate([[g4], sub["km_survival"].to_numpy() * 100.0, [sub["km_survival"].iloc[-1] * 100.0]])
        ax1.step(xs, ys, where="post", color=colors[struct], lw=2.6, zorder=3)
        ax1.fill_between(xs, 0, ys, step="post", color=colors[struct], alpha=0.05, zorder=1)

    # Mark exact dots at 16k
    for struct in ["CMAS", "GROUP", "OWN"]:
        ax1.scatter([ref_k], [s16[struct] * 100], color=colors[struct], s=48, zorder=5, edgecolor="white", lw=0.9)

    # Direct labels near each curve (zero overlap with curves)
    # Labels anchored where each survival curve crosses a level (interpolated on the KM grid)
    def x_at(st, level):
        g = km_grid[km_grid["structure"] == st].sort_values("limit_k")
        below = g[g["km_survival"] <= level]
        return float(below["limit_k"].iloc[0]) if len(below) else km_hi
    lab_spec = {  # structure: (survival level to anchor, offset pts, ha, va)
        "CMAS":  (0.30, (8, 10), "left", "bottom"),
        "OWN":   (0.40, (-10, -10), "right", "top"),
    }
    # GROUP: in the GROUP-CMAS gap, left edge midway between the reference limit and the highest interior cut
    def s_at(st, x):
        g = km_grid[km_grid["structure"] == st].sort_values("limit_k")
        return float(np.interp(x, g["limit_k"], g["km_survival"])) * 100
    x_g = (ref_k + cuts[-1]) / 2.0 - 2.0
    ax1.text(x_g, s_at("GROUP", x_g) + 1.5, f"GROUP (k={k_of['GROUP']})\nn={n_tot['GROUP']}",
             color=colors["GROUP"], fontsize=9.2, fontweight="bold", ha="left", va="bottom")
    for st, (lvl, off, ha, va) in lab_spec.items():
        xa = x_at(st, lvl)
        ya = km_grid[(km_grid["structure"] == st) & (km_grid["limit_k"] == xa)]["km_survival"].iloc[0] * 100
        ax1.annotate(f"{st} (k={k_of[st]})\nn={n_tot[st]}", (xa, ya), xytext=off, textcoords="offset points",
                     color=colors[st], fontsize=9.2, fontweight="bold", ha=ha, va=va)

    # Single crisp takeaway note at 16k (kept 100% inside Panel A)
    ax1.text(
        0.985, 0.875,
        f"{ref_k:.0f}k 절단 위험 P(출력>{ref_k:.0f}k)\nCMAS {s16['CMAS']*100:.0f}% · GROUP {s16['GROUP']*100:.0f}% · OWN {s16['OWN']*100:.0f}%",
        color=C_INK, fontsize=8.4, fontweight="bold", ha="right", va="top", transform=ax1.transAxes,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec=C_GRID, lw=0.9)
    )

    ax1.set_title(r"A. 라운드 1 실제 토큰 수요 생존곡선  $\hat{S}(L) = P(\mathrm{output} > L)$", loc="left", pad=14)
    ax1.set_xlabel("출력 토큰 한도 L (×1,024 토큰)")
    ax1.set_ylabel(r"한도 초과 확률 $\hat{S}(L)$ (%)")
    ax1.set_xlim(km_lo, km_hi + (km_hi - km_lo) * 0.05)
    ax1.set_ylim(-4, 111)
    km_ticks = list(range(int(km_lo), int(km_hi) + 1, 4))
    ax1.set_xticks(km_ticks)
    ax1.set_xticklabels([f"{k}k" for k in km_ticks])
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    # ── Panel B: Staggered Phase-Transition Curves ──
    nim = df_ph[df_ph["series"] == "NIM"].copy()
    or_df = df_ph[df_ph["series"] == "OpenRouter"].copy()

    # Reference bands/lines matching Panel A
    for cut in cuts:
        ax2.axvline(cut, color=C_SPINE, ls="--", lw=0.9, alpha=0.55, zorder=1)

    # Layer line widths so all 3 lines stay traceable along shared 100% plateau without altering values
    lw_map = {"CMAS": 4.4, "GROUP": 3.0, "OWN": 1.8}
    ls_map = {"CMAS": "-", "GROUP": "-", "OWN": "-"}
    for idx_z, struct in enumerate(["CMAS", "GROUP", "OWN"]):
        sub = nim[nim["structure"] == struct].sort_values("limit_k")
        x = sub["limit_k"].to_numpy()
        y = sub["success_rate"].to_numpy() * 100.0
        ax2.plot(x, y, color=colors[struct], lw=lw_map[struct], ls=ls_map[struct], zorder=3 + idx_z * 0.2)
        for _, row in sub.iterrows():
            is_partial = row["status"] == "partial"
            ax2.scatter(
                [row["limit_k"]], [row["success_rate"] * 100.0],
                color="white" if is_partial else colors[struct],
                edgecolor=colors[struct],
                marker=markers[struct],
                s=76 if not is_partial else 86,
                linewidths=2.0 if is_partial else 1.0,
                zorder=5 + idx_z * 0.1
            )

    # OpenRouter hollow diamond markers
    for _, row in or_df.iterrows():
        st = row["structure"]
        ax2.scatter(
            [row["limit_k"]], [row["success_rate"] * 100.0],
            facecolor="white", edgecolor=colors[st], marker="D",
            s=78, linewidths=2.0, zorder=6
        )

    # Direct clean labels for each curve & OpenRouter points (100% dynamic)
    def jump(st):
        """Largest success-rate jump between consecutive NIM limits for one structure -> (row_lo, row_hi)."""
        g = nim[nim["structure"] == st].sort_values("limit_k").reset_index(drop=True)
        d = g["success_rate"].diff()
        i = int(d.idxmax())
        return g.iloc[i - 1], g.iloc[i]
    star = lambda r: "*" if r["status"] == "partial" else ""
    pnote = lambda r: ", 부분 완료" if r["status"] == "partial" else ""
    c16, c24 = jump("CMAS")
    g12, g16 = jump("GROUP")
    o12 = nim[nim["structure"] == "OWN"].sort_values("limit_k").iloc[0]

    ax2.annotate(
        f"OWN: {int(o12['limit_k'])}k에서도 {fmt_pct(o12['success_rate'])}\n({int(o12['successes'])}/{int(o12['n'])}{star(o12)}{pnote(o12)})",
        xy=(o12["limit_k"], o12["success_rate"] * 100), xytext=(-62, -46), textcoords="offset points",
        color=C_OWN, fontsize=8.8, fontweight="bold", ha="left", va="top",
        arrowprops=dict(arrowstyle="->", color=C_OWN, lw=1.2)
    )
    ax2.annotate(
        f"GROUP: {int(g12['limit_k'])}k→{int(g16['limit_k'])}k\n급반등 ({fmt_pct(g12['success_rate'])}→{fmt_pct(g16['success_rate'])})",
        xy=((g12["limit_k"] + g16["limit_k"]) / 2, (g12["success_rate"] + g16["success_rate"]) / 2 * 100),
        xytext=(0.04, 0.36), textcoords="axes fraction", ha="left", va="center",
        color=C_GROUP, fontsize=8.6, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_GROUP, lw=1.2)
    )
    ax2.annotate(
        f"CMAS: {int(c16['limit_k'])}k→{int(c24['limit_k'])}k 급반등\n({fmt_pct(c16['success_rate'])} → {fmt_pct(c24['success_rate'])})",
        xy=((c16["limit_k"] + c24["limit_k"]) / 2, (c16["success_rate"] + c24["success_rate"]) / 2 * 100),
        xytext=(34, -40), textcoords="offset points", ha="left", va="center",
        color=C_CMAS, fontsize=8.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_CMAS, lw=1.2)
    )

    # OpenRouter callout labels: one per OR row, placed on the side (left/right of the marker) where the
    # nearest NIM line, sampled just beside the marker, is furthest from the label height.
    def side_clearance(x0, y0, dx):
        xs = x0 + dx
        d = np.inf
        for st_ in ["CMAS", "GROUP", "OWN"]:
            g = nim[nim["structure"] == st_].sort_values("limit_k")
            if g["limit_k"].min() <= xs <= g["limit_k"].max():
                d = min(d, abs(np.interp(xs, g["limit_k"], g["success_rate"] * 100.0) - y0))
        return d
    for _, r in or_df.iterrows():
        x0, y0 = float(r["limit_k"]), float(r["success_rate"]) * 100.0
        shared = side_clearance(x0, y0, +0.75) > side_clearance(x0, y0, -0.75)
        ax2.annotate(
            f"OR {r['structure']} {fmt_pct(r['success_rate'])}\n({int(r['successes'])}/{int(r['n'])}{star(r)})",
            (r["limit_k"], r["success_rate"] * 100), xytext=(9 if shared else -9, 0), textcoords="offset points",
            color=colors[r["structure"]], fontsize=8.3, fontweight="bold", ha="left" if shared else "right", va="center"
        )

    # Compact 1-line legend at bottom-right
    leg_elems = [
        Line2D([0], [0], color=C_SLATE, lw=2.2, marker="o", ms=5.5, label="NIM (실선·채움)"),
        Line2D([0], [0], color="none", marker="D", mfc="white", mec=C_SLATE, mew=1.8, ms=6.5, label="OpenRouter (빈 마름모)"),
    ]
    if (df_ph[df_ph["series"].isin(["NIM", "OpenRouter"])]["status"] == "partial").any():
        leg_elems.append(Line2D([0], [0], color="none", marker="", label=f"*부분 완료 (n<{int(nim['n_target'].max())})"))
    ax2.legend(handles=leg_elems, loc="lower right", frameon=True, facecolor="#FFFFFF",
               edgecolor=C_GRID, fontsize=8.2, handletextpad=0.5, borderpad=0.45)

    ax2.set_title("B. 출력 한도별 완주율 3구간 상전이", loc="left", pad=14)
    ax2.set_xlabel("출력 토큰 한도 L (×1,024 토큰)")
    ax2.set_ylabel("완주율 (%)")
    ph_lo = float(df_ph["limit_k"].min()); ph_hi = float(df_ph["limit_k"].max())
    ax2.set_xlim(ph_lo - (ph_hi - ph_lo) * 0.06, ph_hi + (ph_hi - ph_lo) * 0.08)
    ax2.set_ylim(-5, 111)
    ph_ticks = list(range(int(ph_lo), int(ph_hi) + 1, 4))
    ax2.set_xticks(ph_ticks)
    ax2.set_xticklabels([f"{k}k" for k in ph_ticks])
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    save_fig(fig, "fig2_budget_waterfall_v5")


# =============================================================================
# FIGURE 3: 12-Robot k-Sweep Pareto Path + Bolt 4B High-Density Staircase
# =============================================================================
def make_fig3():
    df = pd.read_csv(DATA_DIR / "fig3_ksweep_h12_dr.csv")
    ks = df[df["group"] == "ksweep"].sort_values("k", ascending=False).copy()
    h12 = df[df["group"] == "bolt_h12"].copy()

    # Sweet spot = cheapest (median calls) k among those with the top success rate; computed, not assumed
    top_sr = ks["success_rate"].max()
    k3 = ks[ks["success_rate"] == top_sr].sort_values("median_calls").iloc[0]
    k_best = int(k3["k"])
    k1 = ks[ks["k"] == ks["k"].min()].iloc[0]
    call_saving = (1.0 - k3["median_calls"] / k1["median_calls"]) * 100.0
    # Context strings looked up from the ladder CSV via shared folder names
    lad = pd.read_csv(DATA_DIR / "fig5_ladder_dr.csv")
    def lad_row_for(folders: str):
        fs = set(folders.split(";"))
        m = lad[lad["folders"].str.split(";").apply(lambda x: bool(fs & set(x)))]
        return m.iloc[0]
    ks_ctx = lad_row_for(";".join(ks["folders"]))
    h12_ctx = lad_row_for(h12["folders"].iloc[0])
    ks_robots = int(np.prod([int(v) for v in ks_ctx["rung_label"].split(":")[1].split()[0].split("x")]))
    h12_robots = int(np.prod([int(v) for v in h12_ctx["rung_label"].split(":")[1].split()[0].split("x")]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.96, top=0.77, bottom=0.14, wspace=0.26)

    add_header(
        fig,
        f"로봇 {ks_robots}대에서는 그룹 분할(k={k_best})이 최적 균형점이며, 고밀도 소형 모델에서도 분산이 붕괴를 막는다",
        f"좌: {ks_ctx['model']} ({ks_robots}대, {int(ks_ctx['limit_k'])}k) 그룹 크기 k-스윕 파레토 경로 · "
        f"우: {h12_ctx['model']} 고밀도 h12 ({h12_robots}대, {int(h12_ctx['boxes'])}상자) 완주율과 부분 배송률",
        x=0.06
    )

    # ── Panel A: Clean Pareto Path k=12 -> 6 -> 3 -> 2 -> 1 ──
    node_palette = [C_CMAS, C_G6, C_GROUP, C_G2, C_OWN]  # assigned largest k -> smallest k
    node_colors = {int(k): node_palette[i % len(node_palette)] for i, k in enumerate(ks["k"])}
    node_colors[k_best] = C_GROUP
    xs = ks["median_calls"].to_numpy()
    ys = ks["success_rate"].to_numpy() * 100.0

    # Connect trajectory k=12 -> 6 -> 3 -> 2 -> 1
    ax1.plot(xs, ys, color=C_MUTED, lw=1.8, ls="-", alpha=0.65, zorder=2)
    # Directional arrows along segments
    for i in range(len(xs) - 1):
        ax1.annotate(
            "", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
            arrowprops=dict(arrowstyle="-|>", color=C_MUTED, lw=1.3, shrinkA=10, shrinkB=10, alpha=0.75),
            zorder=2
        )

    # Horizontal IQR bars for calls
    for _, r in ks.iterrows():
        c = node_colors[int(r["k"])]
        ax1.plot([r["q25_calls"], r["q75_calls"]],
                 [r["success_rate"] * 100, r["success_rate"] * 100],
                 color=c, lw=2.2, alpha=0.35, zorder=2)

    # Soft emerald highlight ring around k=3 (sized so it never kisses k=2)
    ax1.scatter([k3["median_calls"]], [k3["success_rate"] * 100],
                s=430, facecolor="#DCFCE7", edgecolor=C_GROUP, lw=2.0, alpha=0.85, zorder=3)

    # Nodes
    for _, r in ks.iterrows():
        k_val = int(r["k"])
        c = node_colors[k_val]
        sz = 130 if k_val == 3 else 95
        ax1.scatter([r["median_calls"]], [r["success_rate"] * 100],
                    color=c, s=sz, edgecolor="white", lw=1.4, zorder=4)

    # Node labels (carefully positioned with zero overlap)
    k_max, k_min = int(ks["k"].max()), int(ks["k"].min())
    for _, r in ks.iterrows():
        k_val = int(r["k"])
        if k_val == k_best:
            continue
        lbl = r["label"]
        if k_val == k_max:
            dx, dy, ha, va = 4, -12, "left", "top"
        elif k_val == k_min:
            dx, dy, ha, va = 0, -14, "center", "top"
        elif k_val > k_best:
            dx, dy, ha, va = -8, 10, "right", "bottom"
        else:
            dx, dy, ha, va = 6, 12, "left", "bottom"
        c = node_colors[k_val]
        ax1.annotate(
            f"{lbl}\n{fmt_pct(r['success_rate'])} · {r['median_calls']:.1f}회",
            xy=(r["median_calls"], r["success_rate"] * 100),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.8, fontweight="bold", color=c, ha=ha, va=va
        )

    # Highlight callout for k=3 optimal sweet spot
    ax1.annotate(
        f"{k3['label']} 최적 균형점\n{fmt_pct(k3['success_rate'])} 완주 · {k3['median_calls']:.1f}호출\n({k1['structure']} 대비 {call_saving:.0f}% 절감)",
        xy=(k3["median_calls"], k3["success_rate"] * 100 - 3.5),
        xytext=(-22, -128), textcoords="offset points", ha="left",
        fontsize=9.2, fontweight="bold", color=C_GROUP,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec=C_GROUP, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_GROUP, lw=1.6, connectionstyle="arc3,rad=-0.16")
    )

    ax1.text(0.03, 0.965, "↖ 더 적은 호출 · 더 높은 완주율 (이상적)", transform=ax1.transAxes,
             color=C_MUTED, fontsize=8.5, fontweight="bold", ha="left", va="center")

    ax1.set_xscale("log")
    ax1.set_title(f"A. 그룹 크기 k-스윕 파레토 경로 ({ks_ctx['model']}, N={ks_robots})", loc="left", pad=10)
    ax1.set_xlabel("에피소드당 중앙값 LLM 호출 수 (로그 축, 가로 막대=IQR)")
    ax1.set_ylabel("완주율 (%)")
    x_lo, x_hi = ks["q25_calls"].min() * 0.85, ks["q75_calls"].max() * 1.45
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(-5, 118)
    ax1.set_xticks([t for t in [5, 10, 20, 40, 60, 100, 150, 200, 300, 500] if x_lo <= t <= x_hi])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    # ── Panel B: Bolt 4B h12 Staircase (Success Bar + Partial Delivery Ratio Diamond) ──
    order = ["CMAS", "GROUP-dp", "GROUP", "OWN-dp", "OWN"]  # display order (selection keys)
    h12 = h12.set_index("label").loc[order].reset_index()
    bar_colors = [C_CMAS, "#6EE7B7", C_GROUP, "#FCA5A5", C_OWN]
    x_pos = np.arange(len(h12))
    sr = h12["success_rate"].to_numpy() * 100.0
    dr = h12["mean_dr"].to_numpy() * 100.0

    bars = ax2.bar(x_pos, sr, width=0.56, color=bar_colors, edgecolor="white", linewidth=1.2, zorder=3)

    # Subtle hatch for partial OWN-dp
    for i, (_, r) in enumerate(h12.iterrows()):
        if r["status"] == "partial":
            bars[i].set_hatch("//")
            bars[i].set_edgecolor(C_OWN)

    # Partial Delivery Ratio (DR%) overlay curve + gold diamonds
    ax2.plot(x_pos, dr, color=C_INK, ls=":", lw=1.6, alpha=0.8, zorder=4)
    ax2.scatter(x_pos, dr, marker="D", s=82, facecolor="#F59E0B", edgecolor=C_INK, lw=1.3, zorder=5)

    # Clean non-overlapping labels for both bars and diamonds
    for i, (_, r) in enumerate(h12.iterrows()):
        s_val = r["success_rate"] * 100.0
        d_val = r["mean_dr"] * 100.0
        star = "*" if r["status"] == "partial" else ""
        # Bar label
        if s_val >= 28:
            txt_col = "#FFFFFF" if r["label"] in ("GROUP", "OWN") else C_INK
            ax2.text(i, s_val * 0.50, f"완주\n{s_val:.0f}%{star}",
                     color=txt_col, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=6)
        else:
            ax2.text(i, 4.0, f"완주 {s_val:.0f}%",
                     color=C_CMAS, fontsize=8.8, fontweight="bold", ha="center", va="bottom", zorder=6)
        # Diamond label (always cleanly above diamond, offset left for i=0 to avoid dotted line)
        dy_off = 4.2 if d_val < 96 else 3.8
        if i == 0:
            ax2.text(i, d_val - 7.0, f"배송 {d_val:.1f}%",
                     color="#B45309", fontsize=8.8, fontweight="bold", ha="center", va="top", zorder=6)
        else:
            ax2.text(i, min(d_val + dy_off, 108.5), f"{d_val:.1f}%",
                     color="#B45309", fontsize=8.8, fontweight="bold", ha="center", va="bottom", zorder=6)

    # Direct callout on CMAS syntax collapse vs partial progress (placed cleanly in open upper-left space)
    cmas_r = h12.iloc[0]
    ax2.annotate(
        f"완주 {cmas_r['success_rate']*100:.0f}% (구문오류 위주)\n상자 절반({cmas_r['mean_dr']*100:.1f}%)은 배송",
        xy=(0.0, cmas_r["mean_dr"] * 100 + 3.0), xytext=(-0.44, 102),
        fontsize=8.1, fontweight="bold", color=C_SLATE, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec=C_GRID, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.2, connectionstyle="arc3,rad=0.14")
    )

    # Clean compact legend (no duplicate diamond glyph)
    leg = [
        FancyBboxPatch((0, 0), 1, 1, fc=C_GROUP, ec="none"),
        Line2D([0], [0], color=C_INK, ls=":", lw=1.4, marker="D", mfc="#F59E0B", mec=C_INK, ms=6.8)
    ]
    ax2.legend(leg, ["막대: 에피소드 완주율", "마름모: 평균 상자 배송률 (DR%)"],
               loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.3)

    x_labels = [f"{r['label']}{'*' if r['status']=='partial' else ''}\n({int(r['successes'])}/{int(r['n'])})"
                for _, r in h12.iterrows()]
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, fontsize=9.0, fontweight="bold")
    ax2.set_title(f"B. 고밀도 소형 모델 계단식 개선 ({h12_ctx['model']} h12, {int(h12_ctx['boxes'])}상자)", loc="left", pad=10)
    ax2.set_ylabel("비율 (%)")
    ax2.set_ylim(0, 116)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    part = h12[h12["status"] == "partial"]
    part_note = " · ".join(f"* {r['label']}: n={int(r['n'])}/{int(r['n_target'])} 부분 완료" for _, r in part.iterrows())
    foot = (part_note + " · " if part_note else "") + "-dp: 결정론적 해시 문(door) 우선순위를 켠 조건"
    ax2.text(0.0, -0.17, foot, transform=ax2.transAxes, fontsize=8.1, color=C_MUTED, ha="left")

    save_fig(fig, "fig3_decomposition_density_v5")


# =============================================================================
# FIGURE 4: 3-Robot Physical Scale (No-Fault Speed + Time-Resolved Recovery D(t))
# =============================================================================
def make_fig4():
    df_mk = pd.read_csv(DATA_DIR / "fig4_roi3_makespan.csv")
    df_dc = pd.read_csv(DATA_DIR / "fig4_roi3v2_delivery_curves.csv")
    df_ev = pd.read_csv(DATA_DIR / "fig4_roi3v2_events.csv")

    mk_a = df_mk[df_mk["mode"] == "async_none"].copy()
    sync = df_mk[df_mk["mode"] == "sync_far2"].copy()

    # Dynamic speedup & door collision metrics
    u_cmas = mk_a[(mk_a["model"] == "Ultra 550B") & (mk_a["structure"] == "CMAS")].iloc[0]
    u_own  = mk_a[(mk_a["model"] == "Ultra 550B") & (mk_a["structure"] == "OWN")].iloc[0]
    u_sp   = u_own["makespan_med_s"] / u_cmas["makespan_med_s"]

    g_cmas = mk_a[(mk_a["model"] == "GLM-5.3-Flash") & (mk_a["structure"] == "CMAS")].iloc[0]
    g_own  = mk_a[(mk_a["model"] == "GLM-5.3-Flash") & (mk_a["structure"] == "OWN")].iloc[0]
    g_sp   = g_own["makespan_med_s"] / g_cmas["makespan_med_s"]

    sync_model = sync["model"].iloc[0]
    s_cmas_col = sync[sync["structure"] == "CMAS"]["door_collisions_per_ep"].iloc[0]
    s_own_col  = sync[sync["structure"] == "OWN"]["door_collisions_per_ep"].iloc[0]

    # Bolt poffm4 events
    ev_b = df_ev[df_ev["model"] == "Bolt 4B"].set_index("structure")
    ev_cmas = ev_b.loc["CMAS"]
    ev_own  = ev_b.loc["OWN"]
    ev_hyb  = ev_b.loc["HYBRID"]

    others_best = max(ev_cmas["success_rate"], ev_own["success_rate"])
    hyb_only = "만" if ev_hyb["success_rate"] > others_best else "도"
    hb_main = int(mk_a[(mk_a["model"] == "Bolt 4B") & (mk_a["structure"] == "HYBRID")]["hb_s"].max())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.11, right=0.96, top=0.77, bottom=0.15, wspace=0.26)

    add_header(
        fig,
        f"3대 실물 규모: 평시엔 중앙 계획이 {u_sp:.1f}배 빠르지만, 중도 단절 시 CMAS는 멈추고 하이브리드·OWN은 완주한다",
        f"비동기 3대(1×3) 실물 규모 벤치마크 · 좌: 정상 시 임무 소요 시간(n={int(u_cmas['n'])}) · 우: 중도 단절(poffm4) 시 시간별 누적 배송률(Bolt 4B, n={int(ev_hyb['n_eps'])})",
        x=0.05
    )

    # ── Panel A: Horizontal Makespan Bars (log scale) ──
    rows_spec = [
        ("GLM-5.3-Flash", "OWN",    0,   "GLM-5.3\nOWN",     C_OWN),
        ("GLM-5.3-Flash", "CMAS",   0,   "GLM-5.3\nCMAS",    C_CMAS),
        None,  # spacer
        ("Ultra 550B",    "OWN",    0,   "Ultra 550B\nOWN",  C_OWN),
        ("Ultra 550B",    "CMAS",   0,   "Ultra 550B\nCMAS", C_CMAS),
        None,  # spacer
        ("Bolt 4B",       "HYBRID", hb_main, f"Bolt 4B\nHYBRID ({hb_main}s)", C_HYBRID),
        ("Bolt 4B",       "OWN",    0,   "Bolt 4B\nOWN",     C_OWN),
        ("Bolt 4B",       "CMAS",   0,   "Bolt 4B\nCMAS",    C_CMAS),
    ]

    y_pos = []
    y_lbls = []
    cur_y = 0.0
    bar_coords = {}
    for item in rows_spec:
        if item is None:
            cur_y += 0.55
            continue
        mdl, st, hb, lbl, col = item
        row = mk_a[(mk_a["model"] == mdl) & (mk_a["structure"] == st) & (mk_a["hb_s"] == hb)].iloc[0]
        med = row["makespan_med_s"]
        q25 = row["makespan_q25_s"]
        q75 = row["makespan_q75_s"]
        ax1.barh(cur_y, med, height=0.62, color=col, alpha=0.88, edgecolor="white", lw=0.8, zorder=3)
        ax1.plot([q25, q75], [cur_y, cur_y], color=C_INK, lw=1.6, zorder=4)
        ax1.plot([q25, q25], [cur_y - 0.12, cur_y + 0.12], color=C_INK, lw=1.3, zorder=4)
        ax1.plot([q75, q75], [cur_y - 0.12, cur_y + 0.12], color=C_INK, lw=1.3, zorder=4)
        ax1.text(q75 * 1.10, cur_y, f"{med:,.0f}s",
                 color=col, fontsize=8.8, fontweight="bold", va="center", ha="left")
        y_pos.append(cur_y)
        y_lbls.append(lbl)
        bar_coords[(mdl, st)] = (cur_y, med, q75)
        cur_y += 0.88

    # Speedup badges: anchored right of each CMAS bar's value label (offset in points, no fixed x)
    for mdl, sp in [("Ultra 550B", u_sp), ("GLM-5.3-Flash", g_sp)]:
        y_c, _, q75_c = bar_coords[(mdl, "CMAS")]
        ax1.annotate(f"{mdl.split()[0].split('-')[0]}: CMAS {sp:.1f}× 빠름", (q75_c * 1.10, y_c),
                     xytext=(46, 0), textcoords="offset points",
                     color=C_CMAS, fontsize=8.9, fontweight="bold", ha="left", va="center",
                     bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec=C_CMAS, lw=0.9))

    ax1.set_xscale("log")
    ax1.grid(True, axis="x", color=C_GRID, ls="--", lw=0.7)
    ax1.grid(False, axis="y")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_lbls, fontsize=8.6, fontweight="bold")
    mk_lo, mk_hi = mk_a["makespan_q25_s"].min() * 0.6, mk_a["makespan_q75_s"].max() * 3.0
    ax1.set_xlim(mk_lo, mk_hi)
    mk_ticks = [t for t in [10, 30, 100, 300, 1000, 3000, 10000, 30000] if mk_lo <= t <= mk_hi]
    ax1.set_xticks(mk_ticks)
    ax1.set_xticklabels([f"{t:,}s" for t in mk_ticks])
    ax1.set_xlabel("중앙값 임무 소요 시간 (초, 로그 축 · 막대=IQR)")
    ax1.set_title("A. 평시(무장애) 임무 소요 시간", loc="left", pad=10)

    # Clean 1-line door collision note below Panel A
    ax1.text(
        0.0, -0.18,
        f"참고(동기 3대 far2, {sync_model}): 문(door) 충돌 CMAS {s_cmas_col:.1f} vs OWN {s_own_col:.1f}회/판",
        transform=ax1.transAxes, fontsize=8.3, color=C_SLATE, fontweight="bold", ha="left"
    )

    # ── Panel B: Time-Resolved Cumulative Delivery Curve D(t) ──
    dc_b = df_dc[df_dc["model"] == "Bolt 4B"].copy()
    curve_styles = [
        ("CMAS",   C_CMAS,   2.4, "-"),
        ("OWN",    C_OWN,    2.3, "-"),
        ("HYBRID", C_HYBRID, 2.9, "-"),
    ]
    for st, col, lw, ls in curve_styles:
        sub = dc_b[dc_b["structure"] == st].sort_values("t_s")
        t = sub["t_s"].to_numpy()
        m = sub["mean_dr"].to_numpy() * 100.0
        q25 = sub["q25_dr"].to_numpy() * 100.0
        q75 = sub["q75_dr"].to_numpy() * 100.0
        ax2.fill_between(t, q25, q75, color=col, alpha=0.13, zorder=1)
        ax2.plot(t, m, color=col, lw=lw, ls=ls, zorder=3)

    # Vertical event markers (median planner_offline & hybrid_switch)
    t_poff_c = ev_cmas["planner_offline_med_s"]
    t_poff_h = ev_hyb["planner_offline_med_s"]
    t_sw_h   = ev_hyb["hybrid_switch_med_s"]

    ax2.axvspan(t_poff_c, t_poff_h, color=C_SLATE, alpha=0.09, zorder=1)
    ax2.axvline(t_poff_h, color=C_SLATE, ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax2.axvline(t_sw_h, color=C_HYBRID, ls="--", lw=1.4, alpha=0.9, zorder=2)

    ax2.text(t_poff_h + 7, 94,
             f"플래너 단절\n({t_poff_c:.0f}~{t_poff_h:.0f}s)",
             color=C_SLATE, fontsize=8.4, fontweight="bold", ha="left", va="top")
    hyb_curve = dc_b[dc_b["structure"] == "HYBRID"].sort_values("t_s")
    y_sw = float(np.interp(t_sw_h, hyb_curve["t_s"], hyb_curve["mean_dr"])) * 100.0
    ax2.annotate(
        f"HYBRID 로컬 전환\n(중앙값 {t_sw_h:.0f}s)",
        xy=(t_sw_h, y_sw), xytext=(18, -40), textcoords="offset points",
        color=C_HYBRID, fontsize=8.6, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_HYBRID, lw=1.3)
    )

    # Direct right-edge curve labels (zero overlap)
    t_end = float(dc_b["t_s"].max())
    x_lab = t_end * 1.013
    ax2.text(x_lab, ev_hyb["final_mean_dr"] * 100 + 2.0,
             f"HYBRID: {ev_hyb['final_mean_dr']*100:.0f}% ({int(ev_hyb['successes'])}/{int(ev_hyb['n_eps'])})",
             color=C_HYBRID, fontsize=9.0, fontweight="bold", va="center", ha="left")
    ax2.text(x_lab, ev_own["final_mean_dr"] * 100 - 7.0,
             f"OWN: {ev_own['final_mean_dr']*100:.1f}% ({int(ev_own['successes'])}/{int(ev_own['n_eps'])})",
             color=C_OWN, fontsize=9.0, fontweight="bold", va="center", ha="left")
    ax2.text(x_lab, ev_cmas["final_mean_dr"] * 100,
             f"CMAS: {ev_cmas['final_mean_dr']*100:.1f}% 정지\n({int(ev_cmas['successes'])}/{int(ev_cmas['n_eps'])} 완주)",
             color=C_CMAS, fontsize=9.0, fontweight="bold", va="center", ha="left")

    # Tiny cross-model note at bottom-right of Panel B
    ev_u = df_ev[(df_ev["model"] == "Ultra 550B") & (df_ev["structure"] == "CMAS")].iloc[0]
    ev_g = df_ev[(df_ev["model"] == "GLM-5.3-Flash") & (df_ev["structure"] == "CMAS")].iloc[0]
    ax2.text(
        0.0, -0.18,
        f"동일 단절 시 타 모델 CMAS도 전원 정지: Ultra {ev_u['final_mean_dr']*100:.1f}% ({int(ev_u['successes'])}/{int(ev_u['n_eps'])}), GLM {ev_g['final_mean_dr']*100:.1f}% ({int(ev_g['successes'])}/{int(ev_g['n_eps'])})",
        transform=ax2.transAxes, fontsize=8.1, color=C_MUTED, ha="left"
    )

    ax2.set_title("B. 중도 단절(poffm4) 시 시간별 누적 배송률 D(t)", loc="left", pad=10)  # poffm4 = fault id of fig4_roi3v2_events folders
    ax2.set_xlabel("임무 경과 시간 t (초, 음영=IQR)")
    ax2.set_ylabel("평균 누적 배송률 D(t) (%)")
    ax2.set_xlim(0, t_end * 1.29)
    ax2.set_xticks([t for t in range(0, int(t_end) + 1, 100)])
    ax2.set_ylim(-4, 110)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    save_fig(fig, "fig4_3robot_hybrid_v5")


# =============================================================================
# FIGURE 5: Multi-Rung Difficulty Ladder + Sub-4B Partial DR + Failure Split
# =============================================================================
def make_fig5():
    df_lad = pd.read_csv(DATA_DIR / "fig5_ladder_dr.csv")
    df_fail = pd.read_csv(DATA_DIR / "fig5_failures_4class.csv")

    lad = df_lad[df_lad["section"] == "ladder"].copy()
    sub4 = df_lad[df_lad["section"] == "sub4b_floor"].copy()

    fig = plt.figure(figsize=(14.4, 6.1))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.32)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[2.15, 1.0], hspace=0.56)

    ax_lad = fig.add_subplot(left_gs[0])
    ax_sub = fig.add_subplot(left_gs[1])
    ax_fail = fig.add_subplot(outer[1])
    fig.subplots_adjust(left=0.06, right=0.95, top=0.79, bottom=0.11)

    add_header(
        fig,
        "모델 체급별 난이도 하락 곡선과 두 가지 실패 기전(출력 절단 vs 구문 오류)",
        "좌상: 4단계 난이도 사다리(16k, 실선=CMAS · 점선=구조 분해 구출) · 좌하: 0% 구간(4B 미만) 실제 부분 배송률 · 우: 실패 원인 분해",
        x=0.06
    )

    # ── Panel A1 (Top-Left): Multi-Rung Difficulty Ladder ──
    # Filter Rung 2 to exact 'Rung 2: 1x3 med' row so each model has 1 unique point per rung
    lad_main = lad[lad["rung_label"] != "Rung 2: 1x3 far2"].copy()

    m_styles = {
        "Gemma-4 31B":       (C_GEMMA, "D", 2.4),
        "Super 120B":        (C_CMAS,  "o", 2.6),
        "Bolt 4B":           (C_GROUP, "s", 2.5),
        "Nano 30B-A3B":      (C_AMBER, "^", 2.2),
        "Lightning 30B-A3B": (C_LIGHT, "v", 2.0),
    }

    # Plot CMAS baseline trajectories
    for mdl, (col, mk, lw) in m_styles.items():
        sub = lad_main[(lad_main["model"] == mdl) & (lad_main["structure"] == "CMAS")].sort_values("rung_num")
        ax_lad.plot(
            sub["rung_num"], sub["success_rate"] * 100.0,
            color=col, marker=mk, lw=lw, ms=6.8,
            markeredgecolor="white", markeredgewidth=0.9, zorder=3
        )

    # Best-structure rescue (dashed): for models tested on the top rung, rung-2 CMAS then the best
    # non-CMAS structure at each higher rung (chosen by success rate from the CSV).
    top_rung = int(lad_main["rung_num"].max())
    def rescue(mdl):
        r2 = lad_main[(lad_main["model"] == mdl) & (lad_main["rung_num"] == 2) & (lad_main["structure"] == "CMAS")].iloc[0]
        pts = [r2]
        for rg in range(3, top_rung + 1):
            cand = lad_main[(lad_main["model"] == mdl) & (lad_main["rung_num"] == rg) & (lad_main["structure"] != "CMAS")]
            pts.append(cand.sort_values(["success_rate", "n"], ascending=False).iloc[0])
        return pts
    sup_path, bolt_path = rescue("Super 120B"), rescue("Bolt 4B")
    sup_r4g, bolt_r4o = sup_path[-1], bolt_path[-1]
    for path, col, mk, ms in [(sup_path, C_CMAS, "o", 6.8), (bolt_path, C_GROUP, "s", 6.5)]:
        ax_lad.plot(
            [int(r["rung_num"]) for r in path], [r["success_rate"] * 100 for r in path],
            color=col, ls="--", lw=1.9, marker=mk, mfc="white", mec=col, mew=1.8, ms=ms, zorder=4
        )

    # Direct clean end labels (zero overlap)
    g4_last = int(lad_main[lad_main["model"] == "Gemma-4 31B"]["rung_num"].max())
    g4_r3 = lad_main[(lad_main["model"] == "Gemma-4 31B") & (lad_main["rung_num"] == g4_last) & (lad_main["structure"] == "CMAS")].iloc[0]
    sup_r4c = lad_main[(lad_main["model"] == "Super 120B") & (lad_main["rung_num"] == top_rung) & (lad_main["structure"] == "CMAS")].iloc[0]
    bolt_r4c = lad_main[(lad_main["model"] == "Bolt 4B") & (lad_main["rung_num"] == top_rung) & (lad_main["structure"] == "CMAS")].iloc[0]
    pstar = lambda r: "*" if r["status"] == "partial" else ""

    def end_label(r, txt, col, dy_pt, fs=8.4):
        ax_lad.annotate(txt, (r["rung_num"], r["success_rate"] * 100), xytext=(7, dy_pt), textcoords="offset points",
                        color=col, fontsize=fs, fontweight="bold", va="center", ha="left")
    end_label(bolt_r4o, f"Bolt 4B ({bolt_r4o['structure']}) {bolt_r4o['success_rate']*100:.0f}%{pstar(bolt_r4o)}", C_GROUP, 5)
    end_label(sup_r4g, f"Super 120B ({sup_r4g['structure']}) {sup_r4g['success_rate']*100:.0f}%{pstar(sup_r4g)}", C_CMAS, -7)
    end_label(g4_r3, f"Gemma-4 31B (CMAS) {g4_r3['success_rate']*100:.0f}%{pstar(g4_r3)}", C_GEMMA, -13, 8.3)
    end_label(sup_r4c, f"Super (CMAS) {sup_r4c['success_rate']*100:.0f}%{pstar(sup_r4c)}", C_CMAS, 7, 8.3)
    end_label(bolt_r4c, f"Bolt (CMAS) {bolt_r4c['success_rate']*100:.0f}%{pstar(bolt_r4c)}", C_GROUP, -5, 8.3)

    nano_r1 = lad_main[(lad_main["model"] == "Nano 30B-A3B") & (lad_main["rung_num"] == 1) & (lad_main["structure"] == "CMAS")].iloc[0]
    nano_r3 = lad_main[(lad_main["model"] == "Nano 30B-A3B") & (lad_main["rung_num"] == 3) & (lad_main["structure"] == "CMAS")].iloc[0]
    light_r1 = lad_main[(lad_main["model"] == "Lightning 30B-A3B") & (lad_main["rung_num"] == 1) & (lad_main["structure"] == "CMAS")].iloc[0]
    light_r3 = lad_main[(lad_main["model"] == "Lightning 30B-A3B") & (lad_main["rung_num"] == 3) & (lad_main["structure"] == "CMAS")].iloc[0]
    nano_r2 = lad_main[(lad_main["model"] == "Nano 30B-A3B") & (lad_main["rung_num"] == 2) & (lad_main["structure"] == "CMAS")].iloc[0]
    ax_lad.annotate(f"Nano 30B-A3B\n({nano_r1['success_rate']*100:.0f}%→{nano_r3['success_rate']*100:.0f}%)",
                    (1.5, (nano_r1["success_rate"] + nano_r2["success_rate"]) / 2 * 100), xytext=(7, 7), textcoords="offset points",
                    color=C_AMBER, fontsize=8.2, fontweight="bold", ha="left", va="bottom")
    ax_lad.annotate(f"Lightning\n({light_r1['success_rate']*100:.0f}%→{light_r3['success_rate']*100:.0f}%)",
                    (1, light_r1["success_rate"] * 100), xytext=(3, 10), textcoords="offset points",
                    color=C_MUTED, fontsize=8.0, fontweight="bold", ha="left", va="bottom")

    ax_lad.set_title("A. 모델 체급별 4단계 난이도 사다리 (실선=CMAS, 점선=구조 구출)", loc="left", pad=8)
    ax_lad.set_ylabel("완주율 (%)")
    rung_ticks, rung_lbls = [], []
    for rg, grp in lad_main.groupby("rung_num"):
        rl = grp["rung_label"].iloc[0].split(":")[1].split()
        robots = int(np.prod([int(v) for v in rl[0].split("x")]))
        dense = " 고밀도" if "h12" in rl else ""
        rung_ticks.append(int(rg))
        rung_lbls.append(f"{int(rg)}단계\n{robots}대{dense}({int(grp['boxes'].iloc[0])}상자)")
    ax_lad.set_xticks(rung_ticks)
    ax_lad.set_xticklabels(rung_lbls, fontsize=8.5, fontweight="bold")
    ax_lad.set_xlim(min(rung_ticks) - 0.15, max(rung_ticks) + 1.35)
    ax_lad.set_ylim(-8, 112)
    ax_lad.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    part_lad = lad_main[(lad_main["status"] == "partial")]
    part_txt = " · ".join(f"*{r['model'].split()[0]} {int(r['rung_num'])}단계 {r['structure']}: n={int(r['n'])}/{int(r['n_target'])} 부분 완료"
                          for _, r in part_lad.iterrows())
    r2 = lad_main[lad_main["rung_num"] == 2].groupby("map_set")["model"].apply(lambda m: "·".join(x.split()[0][:5] for x in m.unique()))
    r2_txt = ", ".join(f"{v}({k.split(':')[1]})" for k, v in r2.items())
    ax_lad.text(
        0.0, -0.23,
        (part_txt + " · " if part_txt else "") + f"2단계 {int(lad_main[lad_main['rung_num'] == 2]['boxes'].iloc[0])}상자: {r2_txt}",
        transform=ax_lad.transAxes, fontsize=7.6, color=C_MUTED, ha="left"
    )

    # ── Panel A2 (Bottom-Left): Sub-4B 0%-Success Floor Partial Delivery Ratio (DR%) ──
    # Pick the 4 sub-4B models at 0% success (CMAS for non-reasoning 3-4B; OWN & CMAS for LFM-3 1.7B)
    # All sub-4B rows at 0% success; colour = dominant failure mode of the model's class in the failure CSV
    def fail_color(mdl):
        base = mdl.replace(" 16k", "")
        fam, size = base.split()[0].split("-")[0], base.split()[-1]
        cls = df_fail[df_fail["model_class"].str.contains(base, regex=False)]
        if cls.empty:  # e.g. "Llama-3.2 3B" is listed as "Llama 3B" in the failure CSV
            cls = df_fail[df_fail["model_class"].str.contains(f"{fam} {size}", regex=False)]
        if cls.empty:
            return C_MUTED
        c = cls.iloc[0]
        return C_CMAS if c["pct_output_truncation"] >= c["pct_syntax_json_error"] else C_OWN
    floor = sub4[sub4["success_rate"] == 0].copy()
    floor["col"] = floor["model"].apply(fail_color)
    floor = floor.sort_values(["col", "mean_dr"], ascending=[False, False])
    sub_rows = []
    for _, r in floor.iterrows():
        mdl, st, col = r["model"], r["structure"], r["col"]
        star = "*" if r["status"] == "partial" else ""
        short_lbl = f"{mdl.replace(' 16k', '')} ({st}, n={int(r['n'])}{star})"
        sub_rows.append((short_lbl, r["mean_dr"] * 100.0, col))

    # Plot top-down
    sub_rows = sub_rows[::-1]
    y_s = np.arange(len(sub_rows))
    vals = [x[1] for x in sub_rows]
    cols = [x[2] for x in sub_rows]
    lbls = [x[0] for x in sub_rows]

    ax_sub.barh(y_s, vals, height=0.62, color=cols, alpha=0.82, edgecolor="white", lw=0.8, zorder=3)
    for yi, v, col in zip(y_s, vals, cols):
        ax_sub.text(v + 1.2, yi, f"{v:.1f}%", color=col, fontsize=8.5, fontweight="bold", va="center", ha="left")

    ax_sub.grid(True, axis="x", color=C_GRID, ls="--", lw=0.7)
    ax_sub.grid(False, axis="y")
    ax_sub.set_yticks(y_s)
    ax_sub.set_yticklabels(lbls, fontsize=8.3, fontweight="bold")
    ax_sub.set_xlim(0, max(vals) * 1.3)
    ax_sub.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax_sub.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    fl_robots = int(np.prod([int(v) for v in floor["rung_label"].iloc[0].split(":")[1].split()[0].split("x")]))
    ax_sub.set_xlabel(f"평균 상자 부분 배송률 DR% (완주율 0% 구간, {fl_robots}대 {int(floor['boxes'].iloc[0])}상자 · 빨강=구문오류, 파랑=출력절단)")
    ax_sub.set_title("B. 완주율 0% 구간(4B 미만)에서도 드러나는 부분 배송 격차", loc="left", pad=6)

    # ── Panel C (Right): Clean Horizontal Stacked Bar of Failure Mechanisms ──
    # Order top-to-bottom from CSV (reverse for barh)
    df_f = df_fail.iloc[::-1].reset_index(drop=True)
    y_f = np.arange(len(df_f))

    segs = [
        ("pct_output_truncation", "출력 절단 (토큰 한도)", C_CMAS),
        ("pct_syntax_json_error", "구문/JSON 오류",       C_OWN),
        ("pct_budget_exceeded",   "예산/스텝 초과",       C_AMBER),
        ("pct_stall_deadlock",    "교착/무응답",          C_LIGHT),
    ]

    left_acc = np.zeros(len(df_f))
    for col_name, leg_lbl, color in segs:
        widths = df_f[col_name].to_numpy()
        ax_fail.barh(y_f, widths, left=left_acc, height=0.58, color=color, edgecolor="white", lw=1.2, label=leg_lbl, zorder=3)
        for yi, (w, l0) in enumerate(zip(widths, left_acc)):
            if w >= 12.0:
                txt_col = "#FFFFFF" if color in (C_CMAS, C_OWN, C_AMBER) else C_INK
                ax_fail.text(l0 + w / 2.0, yi, f"{w:.0f}%",
                             color=txt_col, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=5)
        left_acc += widths

    # Right-side sample size labels + protocol
    for yi, r in df_f.iterrows():
        ax_fail.text(101.8, yi, f"실패 n={int(r['failed'])}\n({r['protocol']})",
                     color=C_SLATE, fontsize=8.3, fontweight="bold", va="center", ha="left")

    ax_fail.grid(True, axis="x", color=C_GRID, ls="--", lw=0.7)
    ax_fail.grid(False, axis="y")
    ax_fail.set_yticks(y_f)
    ax_fail.set_yticklabels(df_f["label_kr"].tolist(), fontsize=9.0, fontweight="bold")
    ax_fail.set_xlim(0, 125)
    ax_fail.set_xticks([0, 25, 50, 75, 100])
    ax_fail.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax_fail.set_xlabel("실패 에피소드 중 원인 비율 (%)")
    ax_fail.set_title("C. 모델 체급별 실패 기전 양분 (출력 절단 vs 구문 오류)", loc="left", pad=8)

    ax_fail.legend(
        loc="upper center", bbox_to_anchor=(0.43, -0.14), ncol=2,
        frameon=False, fontsize=8.7, handlelength=1.4, columnspacing=1.2
    )

    save_fig(fig, "fig5_ladder_mechanisms_v5")


def crop_v4_title(src: Path, dst: Path, pad_px: int = 40, blank_thr: int = 245, min_gap: int = 12):
    """Strip only the outer suptitle band (first ink band: title + top-right badge) from a v4 PNG."""
    from PIL import Image
    im = Image.open(src).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    rgb = np.asarray(Image.alpha_composite(bg, im).convert("RGB"))
    ink = (rgb.min(axis=2) < blank_thr).any(axis=1)
    rows = np.flatnonzero(ink)
    first = rows[0]
    # end of first ink band = first row after `first` followed by >= min_gap blank rows
    y = first
    while y < len(ink):
        if not ink[y] and not ink[y:y + min_gap].any():
            break
        y += 1
    band_end = y
    nxt = band_end + np.flatnonzero(ink[band_end:])[0]  # first ink row of the panel area
    top = max(band_end, nxt - pad_px)
    out = Image.fromarray(rgb[top:, :, :])
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{os.getpid()}_{dst.name}")
    out.save(tmp, dpi=(300, 300))
    os.replace(tmp, dst)
    print(f"Saved {dst.relative_to(BASE_DIR)}  (cropped rows 0..{top} of {rgb.shape[0]}; title band rows {first}..{band_end})")


def main():
    global SLIDE_MODE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slide-mode", action="store_true",
                    help="export title-free 300-DPI PNGs to figs_v5_slide/ (+ cropped fig6/fig7 from figs_v4/)")
    args = ap.parse_args()
    SLIDE_MODE = args.slide_mode
    warnings.filterwarnings("error", message=r".*[Gg]lyph.*missing.*")  # any tofu glyph -> hard failure
    configure_style()
    from matplotlib import font_manager
    for w in ("normal", "bold"):
        fp = font_manager.findfont(font_manager.FontProperties(family="NanumBarunGothic", weight=w), fallback_to_default=False)
        print(f"Font ({w}): {fp}")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    if SLIDE_MODE:
        crop_v4_title(V4_DIR / "fig6_3d_sim2real_pipeline_v4.png", SLIDE_DIR / "fig6_3d_slide.png")
        crop_v4_title(V4_DIR / "fig7_3d_pilot_and_gap_v4.png", SLIDE_DIR / "fig7_3d_slide.png")
    n_bad = 0
    for stem, n_txt, hits in LAYOUT_REPORT:
        n_bad += len(hits)
        print(f"[layout] {stem}: {n_txt} text artists, {len(hits)} overlapping pairs")
        for h in hits:
            print("    OVERLAP:", h)
    print(f"ALL 5 v5 figures generated ({'slide' if SLIDE_MODE else 'paper'} mode); overlapping text pairs = {n_bad}")


if __name__ == "__main__":
    main()
