#!/usr/bin/env python3
"""Publication schematics for the UGRP robot/code architecture and task design.

Writes plain SVG (editable source) and renders PDF + 300-dpi PNG with Inkscape:
  fig_arch_robot_code.{svg,pdf,png}, fig_arch_robot_code_slide.png
  fig_task_design.{svg,pdf,png},     fig_task_design_slide.png

Every label comes from arch/verified_robot_code_tasks.md (plus file headers read on
2026-12-09: real_robot/server.py and executor.py are Pi-side; release_code_v1.py,
grasp_act_policy.py, approach_survey_v1.py hold the 3D stage classes). Values the
spec marks as paper-only carry a dagger (†).

Page geometry keeps the report/poster `trim=` values working: the title sits only in
the top band that the report trims (62 bp arch / 52 bp task) and the footnote only in
the bottom band (26 bp / 20 bp). Units: 1 SVG user unit = 1 pt.

Run: python3 arch/make_arch_svg.py   (fails loudly if a layout or palette check fails)
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from PIL import ImageFont

OUT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- palette ----
WHITE = "#FFFFFF"
INK = "#1F2937"        # box borders, main text
TEXT = "#111827"
MUTED = "#4B5563"      # filenames, secondary text
SLATE = "#475569"      # boundary labels
FAINT = "#94A3B8"      # dashed subsystem boundaries
FILL = "#F8FAFC"
FILL2 = "#F1F5F9"
GRAY = "#64748B"       # glyph fills (boxes in floor plans)
BLUE, BLUE_BG = "#1E40AF", "#EFF6FF"   # planning / command flow
RED, RED_BG = "#991B1B", "#FEF2F2"     # fault injection / heartbeat fallback only
ALLOWED = {WHITE, INK, TEXT, MUTED, SLATE, FAINT, FILL, FILL2, GRAY, BLUE, BLUE_BG, RED, RED_BG}

SANS = "NanumBarunGothic"
MONO = "DejaVu Sans Mono"
FONT_FILES = {
    ("sans", False): "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    ("sans", True): "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf",
    ("mono", False): "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ("mono", True): "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
}
_FONTS: dict = {}


def text_bbox(s, size, font, bold):
    """Ink bbox (x0, y0, x1, y1) relative to the left baseline, in pt."""
    key = (font, bold)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(FONT_FILES[key], 200)
    k = size / 200.0
    x0, y0, x1, y1 = _FONTS[key].getbbox(s, anchor="ls")
    adv = _FONTS[key].getlength(s)
    return min(x0, 0) * k, y0 * k, max(x1, adv) * k, y1 * k


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


@dataclass
class Box:
    id: str
    x: float
    y: float
    w: float
    h: float
    solid: bool = True

    @property
    def r(self):
        return self.x + self.w

    @property
    def b(self):
        return self.y + self.h

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2


@dataclass
class Label:
    s: str
    bb: tuple
    parent: str | None
    kind: str


@dataclass
class Edge:
    pts: list
    ends: tuple


@dataclass
class Canvas:
    W: float
    H: float
    els: list = field(default_factory=list)
    boxes: dict = field(default_factory=dict)
    labels: list = field(default_factory=list)
    edges: list = field(default_factory=list)

    # -------------------------------------------------------------- shapes --
    def raw(self, s):
        self.els.append(s)

    def rect(self, x, y, w, h, fill=WHITE, stroke=INK, sw=1.1, rx=3, dash=None, id=None, solid=True):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.els.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" '
                        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
        if id:
            self.boxes[id] = Box(id, x, y, w, h, solid)
            return self.boxes[id]

    def line(self, pts, color=INK, sw=1.0, dash=None, cap="butt"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.els.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{sw}" '
                        f'stroke-linecap="{cap}" stroke-linejoin="miter"{d}/>')

    def circle(self, cx, cy, r, fill=WHITE, stroke=INK, sw=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.els.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" '
                        f'stroke-width="{sw}"{d}/>')

    def poly(self, pts, fill=INK, stroke="none", sw=0):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.els.append(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def head(self, x, y, ang, color, L=7.0, Wd=5.2):
        """Solid triangular arrowhead with its tip at (x, y), pointing along ang (radians)."""
        ux, uy = math.cos(ang), math.sin(ang)
        px, py = -uy, ux
        bx, by = x - ux * L, y - uy * L
        self.poly([(x, y), (bx + px * Wd / 2, by + py * Wd / 2), (bx - px * Wd / 2, by - py * Wd / 2)], fill=color)

    def edge(self, pts, color=INK, sw=1.1, dash=None, start=False, end=True, ends=(), L=7.0, Wd=5.2):
        """Orthogonal connector. The line stops at the arrowhead base so dashes never poke through."""
        pts = [tuple(p) for p in pts]
        draw = list(pts)
        if end:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            a = math.atan2(y1 - y0, x1 - x0)
            draw[-1] = (x1 - math.cos(a) * (L - 0.5), y1 - math.sin(a) * (L - 0.5))
        if start:
            (x0, y0), (x1, y1) = pts[1], pts[0]
            a0 = math.atan2(y1 - y0, x1 - x0)
            draw[0] = (x1 - math.cos(a0) * (L - 0.5), y1 - math.sin(a0) * (L - 0.5))
        self.line(draw, color, sw, dash)
        if end:
            self.head(*pts[-1], a, color, L, Wd)
        if start:
            self.head(*pts[0], a0, color, L, Wd)
        self.edges.append(Edge(pts, tuple(ends)))

    # ---------------------------------------------------------------- text --
    def text(self, x, y, s, size=10, font="sans", bold=False, color=TEXT, anchor="start", parent=None,
             kind="label", italic=False):
        x0, y0, x1, y1 = text_bbox(s, size, font, bold)
        w = x1 - x0
        dx = {"start": 0, "middle": -w / 2, "end": -w}[anchor]
        bb = (x + dx + x0, y + y0, x + dx + x1, y + y1)
        fam = SANS if font == "sans" else MONO
        wt = ' font-weight="bold"' if bold else ""
        it = ' font-style="italic"' if italic else ""
        self.els.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{fam}" font-size="{size}"{wt}{it} '
                        f'fill="{color}" text-anchor="{anchor}" xml:space="preserve">{esc(s)}</text>')
        self.labels.append(Label(s, bb, parent, kind))
        return bb

    def module(self, id, x, y, w, h, title, specs=(), files=(), fill=WHITE, stroke=INK, title_color=TEXT,
               tsize=11, ssize=10, fsize=10, pad=7, title_right=None):
        """Box = bold title, 1-2 short spec lines, monospace file names. No prose."""
        self.rect(x, y, w, h, fill=fill, stroke=stroke, id=id)
        yy = y + 6 + tsize
        self.text(x + pad, yy, title, tsize, bold=True, color=title_color, parent=id)
        if title_right:
            self.text(x + w - pad, yy, title_right, ssize, color=MUTED, anchor="end", parent=id)
        for s in specs:
            yy += ssize + 5
            mono = s.startswith("`")
            self.text(x + pad, yy, s.strip("`"), ssize, font="mono" if mono else "sans",
                      color=TEXT if not mono else MUTED, parent=id)
        for s in files:
            yy += fsize + 5
            self.text(x + pad, yy, s, fsize, font="mono", color=MUTED, parent=id)
        return self.boxes[id]

    def boundary(self, id, x, y, w, h, label):
        self.rect(x, y, w, h, fill="none", stroke=FAINT, sw=1.0, rx=0, dash="5,3", id=id, solid=False)
        self.text(x + 9, y + 15, label, 10.5, bold=True, color=SLATE, parent=id, kind="boundary")

    # -------------------------------------------------------------- checks --
    def check(self, name, content=None):
        errs = []
        cx0, cy0, cx1, cy1 = content or (0, 0, self.W, self.H)

        def inside(bb, box, m=1.5):
            return bb[0] >= box.x + m and bb[2] <= box.r - m and bb[1] >= box.y + m and bb[3] <= box.b - m

        def ov(a, b, m=0.6):
            return a[0] < b[2] - m and b[0] < a[2] - m and a[1] < b[3] - m and b[1] < a[3] - m

        for lb in self.labels:
            if lb.parent and lb.parent in self.boxes and not inside(lb.bb, self.boxes[lb.parent]):
                errs.append(f"label outside parent {lb.parent}: {lb.s!r} {tuple(round(v,1) for v in lb.bb)}")
            if lb.bb[0] < 2 or lb.bb[2] > self.W - 2 or lb.bb[1] < 2 or lb.bb[3] > self.H - 2:
                errs.append(f"label off page: {lb.s!r}")
            if lb.kind not in ("title", "foot") and not (lb.bb[1] >= cy0 and lb.bb[3] <= cy1):
                errs.append(f"label outside content band: {lb.s!r} {lb.bb[1]:.1f}-{lb.bb[3]:.1f}")
        for i, a in enumerate(self.labels):
            for b in self.labels[i + 1:]:
                if ov(a.bb, b.bb):
                    errs.append(f"labels overlap: {a.s!r} / {b.s!r}")
        # edges vs boxes and labels
        for e in self.edges:
            for (x0, y0), (x1, y1) in zip(e.pts, e.pts[1:]):
                if abs(x0 - x1) > 0.01 and abs(y0 - y1) > 0.01:
                    errs.append(f"non-orthogonal segment {e.pts}")
                sb = (min(x0, x1) - 0.6, min(y0, y1) - 0.6, max(x0, x1) + 0.6, max(y0, y1) + 0.6)
                for bx in self.boxes.values():
                    if not bx.solid or bx.id in e.ends:
                        continue
                    if ov(sb, (bx.x, bx.y, bx.r, bx.b), m=1.0):
                        errs.append(f"edge {e.pts[0]}->{e.pts[-1]} crosses box {bx.id}")
                for lb in self.labels:
                    if ov(sb, lb.bb, m=0.2):
                        errs.append(f"edge {e.pts[0]}->{e.pts[-1]} crosses label {lb.s!r}")
        if errs:
            print(f"[{name}] {len(errs)} layout problems:")
            for e in errs:
                print("   ", e)
        else:
            print(f"[{name}] layout check passed: {len(self.labels)} labels, {len(self.boxes)} boxes, "
                  f"{len(self.edges)} edges")
        return errs

    def svg(self, view=None, size=None):
        vx, vy, vw, vh = view or (0, 0, self.W, self.H)
        sw, sh = size or (vw, vh)
        body = "\n".join(self.els)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{sw}pt" height="{sh}pt" '
                f'viewBox="{vx} {vy} {vw} {vh}">\n'
                f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" fill="{WHITE}"/>\n{body}\n</svg>\n')


def lint(svg_text, name):
    errs = []
    cols = {c.upper() for c in re.findall(r'#[0-9A-Fa-f]{6}', svg_text)}
    bad = cols - {c.upper() for c in ALLOWED}
    if bad:
        errs.append(f"colours outside palette: {sorted(bad)}")
    semantic = cols & {BLUE, BLUE_BG, RED, RED_BG}
    hues = {("blue" if c in (BLUE, BLUE_BG) else "red") for c in semantic}
    if len(hues) > 2:
        errs.append("more than two semantic hues")
    rxs = [float(v) for v in re.findall(r'rx="([\d.]+)"', svg_text)]
    if any(r > 3 for r in rxs):
        errs.append(f"corner radius > 3: {sorted(set(rxs))}")
    if re.search(r"LAYER", svg_text):
        errs.append("contains 'LAYER' banner text")
    sws = [float(v) for v in re.findall(r'<rect[^>]*stroke-width="([\d.]+)"', svg_text)]
    if any(s > 2.0 for s in sws):
        errs.append(f"stroke wider than 2.0 pt (accent bar?): {sorted(set(s for s in sws if s > 2))}")
    print(f"[{name}] lint: colours={sorted(cols)}  max rx={max(rxs) if rxs else 0}  "
          f"max stroke={max(sws) if sws else 0}  -> {'OK' if not errs else errs}")
    return errs


def render(svg_text, stem, pdf=True, dpi=300):
    svg_path = OUT / f"{stem}.svg"
    svg_path.write_text(svg_text, encoding="utf-8")
    if pdf:
        subprocess.run(["inkscape", str(svg_path), "--export-type=pdf",
                        f"--export-filename={OUT / (stem + '.pdf')}"], check=True, capture_output=True)
    subprocess.run(["inkscape", str(svg_path), "--export-type=png", f"--export-dpi={dpi}",
                    "--export-background=#FFFFFF", "--export-background-opacity=1",
                    f"--export-filename={OUT / (stem + '.png')}"], check=True, capture_output=True)


# ======================================================== figure 1: arch ====
def mini_arrow(cv, x0, y0, x1, y1, r0, r1, color=BLUE, dash=None):
    """Straight arrow between two node circles (topology thumbnails only)."""
    a = math.atan2(y1 - y0, x1 - x0)
    sx, sy = x0 + math.cos(a) * r0, y0 + math.sin(a) * r0
    ex, ey = x1 - math.cos(a) * r1, y1 - math.sin(a) * r1
    L = 4.6
    cv.line([(sx, sy), (ex - math.cos(a) * (L - 0.4), ey - math.sin(a) * (L - 0.4))], color, 0.9, dash)
    cv.head(ex, ey, a, color, L=L, Wd=3.6)


def writer(cv, x, y, r=4.6):
    cv.circle(x, y, r, fill=BLUE_BG, stroke=BLUE, sw=1.1)


def robot(cv, x, y, r=4.6):
    cv.circle(x, y, r, fill=WHITE, stroke=INK, sw=1.0)


def topology(cv, x, y):
    """Four thumbnails, y = top of node rows. Upper row = LLM writers, lower row = robots."""
    yt, yb = y + 8, y + 56
    # CMAS: one writer -> N robots
    hub = (x + 38, yt)
    rs = [x + 11, x + 29, x + 47, x + 65]
    writer(cv, *hub)
    for rx in rs:
        robot(cv, rx, yb)
        mini_arrow(cv, hub[0], hub[1], rx, yb, 4.6, 4.6)
    # GROUP: G writers, k robots each
    gx = x + 80
    for lx, kids in ((gx + 19, (gx + 8, gx + 19, gx + 30)), (gx + 57, (gx + 46, gx + 57, gx + 68))):
        writer(cv, lx, yt)
        for kx in kids:
            robot(cv, kx, yb, r=3.8)
            mini_arrow(cv, lx, yt, kx, yb, 4.6, 3.8)
    # OWN: N writers, each plans only its own robot
    ox = x + 160
    for rx in (ox + 11, ox + 29, ox + 47, ox + 65):
        writer(cv, rx, yt)
        robot(cv, rx, yb)
        mini_arrow(cv, rx, yt, rx, yb, 4.6, 4.6)
    # HYBRID: CMAS -> OWN (one-way) when the central reply time T exceeds tau
    hx = x + 240
    hub = (hx + 22, yt)
    for rx in (hx + 8, hx + 22, hx + 36):
        robot(cv, rx, yb)
        mini_arrow(cv, hub[0], hub[1], rx, yb, 4.6, 4.6)
    writer(cv, *hub)
    for rx in (hx + 92, hx + 106, hx + 120):
        writer(cv, rx, yt)
        robot(cv, rx, yb)
        mini_arrow(cv, rx, yt, rx, yb, 4.6, 4.6)
    my = (yt + yb) / 2 + 4
    cv.line([(hx + 46, my), (hx + 79, my)], RED, 1.1, "3,2")
    cv.head(hx + 85, my, 0, RED, L=6, Wd=4.6)
    cv.text(hx + 65.5, my - 6, "T > τ", 10, font="mono", color=RED, anchor="middle", kind="edge")
    # captions
    cy = yb + 22
    caps = [(x + 38, "CMAS", "1 writer → N"), (x + 118, "GROUP", "G writers × k"),
            (x + 198, "OWN", "N writers"), (hx + 64, "HYBRID", "CMAS → OWN, one-way")]
    for cxp, nm, sub in caps:
        cv.text(cxp, cy, nm, 10.5, font="mono", bold=True, anchor="middle")
        cv.text(cxp, cy + 14, sub, 10, color=MUTED, anchor="middle")
    cv.text(hx + 64, cy + 28, "τ = 30 / 120 / 600 s (env)", 10, color=RED, anchor="middle")
    return cy + 28


def floorplan_2d(cv, x, y, cell=62):
    """1x3 rooms-doors board: rooms = grid cells, one robot each, 1-slot doors in shared walls."""
    w, h = 3 * cell, cell
    # walls with door gaps
    gap = 16
    cv.line([(x, y), (x + w, y)], INK, 1.6)
    cv.line([(x, y + h), (x + w, y + h)], INK, 1.6)
    cv.line([(x, y), (x, y + h)], INK, 1.6)
    cv.line([(x + w, y), (x + w, y + h)], INK, 1.6)
    for i in (1, 2):
        wx = x + i * cell
        cv.line([(wx, y), (wx, y + h / 2 - gap / 2)], INK, 1.6)
        cv.line([(wx, y + h / 2 + gap / 2), (wx, y + h)], INK, 1.6)
        cv.rect(wx - 5, y + h / 2 - 5, 10, 10, fill="none", stroke=SLATE, sw=0.8, rx=0, dash="2,1.5")
    # goals (open circles), boxes (filled squares), robots (charcoal discs)
    goals = [(x + cell * 2 + 44, y + 16), (x + cell + 46, y + 16), (x + 16, y + 46)]
    boxes = [(x + 18, y + 16), (x + cell + 16, y + 16), (x + 2 * cell + 16, y + 46)]
    for gx, gy in goals:
        cv.circle(gx, gy, 5.5, fill="none", stroke=INK, sw=1.0)
    for bx, by in boxes:
        cv.rect(bx - 4.5, by - 4.5, 9, 9, fill=GRAY, stroke=INK, sw=0.7, rx=0)
    for i in range(3):
        cv.circle(x + i * cell + 48, y + 46, 4.2, fill=INK, stroke=INK, sw=0.6)
    # handoff path: box in room 1 -> door slot -> carried on by robot 2
    ya = y + h / 2
    cv.line([(x + 18, y + 22), (x + 18, ya), (x + cell - 13, ya)], BLUE, 1.0)
    cv.head(x + cell - 6, ya, 0, BLUE, L=6, Wd=4.4)


def fig_arch(slide=False):
    W, H = 1120, 720
    TOP, BOT = 62, 692          # content band kept by report (trim 62/26) and poster (56/28)
    cv = Canvas(W, H)
    if not slide:
        cv.text(14, 30, "로봇·코드 아키텍처: LLM 계획 → 비동기 실행기 → 2D/3D 이중 백엔드 → 실물 MasterPi",
                15, bold=True, kind="title")
        cv.text(14, 48, "고정폭 글자 = 실제 소스 파일 · 파란 실선 = 계획·명령 흐름 · 붉은 점선 = 결함 주입·폴백 · "
                "† = 논문 원고에만 있는 수치", 10, color=MUTED, kind="title")
        cv.text(14, 712, "출처: A·B·C-2D = ugrp-b1h,  C-3D = 20261123-phase3/rooms3 · exec/harness,  "
                "D = sim2real-work/repo/real_robot.  근거표: arch/verified_robot_code_tasks.md",
                8.5, color=MUTED, kind="foot")

    # ---------------------------------------------------------- boundaries --
    cv.boundary("A", 12, 66, 388, 306, "A. LLM Coordination & Protocol")
    cv.boundary("B", 444, 66, 320, 306, "B. Async Runtime & Fault Harness")
    # C is L-shaped: 2D grid (top right) + 3D MuJoCo loop (bottom right)
    cv.raw(f'<path d="M828,66 H1108 V690 H588 V384 H828 Z" fill="none" stroke="{FAINT}" '
           f'stroke-width="1.0" stroke-dasharray="5,3"/>')
    cv.text(837, 81, "C. Dual Execution Backend (2D / 3D)", 10.5, bold=True, color=SLATE, kind="boundary")
    cv.boundary("D", 12, 384, 560, 306, "D. Physical MasterPi Hardware Bus · ugrp1 / ras1 / ras2")

    # ---------------------------------------------------------------- A ----
    yl = topology(cv, 22, 92)
    cv.text(22, yl + 18, "LLM.py · role_models.py · or_route.py", 10, font="mono", color=MUTED)
    by = yl + 26                               # underbrace standing for "the writers above"
    cv.line([(22, by - 4), (22, by), (388, by), (388, by - 4)], INK, 0.8)
    p0 = cv.module("P0", 22, 256, 172, 74, "Prompt builder",
                   ["board split · history", "repairs/writer = 2"], ["matched_protocol.py"])
    p2 = cv.module("P2", 216, 256, 172, 74, "Plan parser (JSON)",
                   ["`move(box_c, square[r,c])", "H ≤ 5 steps / robot†"], ["plan_parse.py"])
    cv.edge([(80, p0.y), (80, by)], BLUE, ends=("P0",))
    cv.text(86, by + 14, "prompt", 10, color=BLUE, kind="edge")
    cv.edge([(330, by), (330, p2.y)], BLUE, ends=("P2",))
    cv.text(336, by + 14, "reply", 10, color=BLUE, kind="edge")

    # ---------------------------------------------------------------- B ----
    b3 = cv.module("B3", 456, 88, 296, 56, "Role-model launcher", ["leader / member → model id"],
                   ["mix_launch.py"], title_right="wraps run_chen2d.py")
    b2 = cv.module("B2", 456, 156, 296, 56, "Sync round loop", ["run_rounds · H-step plan + repair"],
                   ["horizon.py · episode.py"])
    b1 = cv.module("B1", 456, 228, 296, 58, "Async event clock", ["step_s = 3.0 s · wake = event · sha256 order"],
                   ["async_launch.py"])
    f = cv.module("F", 456, 306, 296, 58, "Fault injector (move-indexed)", ["`poffm4 · link1m · hw2m4"],
                  ["fault_3r_launch.py"], fill=RED_BG, stroke=RED, title_color=RED)
    cv.edge([(560, b1.y), (560, b2.b)], INK, ends=("B1", "B2"))
    cv.text(566, b2.b + 12.5, "patches run_rounds", 10, color=MUTED, kind="edge")
    cv.edge([(560, f.y), (560, b1.b)], RED, dash="4,2.5", ends=("F", "B1"))
    cv.text(566, b1.b + 13.5, "fault hooks", 10, color=RED, kind="edge")
    # A <-> B
    cv.edge([(p2.r, 270), (b1.x, 270)], BLUE, ends=("P2", "B1"))
    cv.text(422, 265, "plan", 10, color=BLUE, anchor="middle", kind="edge")
    cv.edge([(b1.x, 280), (424, 280), (424, 356), (108, 356), (108, p0.b)], INK, ends=("B1", "P0"))
    cv.text(250, 351, "board · history", 10, color=MUTED, anchor="middle", kind="edge")

    # --------------------------------------------------------------- C 2D --
    c1 = cv.rect(840, 92, 256, 206, fill=WHITE, id="C1")
    cv.text(847, 109, "rooms-doors grid simulator", 11, bold=True, parent="C1")
    cv.text(847, 124, "rooms_doors.py · map_sets.py", 10, font="mono", color=MUTED, parent="C1")
    floorplan_2d(cv, 875, 134)
    for i, s in enumerate(["1×3 … 6×3 grids · 3–18 robots†", "door cap = 1 · plan-order priority",
                           "box on a door: receiver moves it"]):
        cv.text(847, 222 + 15 * i, s, 10, parent="C1")
    cv.text(847, 267, "--door-priority hash (opt.)", 10, font="mono", color=MUTED, parent="C1")
    cv.text(847, 285, "scaled:1 · scaled:2 · far2 · h12", 10, font="mono", color=MUTED, parent="C1")
    cv.edge([(b2.r, 172), (c1.x, 172)], BLUE, ends=("B2", "C1"))
    cv.text(796, 167, "step", 10, color=BLUE, anchor="middle", kind="edge")
    cv.edge([(c1.x, 198), (b2.r, 198)], INK, ends=("C1", "B2"))
    cv.text(796, 193, "board", 10, color=MUTED, anchor="middle", kind="edge")

    # --------------------------------------------------------------- C 3D --
    cv.text(600, 400, "3D MuJoCo 3.16.0 · closed control loop", 10.5, bold=True, color=SLATE)
    run = cv.module("RUN", 766, 408, 330, 44, "BoxNet step (sync)", [], ["rooms3/steps.py · runtime.py"],
                    title_right="perceived ↔ referee")
    cv.edge([(1046, c1.b), (1046, run.y)], INK, ends=("C1", "RUN"))
    cv.text(1038, 330, "rooms3/convert.py", 10, font="mono", color=TEXT, anchor="end", kind="edge")
    cv.text(1038, 345, "2D board → MJCF, byte-matched", 10, color=MUTED, anchor="end", kind="edge")
    cv.text(1038, 360, "seeds 0 / 3 / 6", 10, color=MUTED, anchor="end", kind="edge")
    s1 = cv.module("S1", 610, 408, 126, 72, "Ceiling ArUco ×2", ["pose err ≤ 6.6 mm"], ["camera_rig.py"])
    s2 = cv.module("S2", 610, 512, 126, 72, "Wrist RGB", ["seg5_v1, no training"], ["seg_frontend_v1.py"])
    q1 = cv.module("Q1", 766, 470, 146, 44, "SurveyApproach", [], ["approach_survey_v1.py"])
    q2 = cv.module("Q2", 766, 528, 146, 58, "CPU ACT · GraspActor", ["gseg-step4000"], ["grasp_act_policy.py"])
    q3 = cv.module("Q3", 766, 600, 146, 44, "ReleaseCodeV1", [], ["release_code_v1.py"])
    pl = cv.module("PL", 950, 470, 146, 174, "MasterPi MJCF ×3",
                   ["30 actuators", "per robot: 4 wheel,", "4 arm joint, 2 finger", "box 34×40×32 mm", "30 g, free joint"],
                   ["rooms3/scene.py", "rooms3/motors.py"])
    cv.edge([(s1.r, 430), (run.x, 430)], INK, ends=("S1", "RUN"))
    cv.text(751, 425, "pose", 10, color=MUTED, anchor="middle", kind="edge")
    cv.edge([(839, run.b), (839, q1.y)], BLUE, ends=("RUN", "Q1"))
    cv.text(845, run.b + 13, "move request", 10, color=BLUE, kind="edge")
    cv.edge([(839, q1.b), (839, q2.y)], INK, ends=("Q1", "Q2"))
    cv.edge([(839, q2.b), (839, q3.y)], INK, ends=("Q2", "Q3"))
    cv.edge([(s2.r, 556), (q2.x, 556)], INK, ends=("S2", "Q2"))
    cv.text(751, 551, "mask", 10, color=MUTED, anchor="middle", kind="edge")
    for q in (q1, q3):
        cv.line([(q.r, q.cy), (931, q.cy)], BLUE, 1.1)
    cv.line([(912, q2.cy), (931, q2.cy)], BLUE, 1.1)
    cv.line([(931, q1.cy), (931, q3.cy)], BLUE, 1.1)
    cv.edge([(931, 557), (pl.x, 557)], BLUE, ends=("PL",))
    # closed loop: rendered frames and joint state back to the sensors
    cv.edge([(1023, pl.b), (1023, 674), (598, 674), (598, s1.cy), (s1.x, s1.cy)], INK, ends=("PL", "S1"))
    cv.edge([(598, s2.cy), (s2.x, s2.cy)], INK, ends=("S2",))
    cv.text(700, 669, "render · joint state (closed loop)", 10, color=MUTED, kind="edge")

    # ---------------------------------------------------------------- D ----
    hb = 436
    hs = cv.module("H", 24, hb, 96, 84, "Host laptop", ["ACT · approach", "· release"], ["adapter.py"])
    pi = cv.module("PI", 168, hb, 96, 84, "RPi 4B", [], ["server.py", "executor.py", "boards.py"])
    st = cv.module("ST", 312, hb, 96, 84, "STM32 board", ["I2C bus 1", "motor reg 31–34", "servo reg 40"])
    ac = cv.module("AC", 456, hb, 104, 84, "Actuators", ["4 mecanum", "4 joint + gripper", "wrist cam"])
    ly = 474
    for a, b, l1, l2, below in ((hs, pi, "TCP", "JSON", "4+4+5"), (pi, st, "I2C", "0x7A", "5 ms"),
                                (st, ac, "PWM", "speed", "")):
        cv.edge([(a.r, ly), (b.x, ly)], BLUE, ends=(a.id, b.id))
        mid = (a.r + b.x) / 2
        cv.text(mid, ly - 18, l1, 10, font="mono", color=BLUE, anchor="middle", kind="edge")
        cv.text(mid, ly - 5, l2, 10 if len(l2) < 7 else 9, font="mono", color=BLUE, anchor="middle", kind="edge")
        if below:
            cv.text(mid, ly + 15, below, 10, font="mono", color=MUTED, anchor="middle", kind="edge")
    # perception return: wrist frames go back to the laptop
    cv.edge([(508, hb), (508, 422), (72, 422), (72, hb)], INK, ends=("AC", "H"))
    cv.text(500, 417, "wrist RGB 640×480 → camera_warp.py", 10, color=MUTED, anchor="end", kind="edge")
    # calibration loop (dashed): bench -> per-robot profile -> both ends of the bus
    pf = cv.module("PF", 24, 566, 186, 58, "Per-robot profile", [], ["configs/real_robot/", "ugrp1.json · ras2.json"])
    bn = cv.module("BN", 232, 566, 184, 74, "Bench (ugrp1)", ["84 trials · pulse ≤ 0.15 s", "30 mm cube · 0 lifts†"],
                   ["ugrp1_t03_camera_bench"])
    cv.edge([(508, ac.b), (508, 548), (324, 548), (324, bn.y)], INK, dash="4,2.5", ends=("AC", "BN"))
    cv.text(416, 543, "measured motion", 10, color=MUTED, anchor="middle", kind="edge")
    cv.edge([(bn.x, 595), (pf.r, 595)], INK, dash="4,2.5", ends=("BN", "PF"))
    cv.edge([(60, pf.y), (60, hs.b)], INK, dash="4,2.5", ends=("PF", "H"))
    cv.text(66, 548, "vision", 10, color=MUTED, kind="edge")
    cv.edge([(190, pf.y), (190, pi.b)], INK, dash="4,2.5", ends=("PF", "PI"))
    cv.text(196, 548, "wheels · servos", 10, color=MUTED, kind="edge")

    # legend (single compact block)
    lx, ly0 = 432, 588
    cv.rect(lx - 6, ly0 - 14, 140, 94, fill=WHITE, stroke=FAINT, sw=0.7, rx=0, id="LEG")
    rows = [(BLUE, None, "plan / command"), (INK, None, "data / state"), (INK, "4,2.5", "calibration"),
            (RED, "4,2.5", "fault / fallback")]
    for i, (c, d, s) in enumerate(rows):
        yy = ly0 + 14 * i
        cv.line([(lx, yy - 3.5), (lx + 22, yy - 3.5)], c, 1.2, d)
        cv.text(lx + 28, yy, s, 10, parent="LEG")
    cv.text(lx, ly0 + 58, "† paper-only value", 10, parent="LEG")
    cv.text(lx, ly0 + 72, "mono = source file", 10, font="sans", parent="LEG")

    errs = cv.check("arch" + ("_slide" if slide else ""), content=(0, TOP, W, BOT))
    return cv, errs, (0, TOP, W, BOT - TOP)


# ======================================================== figure 2: task ====
def booktabs(cv, x, y, cols, rows, size=10, rowh=17, header_bold=True):
    """cols = [(width, align, font)], rows[0] = header. Rules: top 1.0, mid 0.6, bottom 1.0."""
    W = sum(c[0] for c in cols)
    cv.line([(x, y), (x + W, y)], INK, 1.0)
    yy = y + rowh - 4.5
    for ri, row in enumerate(rows):
        xx = x
        for (cw, al, fnt), cell in zip(cols, row):
            if cell:
                f = "sans" if ri == 0 else fnt
                tx = {"l": xx + 3, "r": xx + cw - 3, "c": xx + cw / 2}[al]
                anc = {"l": "start", "r": "end", "c": "middle"}[al]
                cv.text(tx, yy, cell, size, font=f, bold=(ri == 0 and header_bold),
                        color=TEXT if (ri == 0 or f == "sans") else MUTED, anchor=anc)
            xx += cw
        if ri == 0:
            cv.line([(x, yy + 6), (x + W, yy + 6)], INK, 0.6)
            yy += 4
        yy += rowh
    yb = yy - rowh + 6
    cv.line([(x, yb), (x + W, yb)], INK, 1.0)
    return yb


def dim_h(cv, x0, x1, y, label, size=10, above=True, ext=None):
    """Horizontal dimension line with tick ends and centred label."""
    cv.line([(x0, y), (x1, y)], INK, 0.7)
    for xx in (x0, x1):
        cv.line([(xx - 2.5, y + 2.5), (xx + 2.5, y - 2.5)], INK, 0.9)
        if ext is not None:
            cv.line([(xx, ext), (xx, y + (2 if ext > y else -2))], FAINT, 0.5)
    cv.text((x0 + x1) / 2, y - 3 if above else y + 11, label, size, anchor="middle", kind="dim")


def dim_v(cv, x, y0, y1, label, size=10, ext=None):
    cv.line([(x, y0), (x, y1)], INK, 0.7)
    for yy in (y0, y1):
        cv.line([(x - 2.5, yy + 2.5), (x + 2.5, yy - 2.5)], INK, 0.9)
        if ext is not None:
            cv.line([(ext, yy), (x - 2, yy)], FAINT, 0.5)
    cv.text(x + 5, (y0 + y1) / 2 + 3.5, label, size, kind="dim")


def leader(cv, pts, label, tx, ty, anchor="start", size=10, mono=False, color=TEXT):
    cv.line(pts, SLATE, 0.6)
    cv.circle(pts[0][0], pts[0][1], 1.3, fill=SLATE, stroke=SLATE, sw=0.3)
    cv.text(tx, ty, label, size, font="mono" if mono else "sans", color=color, anchor=anchor, kind="callout")


def fig_task(slide=False):
    W, H = 1200, 520
    TOP, BOT = 56, 498          # report trims 52 top / 20 bottom
    cv = Canvas(W, H)
    if not slide:
        cv.text(14, 28, "3단계 실험 태스크와 평가 설계: 2D 방-문 격자 → 3D MuJoCo 무대 → 실물 MasterPi 벤치",
                15, bold=True, kind="title")
        cv.text(14, 45, "같은 방-문-표지 구조를 세 층위에서 검증한다. 치수는 보고서·MJCF 값. † = 논문 원고에만 있는 수치.",
                10, color=MUTED, kind="title")
        cv.text(14, 514, "근거: arch/verified_robot_code_tasks.md (2D: ugrp-b1h, 3D: 20261123-phase3 REPORT-ROOMS3 · "
                "REPORT-HANDOVER-GATE, 실물: sim2real-work).", 8.5, color=MUTED, kind="foot")

    # ---------------------------------------------------------------- (a) --
    ax = 16
    cell = 104
    fx, fy = ax + 30, 92
    w3 = 3 * cell
    gap = 30
    for yy in (fy, fy + cell):
        cv.line([(fx, yy), (fx + w3, yy)], INK, 1.8, cap="square")
    for xx in (fx, fx + w3):
        cv.line([(xx, fy), (xx, fy + cell)], INK, 1.8, cap="square")
    for i in (1, 2):
        wx = fx + i * cell
        cv.line([(wx, fy), (wx, fy + cell / 2 - gap / 2)], INK, 1.8)
        cv.line([(wx, fy + cell / 2 + gap / 2), (wx, fy + cell)], INK, 1.8)
        cv.rect(wx - 8, fy + cell / 2 - 8, 16, 16, fill="none", stroke=SLATE, sw=0.9, rx=0, dash="2.5,1.5")
    for i in range(3):
        cv.text(fx + i * cell + 6, fy + 14, f"room {i}", 10, color=MUTED, kind="fp")
    goals = [(fx + 2 * cell + 76, fy + 30), (fx + cell + 80, fy + 26), (fx + 26, fy + 80)]
    boxes = [(fx + 28, fy + 38), (fx + cell + 30, fy + 30), (fx + 2 * cell + 26, fy + 78)]
    for gx, gy in goals:
        cv.circle(gx, gy, 8, fill="none", stroke=INK, sw=1.1)
        cv.circle(gx, gy, 2.2, fill=INK, stroke=INK, sw=0.4)
    for bx, by in boxes:
        cv.rect(bx - 7, by - 7, 14, 14, fill=GRAY, stroke=INK, sw=0.8, rx=0)
    for i in range(3):
        rx_, ry_ = fx + i * cell + 66, fy + 82
        cv.circle(rx_, ry_, 7.5, fill=INK, stroke=INK, sw=0.6)
        cv.text(rx_, ry_ + 3.4, f"{i + 1}", 9, bold=True, color=WHITE, anchor="middle", kind="glyph")
    # handoffs: room 0 box -> door slot -> room 1 robot carries on; room 1 box -> door -> room 2
    my = fy + cell / 2
    cv.line([(fx + 28, fy + 46), (fx + 28, my), (fx + cell - 15, my)], BLUE, 1.2)
    cv.head(fx + cell - 9, my, 0, BLUE, L=6.5, Wd=5)
    cv.line([(fx + cell + 9, my + 4), (fx + cell + 40, my + 4)], BLUE, 1.2, "3,2")
    cv.head(fx + cell + 46, my + 4, 0, BLUE, L=6.5, Wd=5)
    # callouts under the plan
    leader(cv, [(fx + 2 * cell, fy + cell / 2 + 9), (fx + 2 * cell, fy + cell + 18)], "door[0.5, 1.0] · cap 1", fx + 2 * cell + 4,
           fy + cell + 30, anchor="start", mono=True, size=10)
    cv.text(fx, fy + cell + 30, "goal ◎ robot ● box ■", 10, color=MUTED, kind="fp")
    cv.text(fx + cell + 12, my + 22, "handoff", 10, color=BLUE, kind="fp")
    # scaling strip: 1x3 ... 6x3
    sy = fy + cell + 50
    cv.text(fx, sy + 4, "grid", 10, color=MUTED, kind="fp")
    gx0 = fx + 34
    for k, rows_ in enumerate((1, 2, 4, 6)):
        cx_ = gx0 + k * 62
        for rr in range(rows_):
            for cc in range(3):
                cv.rect(cx_ + cc * 8, sy - 6 + rr * 8, 8, 8, fill=FILL2 if rr else WHITE, stroke=INK, sw=0.6, rx=0)
        cv.text(cx_ + 28, sy + 4, f"{rows_}×3", 10, font="mono", color=TEXT, kind="fp")
    cv.text(gx0 + 3 * 62 + 56, sy + 4, "→ N = 3 … 18†", 10, kind="fp")
    # table
    t_y = 330
    booktabs(cv, ax + 4, t_y,
             [(118, "l", "sans"), (128, "l", "sans"), (130, "l", "mono")],
             [["Complexity axis", "Range", "Knob"],
              ["Team size N", "3 – 18 robots†", "1×3 … 6×3"],
              ["Output budget L_max", "8k – 32k tok†", "16k (default)†"],
              ["Density ρ = M/N, dist.", "R = 1, 2 · far · h12", "map_sets.py"],
              ["Mid-episode fault", "poffm4·link1m·hw2m4", "fault_3r_launch.py"],
              ["Plan horizon H", "5 (control: 1)†", "--horizon"]])
    cv.text(ax + 192, 488, "(a) 2D 방-문 격자 태스크 (rooms-doors)", 12, bold=True, anchor="middle", kind="caption")

    # ---------------------------------------------------------------- (b) --
    bx0 = 414
    s = 42.0                         # pt per metre
    rw, rh = 2.65 * s, 2.70 * s
    ox, oy = bx0 + 22, 108
    tot = 3 * rw
    door = 1.10 * s
    # ceiling camera footprints (two overlapping views)
    cv.rect(ox - 6, oy - 8, tot * 0.58, rh + 16, fill="none", stroke=FAINT, sw=0.8, rx=0, dash="4,2.5")
    cv.rect(ox + tot * 0.42 + 6, oy - 4, tot * 0.58, rh + 8, fill="none", stroke=FAINT, sw=0.8, rx=0, dash="1.5,2")
    # walls (0.05 m) with door openings centred on the shared walls
    wt = max(0.05 * s, 2.0)
    cv.line([(ox, oy), (ox + tot, oy)], INK, wt, cap="square")
    cv.line([(ox, oy + rh), (ox + tot, oy + rh)], INK, wt, cap="square")
    cv.line([(ox, oy), (ox, oy + rh)], INK, wt, cap="square")
    cv.line([(ox + tot, oy), (ox + tot, oy + rh)], INK, wt, cap="square")
    for i in (1, 2):
        wx = ox + i * rw
        cv.line([(wx, oy), (wx, oy + rh / 2 - door / 2)], INK, wt)
        cv.line([(wx, oy + rh / 2 + door / 2), (wx, oy + rh)], INK, wt)
        # two one-box handover slots per door (one per direction), centres 0.55 m apart
        for sgn in (-1, 1):
            cyy = oy + rh / 2 + sgn * 0.275 * s
            cv.rect(wx - 6, cyy - 6, 12, 12, fill="none", stroke=BLUE, sw=0.8, rx=0, dash="2,1.5")
    # ArUco signs on the south wall
    for i in range(3):
        sx_ = ox + i * rw + rw / 2
        cv.rect(sx_ - 0.125 * s, oy + rh - 3, 0.25 * s, 6, fill=INK, stroke=INK, sw=0.5, rx=0)
        cv.text(sx_, oy + rh + 16, f"Sign {11 + i}", 10, font="mono", anchor="middle", kind="fp")
    # robots r1-r3 (top view rectangles with heading tick) and boxes
    for i in range(3):
        rx_, ry_ = ox + i * rw + 70, oy + rh / 2 + 22
        cv.rect(rx_ - 7, ry_ - 9, 14, 18, fill=WHITE, stroke=INK, sw=1.0, rx=1)
        cv.line([(rx_, ry_ - 9), (rx_, ry_ - 14)], INK, 1.0)
        cv.text(rx_ + 10, ry_ + 4, f"r{i + 1}", 10, font="mono", kind="fp")
    for i, (dx, dy) in enumerate(((0.9, 0.55), (1.7, 0.6), (0.8, 0.5))):
        cv.rect(ox + i * rw + dx * s - 3, oy + dy * s - 3, 6, 6, fill=GRAY, stroke=INK, sw=0.6, rx=0)
    # dimensions
    dim_h(cv, ox, ox + tot, oy - 22, "7.95 m", ext=oy - 9)
    dim_h(cv, ox, ox + rw, oy + rh + 32, "2.65 m", above=False, ext=oy + rh + 3)
    dim_v(cv, ox + tot + 14, oy, oy + rh, "2.70 m", ext=ox + tot + 2)
    wx = ox + 2 * rw
    cv.line([(wx + 10, oy + rh / 2 - door / 2), (wx + 22, oy + rh / 2 - door / 2)], FAINT, 0.5)
    cv.line([(wx + 10, oy + rh / 2 + door / 2), (wx + 22, oy + rh / 2 + door / 2)], FAINT, 0.5)
    cv.line([(wx + 18, oy + rh / 2 - door / 2), (wx + 18, oy + rh / 2 + door / 2)], INK, 0.7)
    for yy in (oy + rh / 2 - door / 2, oy + rh / 2 + door / 2):
        cv.line([(wx + 15.5, yy + 2.5), (wx + 20.5, yy - 2.5)], INK, 0.9)
    cv.text(wx + 23, oy + rh / 2 - 6, "door", 10, kind="dim")
    cv.text(wx + 23, oy + rh / 2 + 7, "1.10 m", 10, kind="dim")
    # callouts
    cv.text(bx0 + 4, 290, "ceiling cam ×2 (gray dashed), pose err ≤ 6.6 mm", 10, color=MUTED, kind="fp")
    cv.text(bx0 + 4, 305, "handover slot ×2 / door (blue dashed), 0.55 m apart", 10, color=MUTED, kind="fp")
    # box detail (front view, mm)
    dx0, dy0 = bx0 + 320, 262
    bw, bh = 34 * 0.8, 32 * 0.8
    cv.rect(dx0, dy0, bw, bh, fill=FILL2, stroke=INK, sw=1.0, rx=0)
    cv.text(dx0 + bw / 2, dy0 - 4, "34 mm", 10, anchor="middle", kind="dim")
    cv.text(dx0 + bw + 4, dy0 + bh / 2 + 3.5, "32", 10, kind="dim")
    cv.text(dx0 - 6, dy0 + 11, "box", 10, bold=True, anchor="end", kind="dim")
    cv.text(dx0 + bw / 2, dy0 + bh + 14, "40 mm deep · 30 g", 10, color=MUTED, anchor="middle", kind="dim")
    t_y = 330
    booktabs(cv, bx0 + 2, t_y,
             [(118, "l", "sans"), (140, "l", "sans"), (118, "r", "sans")],
             [["Task", "Setup", "Result"],
              ["2-room handover", "12 trials × 2 (role swap)", "21 / 24†"],
              ["3-room transport", "2D seeds 0 / 3 / 6", "2 / 3 seeds†"],
              ["Wide-start ACT", "40 starts", "2 → 8 / 40†"],
              ["", "  + RGB pre-align P5", "38 / 40†"],
              ["Engine", "MuJoCo 3.16.0", "30 actuators"],
              ["Dynamics", "structural only", "uncalibrated"]])
    cv.text(bx0 + 190, 488, "(b) 3D MuJoCo 물리 무대 (2.65 × 2.70 m × 3)", 12, bold=True, anchor="middle",
            kind="caption")

    # ---------------------------------------------------------------- (c) --
    cx0 = 810
    # mecanum chassis, top view
    chx, chy, chw, chh = cx0 + 70, 156, 64, 84
    cv.rect(chx, chy, chw, chh, fill=FILL, stroke=INK, sw=1.2, rx=2)
    for (wx_, wy_, sgn) in ((chx - 15, chy + 6, 1), (chx + chw + 3, chy + 6, -1),
                            (chx - 15, chy + chh - 30, -1), (chx + chw + 3, chy + chh - 30, 1)):
        cv.rect(wx_, wy_, 12, 28, fill=WHITE, stroke=INK, sw=1.0, rx=1)
        for k in range(5):
            yy = wy_ + 3 + k * 5
            cv.line([(wx_ + 2, yy + (4 if sgn > 0 else 0)), (wx_ + 10, yy + (0 if sgn > 0 else 4))], INK, 0.7)
    # boards on the deck
    cv.rect(chx + 8, chy + 34, 48, 20, fill=WHITE, stroke=SLATE, sw=0.8, rx=0)
    cv.text(chx + 32, chy + 48, "RPi 4B", 9, anchor="middle", kind="glyph")
    cv.rect(chx + 8, chy + 58, 48, 18, fill=WHITE, stroke=SLATE, sw=0.8, rx=0)
    cv.text(chx + 32, chy + 71, "STM32", 9, anchor="middle", kind="glyph")
    # arm: base yaw joint -> links -> gripper (forward = up)
    jx = chx + chw / 2
    j0 = (jx, chy + 30)
    j1 = (jx, chy - 14)
    j2 = (jx, chy - 40)
    cv.line([j0, j1, j2], INK, 3.2, cap="round")
    for j in (j0, j1, j2):
        cv.circle(*j, 3.6, fill=WHITE, stroke=INK, sw=1.1)
    gy = j2[1] - 4
    cv.line([(jx - 9, gy), (jx + 9, gy)], INK, 1.6)
    cv.line([(jx - 9, gy), (jx - 9, gy - 12)], INK, 1.6)
    cv.line([(jx + 9, gy), (jx + 9, gy - 12)], INK, 1.6)
    # wrist camera FOV and 30 mm cube
    cv.line([(jx - 30, gy - 42), (jx, gy - 2), (jx + 30, gy - 42)], SLATE, 0.8, "3,2")
    cv.rect(jx - 7, gy - 34, 14, 14, fill=GRAY, stroke=INK, sw=0.9, rx=0)
    # callouts (right side)
    tx = cx0 + 196
    leader(cv, [(jx + 8, gy - 27), (tx - 6, gy - 27)], "30 mm cube (bench target)", tx, gy - 23.5)
    leader(cv, [(jx + 22, gy - 34), (tx - 6, gy - 44)], "wrist cam 640×480 fisheye", tx, gy - 40.5)
    leader(cv, [(j1[0] + 4, j1[1]), (tx - 6, j1[1])], "arm: 4 joints + gripper", tx, j1[1] + 3.5)
    cv.text(tx, j1[1] + 17, "5 servos · PWM 500–2500", 10, color=MUTED, kind="callout")
    leader(cv, [(chx + chw + 12, chy + 20), (tx - 6, chy + 30)], "mecanum ×4", tx, chy + 33.5)
    cv.text(tx, chy + 47, "speed 35–100 (int)", 10, color=MUTED, kind="callout")
    leader(cv, [(chx + 56, chy + 67), (tx - 6, chy + 70)], "I2C 0x7A · 5 ms gap", tx, chy + 73.5, mono=False)
    cv.text(jx, chy + chh + 18, "top view · forward ↑", 10, color=MUTED, anchor="middle", kind="fp")
    cv.text(cx0 + 4, 286, "Bench protocol: 84 trials · paired pulses ≤ 0.15 s · 30 mm cube", 10, kind="fp")
    cv.text(cx0 + 4, 301, "ugrp1_t03_camera_bench.json (84 rows)", 10, font="mono", color=MUTED, kind="fp")
    t_y = 330
    booktabs(cv, cx0 + 2, t_y,
             [(140, "l", "sans"), (96, "r", "sans"), (140, "r", "sans")],
             [["Quantity", "Sim", "Real (ugrp1)"],
              ["Min. forward step", "10.95 mm", "15.3 mm (+40%)†"],
              ["Lateral leak", "—", "≈ 14 %†"],
              ["Turn rate @ speed 40", "—", "2–3× sim†"],
              ["ACT latency (2-core CPU)", "—", "1.0–1.1 s†"],
              ["Dead-zone drop", "—", "49–81 %†"],
              ["Verified lifts", "—", "0†"]])
    cv.text(cx0 + 190, 488, "(c) 실물 MasterPi 계측 프로토콜 (ugrp1)", 12, bold=True, anchor="middle", kind="caption")

    errs = cv.check("task" + ("_slide" if slide else ""), content=(0, TOP, W, BOT))
    return cv, errs, (0, TOP, W, BOT - TOP)


def main():
    bad = []
    for name, fn in (("fig_arch_robot_code", fig_arch), ("fig_task_design", fig_task)):
        cv, errs, _ = fn(False)
        txt = cv.svg()
        bad += errs + lint(txt, name)
        render(txt, name)
        cs, errs_s, (vx, vy, vw, vh) = fn(True)
        bad += errs_s
        # slide: title-free content crop, padded to 16:9 when the content is wider than 16:9
        tw, th = vw, max(vh, vw * 9 / 16)
        view = (vx, vy - (th - vh) / 2, tw, th)
        txt_s = cs.svg(view=view)
        render(txt_s, name + "_slide", pdf=False)
        (OUT / f"{name}_slide.svg").unlink()
    if bad:
        print(f"FAILED: {len(bad)} problems")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
