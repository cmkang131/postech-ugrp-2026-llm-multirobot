"""Fault-injection overlay on top of async_launch.py for 3-robot (1x3) CMAS vs OWN vs Hybrid runs.

Touches no hashed core file. It only installs fault hooks (async_launch.FAULT) and a `fault.json`
sidecar marker; every fault decision is taken inside async_launch's event loop, identically for all
structures. Revised 2026-12-07 after CLAUDE-CRITIQUE-20261207.md section 3.

UGRP_FAULT_MODE (times are simulated seconds since the episode start):
  none
      No fault (baseline through the same launcher).
  planner_offline:<t_start>
      The central planner host dies at t_start. CMAS: no further central call; an in-flight central
      reply is lost; robots finish moves they already hold; the episode ends `planner_offline`.
      OWN and GROUP have no central host and are unaffected. Hybrid (UGRP_HYBRID_HEARTBEAT_S with
      --frameworks CMAS) notices the missing heartbeat at t_start + heartbeat_s and switches to OWN.
  robot_hw:<robot_idx>:<t_start>
      Robot k's hardware fails at t_start, for every structure alike: its doable list is emptied in
      every later prompt and at execution, its queued moves are dropped, and its own (OWN) writer
      stops. CMAS/Hybrid keep planning for the remaining robots. Requires rooms with door spots.
  robot_link:<robot_idx>:<delay_s>:<t_start>:<t_end>
      Robot k's radio link is slow during [t_start, t_end). CMAS/Hybrid-before-switch: central
      commands for robot k arrive delay_s late (only robot k waits; the planner replans for the
      others meanwhile). OWN/Hybrid-after-switch: robot k's own writer replies delay_s later.
Robot indices are row-major (0, 1, 2 on 1x3).

UGRP_ASYNC_STEP_S must be > 0 (physical move time, e.g. 3.0 s for MasterPi); otherwise a fault
experiment collapses to "number of calls x delay".

Usage:
  UGRP_ASYNC_EXEC=1 UGRP_ASYNC_STEP_S=3.0 UGRP_FAULT_MODE=robot_link:1:20:10:200 \
    [UGRP_HYBRID_HEARTBEAT_S=30] [UGRP_ASYNC_INNER_LAUNCHER=far_launch.py] \
    python3 -B fault_3r_launch.py <run_chen2d arguments> --frameworks CMAS
"""
from __future__ import annotations

import hashlib
import multiprocessing
import os
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FAULT_ENV = "UGRP_FAULT_MODE"
MARKER = "fault.json"
FORBIDDEN_INNER = ("fault_3r_launch.py", "async_launch.py")


def _num(text, what, *, integer=False):
    try:
        value = int(text) if integer else float(text)
    except (TypeError, ValueError):
        raise SystemExit(f"{FAULT_ENV}: {what} must be {'an integer' if integer else 'a number'}, got {text!r}")
    if not integer and (value != value or value in (float("inf"), float("-inf"))):
        raise SystemExit(f"{FAULT_ENV}: {what} must be finite")
    return value


def parse_fault(raw=None):
    """Return a dict describing the fault. Raises SystemExit on any malformed value."""
    raw = (os.environ.get(FAULT_ENV, "") if raw is None else raw).strip()
    if not raw:
        raise SystemExit(f"{FAULT_ENV} is required: none | planner_offline:<t> | robot_hw:<k>:<t> | "
                         "robot_link:<k>:<delay_s>:<t_start>:<t_end>")
    kind, *parts = raw.split(":")
    if kind == "none" and not parts:
        return dict(fault_mode="none")
    if kind == "planner_offline" and len(parts) == 1:
        t = _num(parts[0], "t_start")
        if t < 0:
            raise SystemExit(f"{FAULT_ENV}: t_start must be >= 0")
        return dict(fault_mode=kind, t_start=t)
    if kind == "robot_hw" and len(parts) == 2:
        k, t = _num(parts[0], "robot_idx", integer=True), _num(parts[1], "t_start")
        if k < 0 or t < 0:
            raise SystemExit(f"{FAULT_ENV}: robot_idx and t_start must be >= 0")
        return dict(fault_mode=kind, robot_idx=k, t_start=t)
    if kind == "robot_link" and len(parts) == 4:
        k = _num(parts[0], "robot_idx", integer=True)
        delay, t0, t1 = (_num(p, n) for p, n in zip(parts[1:], ("delay_s", "t_start", "t_end")))
        if k < 0 or delay <= 0 or t0 < 0 or t1 <= t0:
            raise SystemExit(f"{FAULT_ENV}: need robot_idx >= 0, delay_s > 0, 0 <= t_start < t_end")
        return dict(fault_mode=kind, robot_idx=k, delay_s=delay, t_start=t0, t_end=t1)
    if kind == "planner_offline_moves" and len(parts) == 1:
        km = _num(parts[0], "k_moves", integer=True)
        if km < 1:
            raise SystemExit(f"{FAULT_ENV}: k_moves must be >= 1")
        return dict(fault_mode=kind, k_moves=km)
    if kind == "robot_hw_moves" and len(parts) == 2:
        k = _num(parts[0], "robot_idx", integer=True)
        km = _num(parts[1], "k_moves", integer=True)
        if k < 0 or km < 1:
            raise SystemExit(f"{FAULT_ENV}: need robot_idx >= 0, k_moves >= 1")
        return dict(fault_mode=kind, robot_idx=k, k_moves=km)
    if kind == "robot_link_moves" and len(parts) == 4:
        k = _num(parts[0], "robot_idx", integer=True)
        delay = _num(parts[1], "delay_s")
        m0 = _num(parts[2], "start_moves", integer=True)
        m1 = _num(parts[3], "end_moves", integer=True)
        if k < 0 or delay <= 0 or m0 < 0 or m1 <= m0:
            raise SystemExit(f"{FAULT_ENV}: need robot_idx >= 0, delay_s > 0, 0 <= start_moves < end_moves")
        return dict(fault_mode=kind, robot_idx=k, delay_s=delay, start_moves=m0, end_moves=m1)
    raise SystemExit(f"Unsupported {FAULT_ENV}={raw!r}")


class FaultModel:
    """async_launch.NoFault-compatible hooks for one parsed fault."""

    def __init__(self, setting):
        self.setting = dict(setting)
        self.kind = setting["fault_mode"]

    def describe(self):
        return dict(self.setting)

    def boundaries(self):
        s = self.setting
        if self.kind in ("planner_offline", "robot_hw"):
            return [s["t_start"]]
        if self.kind == "robot_link":
            return [s["t_start"], s["t_end"]]
        return []

    def planner_alive(self, t, moves=0):
        if self.kind == "planner_offline":
            return not (t >= self.setting["t_start"])
        if self.kind == "planner_offline_moves":
            return not (moves >= self.setting["k_moves"])
        return True

    def robot_disabled(self, robot_idx, t, moves=0):
        s = self.setting
        if self.kind == "robot_hw":
            return robot_idx == s["robot_idx"] and t >= s["t_start"]
        if self.kind == "robot_hw_moves":
            return robot_idx == s["robot_idx"] and moves >= s["k_moves"]
        return False

    def _link(self, robot_idx, t, moves=0):
        s = self.setting
        if self.kind == "robot_link":
            return robot_idx == s["robot_idx"] and s["t_start"] <= t < s["t_end"]
        if self.kind == "robot_link_moves":
            return robot_idx == s["robot_idx"] and s["start_moves"] <= moves < s["end_moves"]
        return False

    def command_delay(self, robot_idx, t, moves=0):
        return self.setting["delay_s"] if self._link(robot_idx, t, moves=moves) else 0.0

    def writer_extra_latency(self, robot_idx, t, moves=0):
        return self.setting["delay_s"] if self._link(robot_idx, t, moves=moves) else 0.0

    def validate(self, runtime):
        k = self.setting.get("robot_idx")
        if k is not None and k >= len(runtime.robots):
            raise ValueError(f"{FAULT_ENV}: robot_idx {k} out of range for {len(runtime.robots)} robots")
        if self.kind in ("robot_hw", "robot_hw_moves") and runtime.spec.prompt_env != "rooms-doors":
            raise ValueError("robot_hw requires --env rooms with --handoff-capacity (door spots)")


def inner_launcher(async_launch):
    """async_launch's allow-list, minus this file and async_launch.py itself (no recursion)."""
    name = os.environ.get(async_launch.INNER_ENV, async_launch.DEFAULT_INNER)
    if name in FORBIDDEN_INNER:
        raise SystemExit(f"{async_launch.INNER_ENV}={name} would recurse into the async/fault overlay")
    launcher = async_launch.inner_launcher()
    if launcher == Path(__file__).resolve():
        raise SystemExit(f"{async_launch.INNER_ENV} must not name fault_3r_launch.py")
    return launcher


def install_fault(setting):
    import async_launch

    if not isinstance(async_launch.FAULT, async_launch.NoFault) or getattr(async_launch.FAULT, "kind", None):
        raise SystemExit("a fault model is already installed in this process")
    async_launch.FAULT = FaultModel(setting)


def install_fault_marker(sha, setting, extra):
    import storage

    original = storage.locked
    marker_value = dict(setting, **extra, fault_3r_launch_py_sha256=sha)

    def check(folder):
        marker = folder / MARKER
        if marker.is_file():
            if storage.read_json(marker) != marker_value:
                raise SystemExit(f"{marker} holds a different fault setting. Use a new --out.")
        elif (folder / "run.json").is_file() or (folder / "episodes").exists():
            raise SystemExit(f"{folder} already has results without {MARKER}. Use a new --out.")
        else:
            storage.write_json(marker, marker_value)

    @contextmanager
    def locked(path):
        with original(path):
            p = Path(path)
            if p.name == ".runner.lock":
                if not (p.parent / "async.json").is_file():
                    yield
                    check(p.parent)
                    return
                check(p.parent)
            yield

    storage.locked = locked


def main():
    sys.dont_write_bytecode = True
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import async_launch

    launcher = inner_launcher(async_launch)
    if not any(a in ("-h", "--help") for a in sys.argv[1:]):
        async_launch.require_enabled()
        setting = parse_fault()
        if multiprocessing.get_start_method() != "fork":
            raise SystemExit("fault_3r_launch.py requires fork start method")
        async_launch.check_arguments(sys.argv[1:])
        step_s = async_launch.step_seconds()
        if setting["fault_mode"] != "none" and step_s <= 0:
            raise SystemExit(f"{async_launch.STEP_S_ENV} must be > 0 for a fault experiment (e.g. 3.0)")
        async_sha = hashlib.sha256((ROOT / "async_launch.py").read_bytes()).hexdigest()
        fault_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
        install_fault(setting)
        async_launch.install_async()
        async_launch.install_marker(async_sha)
        install_fault_marker(fault_sha, setting, dict(step_s=step_s, hybrid_heartbeat_s=async_launch.hybrid_heartbeat(),
                                                      inner_launcher=launcher.name))

    sys.argv = [str(launcher), *sys.argv[1:]]
    runpy.run_path(str(launcher), run_name="__main__")


if __name__ == "__main__":
    main()
