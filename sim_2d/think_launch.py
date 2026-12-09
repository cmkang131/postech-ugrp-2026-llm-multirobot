"""Run UGRP_INNER_LAUNCHER (default run_chen2d.py) with an optional NIM budget."""
from contextlib import contextmanager
import hashlib
import multiprocessing
import os
import runpy
import sys
from pathlib import Path

import think_budget


ROOT = Path(__file__).resolve().parent
MARKER = "think_budget.json"


def install_marker_guard(budget):
    """Check/write provenance while the normal runner owns its output lock."""
    import storage

    original = getattr(storage, "_ugrp_think_budget_original_locked", storage.locked)
    setting = None
    if budget is not None:
        setting = {"reasoning_budget": budget,
                   "think_budget_py_sha256": hashlib.sha256(Path(think_budget.__file__).read_bytes()).hexdigest()}

    def check(folder):
        marker = folder / MARKER
        if setting is None:
            if marker.is_file():
                raise SystemExit(f"{marker} holds a reasoning budget; set UGRP_NIM_REASONING_BUDGET to resume it.")
            return
        if marker.is_file():
            if storage.read_json(marker) != setting:
                raise SystemExit(f"{marker} holds a different reasoning budget or patch. Use a new --out.")
        elif (folder / "run.json").is_file() or (folder / "episodes").exists():
            raise SystemExit(f"{folder} already has results without {MARKER}. Use a new --out.")
        else:
            storage.write_json(marker, setting)

    @contextmanager
    def locked(path):
        with original(path):
            if Path(path).name == ".runner.lock":
                check(Path(path).parent)
            yield

    storage.locked = locked
    storage._ugrp_think_budget_original_locked = original


def inner_launcher():
    name = os.environ.get("UGRP_INNER_LAUNCHER", "run_chen2d.py")
    launcher = (ROOT / name).resolve()
    if (launcher.suffix != ".py" or not launcher.is_relative_to(ROOT)
            or not launcher.is_file() or launcher == Path(__file__).resolve()):
        raise SystemExit("UGRP_INNER_LAUNCHER must name another local Python launcher")
    return launcher


def main():
    launcher = inner_launcher()
    if not any(argument in ("-h", "--help") for argument in sys.argv[1:]):
        try:
            budget = think_budget.install()
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if budget is not None and multiprocessing.get_start_method() != "fork":
            raise SystemExit("think_launch.py needs the fork start method so workers keep the reasoning-budget patch")
        install_marker_guard(budget)
    sys.argv = [str(launcher), *sys.argv[1:]]
    sys.path[0] = str(launcher.parent)
    runpy.run_path(str(launcher), run_name="__main__")


if __name__ == "__main__":
    main()
