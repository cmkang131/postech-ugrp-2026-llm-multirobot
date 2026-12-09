"""Per-episode cap on logical model calls for the Chen runner.

UGRP_LOGICAL_CALL_CAP=N (integer >= 1, required) ends an episode as "call budget exceeded" when its next logical call
would exceed N. One logical call is one LLM.CallSession.call(), i.e. one calls/NNNNN.json file. Physical attempts inside
a call (429/5xx/transport retries, cut-off or unusable reply retries) are not counted. The counter is
CallSession.cursor, which advances once per logical call (LLM.py:318), so resumed replays count as they did originally.

episodes.csv api_calls is NOT this count on a real route: it sums every metered attempt (LLM.py:195-197, 319), so a
capped episode can show api_calls > cap. Compare the cap with the number of files in the episode's calls/ folder.

UGRP_CAP_INNER_LAUNCHER names the launcher that runs next (default run_chen2d.py). think_launch.py reads
UGRP_INNER_LAUNCHER for its own inner launcher, so UGRP_INNER_LAUNCHER is refused unless the inner launcher is
think_launch.py, and an ignored chain setting cannot silently change the route.

The first lock of an output folder writes cap.json there (cap, counting rule, this file's sha256). A folder that holds a
different cap, or results but no cap.json, is refused. The fork start method is required so pool workers inherit the patch.

Usage: UGRP_LOGICAL_CALL_CAP=3 python3 -B cap_launch.py <run_chen2d arguments>
Chain: UGRP_LOGICAL_CALL_CAP=3 UGRP_CAP_INNER_LAUNCHER=think_launch.py UGRP_INNER_LAUNCHER=big_boards_launch.py \
       UGRP_NIM_REASONING_BUDGET=<int> python3 -B cap_launch.py <run_chen2d arguments>
"""
import hashlib
import multiprocessing
import os
import re
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAP_ENV = "UGRP_LOGICAL_CALL_CAP"
INNER_ENV = "UGRP_CAP_INNER_LAUNCHER"
THINK = "think_launch.py"
BUDGET_LABEL = "call budget exceeded"
MARKER = "cap.json"
COUNTING = ("LLM.CallSession.call invocations (calls/NNNNN.json). Physical attempts inside one call, including "
            "429/5xx/transport and reply retries, are not counted; episodes.csv api_calls counts them.")


def configured_cap():
    value = os.environ.get(CAP_ENV)
    if value is None or re.fullmatch(r"[0-9]+", value) is None or int(value) < 1:
        raise SystemExit(f"{CAP_ENV} must be set to an integer >= 1 (no episode runs without a cap from this launcher)")
    return int(value)


def inner_launcher():
    name = os.environ.get(INNER_ENV, "run_chen2d.py")
    launcher = (ROOT / name).resolve()
    if (launcher.suffix != ".py" or not launcher.is_relative_to(ROOT)
            or not launcher.is_file() or launcher == Path(__file__).resolve()):
        raise SystemExit(f"{INNER_ENV} must name another local Python launcher")
    if "UGRP_INNER_LAUNCHER" in os.environ and launcher.name != THINK:
        raise SystemExit(f"UGRP_INNER_LAUNCHER is read by {THINK} only; set {INNER_ENV}={THINK} to chain through it")
    return launcher


def install_call_cap(cap):
    """Refuse the call that would be the (cap + 1)th logical call of an episode. No model request is made for it."""
    import LLM
    from limits import StopEpisode

    original = LLM.CallSession.call
    if getattr(original, "_ugrp_logical_call_cap", False):
        raise SystemExit("the logical-call cap is already installed in this process")

    def call(self, messages, *args, **kwargs):
        if self.cursor >= cap:
            raise StopEpisode(BUDGET_LABEL, f"logical call {self.cursor + 1} would exceed {CAP_ENV}={cap}")
        return original(self, messages, *args, **kwargs)

    call._ugrp_logical_call_cap = True
    LLM.CallSession.call = call


def install_marker(cap, sha):
    """Check or write cap.json while the runner owns its output lock, as think_launch.py does."""
    import storage

    original = storage.locked
    setting = dict(logical_call_cap=cap, counted=COUNTING, cap_launch_py_sha256=sha)

    def check(folder):
        marker = folder / MARKER
        if marker.is_file():
            if storage.read_json(marker) != setting:
                raise SystemExit(f"{marker} holds a different logical-call cap. Use a new --out.")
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


def main():
    sys.dont_write_bytecode = True
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    launcher = inner_launcher()
    if not any(argument in ("-h", "--help") for argument in sys.argv[1:]):
        cap = configured_cap()
        if multiprocessing.get_start_method() != "fork":
            raise SystemExit("cap_launch.py needs the fork start method so pool workers keep the call cap")
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        install_call_cap(cap)
        install_marker(cap, sha)
        print(f"cap_launch.py logical_call_cap={cap} inner={launcher.name} sha256={sha}", file=sys.stderr, flush=True)
    sys.argv = [str(launcher), *sys.argv[1:]]
    sys.path[0] = str(launcher.parent)
    runpy.run_path(str(launcher), run_name="__main__")


if __name__ == "__main__":
    main()
