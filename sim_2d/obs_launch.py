"""CHEN2D-28 opt-in launcher: run_chen2d.py with --observation {full, local, neighbor} (BoxNet2 or rooms, matched protocol).

This file and observation.py are NOT hashed sources (storage.BOXNET2_SOURCES), so code_version does not change
and a plain `python3 run_chen2d.py ...` is untouched. The launcher removes --observation from the arguments, patches
the matched prompt functions in memory (observation.py), then calls run_chen2d.main(). Same pattern as
big_boards_launch.py. The recorded code_version/source_sha256 do NOT cover the two files; their sha256 is printed to
stderr at each start and written to <out>/observation.json, the marker that says which mode produced the out folder.

  python3 -B obs_launch.py --observation local <run_chen2d.py arguments>
  LAUNCHER=obs_launch.py UGRP_OBSERVATION=neighbor bash runs/nim-one.sh ...   (env var = default for the flag)

full installs nothing. local and neighbor require --env boxnet2 or rooms --protocol matched and the fork start method (pool
workers must inherit the patch). An --out folder that already holds results of another mode is refused.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = "observation.json"


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def split_args(argv):
    """(mode, remaining argv, --env, --protocol, --out) without importing run_chen2d."""
    mode_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mode_parser.add_argument("--observation", choices=("full", "local", "neighbor"),
                             default=os.environ.get("UGRP_OBSERVATION") or "full")
    mode, rest = mode_parser.parse_known_args(argv)
    peek = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    peek.add_argument("--env", choices=("boxnet1", "boxnet2", "rooms"), default="boxnet1")
    peek.add_argument("--protocol", choices=("legacy", "matched"))
    peek.add_argument("--out")
    seen, _ = peek.parse_known_args(rest)
    protocol = seen.protocol or ("matched" if seen.env in ("boxnet2", "rooms") else "legacy")  # run_chen2d's boxnet2/rooms default
    return mode.observation, rest, seen.env, protocol, seen.out


def check_out(mode, out):
    """Refuse to mix modes in one folder. Returns the marker path, or None when there is no --out."""
    if out is None:
        return None
    from storage import local_path
    folder = local_path(out)
    marker = folder / MARKER
    held = json.loads(marker.read_text())["observation"] if marker.is_file() else None
    has_results = (folder / "run.json").is_file() or (folder / "episodes").exists()
    if held is not None and held != mode:
        raise SystemExit(f"--out {out} holds observation={held} results; requested {mode}. Use a new --out.")
    if held is None and has_results and mode != "full":
        raise SystemExit(f"--out {out} already holds full-observation results; requested {mode}. Use a new --out.")
    return marker


def install_gai_hooks(run_chen2d):
    """Add the GAI-only runner aliases without changing fingerprinted sources."""
    original_arg = run_chen2d.model_arg
    if not getattr(original_arg, "_gai_models", False):
        def model_arg(value):
            if isinstance(value, str) and value.startswith("gai/") and len(value) > len("gai/"):
                return value
            return original_arg(value)
        model_arg._gai_models = True
        run_chen2d.model_arg = model_arg

    import LLM
    original_limits = LLM.transport_limits
    if not getattr(original_limits, "_gai_limits", False):
        def transport_limits(model):
            if isinstance(model, str) and model.startswith("gai/"):
                return LLM.NIM_MAX_TRANSPORT_ATTEMPTS, LLM.NIM_TRANSPORT_RETRY_TOTAL_S
            return original_limits(model)
        transport_limits._gai_limits = True
        LLM.transport_limits = transport_limits
        run_chen2d.transport_limits = transport_limits

    original_call = LLM.CallSession.real_call
    if not getattr(original_call, "_gai_messages", False):
        def real_call(session, wire, result, key, prefix_reader=None):
            if session.model.startswith("gai/"):
                wire = session.api.GAIMessagePrompt(wire, result["messages"])
            return original_call(session, wire, result, key, prefix_reader)
        real_call._gai_messages = True
        LLM.CallSession.real_call = real_call


def main(after_install=None):
    mode, rest, env, protocol, out = split_args(sys.argv[1:])
    if mode != "full" and (env not in ("boxnet2", "rooms") or protocol != "matched"):
        raise SystemExit(f"--observation {mode} requires --env boxnet2 or rooms --protocol matched")
    sys.path.insert(0, str(ROOT))
    marker = check_out(mode, out)
    if mode != "full" and multiprocessing.get_start_method() != "fork":
        raise SystemExit("obs_launch.py needs the fork start method so pool workers keep the patch")
    import observation  # first project import after the checks; patches before run_chen2d binds names

    observation.install(mode)
    if after_install is not None:
        after_install()
    if mode != "full":
        if marker is not None:  # without --out, run_chen2d.main() rejects the arguments itself
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(dict(observation=mode, observation_py_sha256=sha("observation.py"),
                                              obs_launch_py_sha256=sha("obs_launch.py")), indent=2) + "\n")
        print(f"obs_launch.py observation={mode}; observation.py sha256 {sha('observation.py')}, obs_launch.py sha256 "
              f"{sha('obs_launch.py')} (not covered by code_version)", file=sys.stderr, flush=True)
    import run_chen2d  # noqa: E402  (imported after the patch)
    install_gai_hooks(run_chen2d)

    sys.argv = [str(ROOT / "run_chen2d.py"), *rest]
    run_chen2d.main()


if __name__ == "__main__":
    main()
