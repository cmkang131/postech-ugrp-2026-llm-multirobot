"""Run rooms-door sensitivity experiments without changing hashed protocol files.

Flags may be supplied directly or bridged through ``nim-one.sh``:

  LAUNCHER=sensitivity_launch.py UGRP_DOOR_PRIORITY=hash HANDOFF=1 bash runs/nim-one.sh ...
  LAUNCHER=sensitivity_launch.py UGRP_RECEIVER_PAUSE=2 HANDOFF=1 bash runs/nim-one.sh ...

``sensitivity.json`` is an opt-in sidecar, not part of the ordinary run
configuration.  It records both un-hashed launcher hashes and the retained
published rooms code version.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = "sensitivity.json"


def _sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def split_args(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    env_priority = os.environ.get("UGRP_DOOR_PRIORITY") or None
    if env_priority not in (None, "hash"):
        raise SystemExit("UGRP_DOOR_PRIORITY must be 'hash' when set")
    parser.add_argument("--door-priority", nargs="?", const="hash", choices=("hash",),
                        default=env_priority, metavar="hash")
    parser.add_argument("--receiver-pause", nargs="?", const=2, type=int, metavar="K",
                        default=(int(os.environ["UGRP_RECEIVER_PAUSE"])
                                 if "UGRP_RECEIVER_PAUSE" in os.environ else 0))
    args, rest = parser.parse_known_args(argv)
    peek = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    peek.add_argument("--env", default="boxnet1")
    peek.add_argument("--protocol")
    peek.add_argument("--handoff-capacity", type=int)
    peek.add_argument("--frameworks")
    peek.add_argument("--out")
    seen, _ = peek.parse_known_args(rest)
    return args, rest, seen


def _marker(out, settings):
    from storage import code_version, local_path

    folder = local_path(out)
    path = folder / MARKER
    record = dict(door_priority="hash" if settings.door_priority else None, receiver_pause=settings.receiver_pause,
                  priority_rule="sha256(seed:step:canonical_robot)", code_version=code_version("rooms"),
                  sensitivity_py_sha256=_sha("sensitivity.py"),
                  sensitivity_launch_py_sha256=_sha("sensitivity_launch.py"))
    folder.mkdir(parents=True, exist_ok=True)
    from storage import locked, write_json
    with locked(folder / ".runner.lock"):
        if path.exists() and json.loads(path.read_text()) != record:
            raise SystemExit(f"--out {out} holds different sensitivity settings; use a new output directory")
        # A treatment marker must be present before any prior output is reused.
        # This includes a pre-created run config, episodes, or any stale file.
        if not path.exists() and any(item.name != ".runner.lock" for item in folder.iterdir()):
            raise SystemExit(f"--out {out} is nonempty and has no sensitivity marker; use a new output directory")
        if not path.exists():
            write_json(path, record)
    return record


def main():
    args, rest, seen = split_args(sys.argv[1:])
    if args.receiver_pause < 0:
        raise SystemExit("--receiver-pause must be a non-negative integer")
    if (args.door_priority is not None or args.receiver_pause) and (
            seen.env != "rooms" or seen.handoff_capacity is None or seen.handoff_capacity < 1):
        raise SystemExit("sensitivity flags require --env rooms --handoff-capacity N")
    sys.path.insert(0, str(ROOT))
    from sensitivity import Settings, install

    settings = Settings(args.door_priority == "hash", args.receiver_pause)
    if seen.out is not None:
        record = _marker(seen.out, settings)
        print("sensitivity_launch.py " + json.dumps(record, sort_keys=True) + " (un-hashed overlay)",
              file=sys.stderr, flush=True)
    install(settings)
    sys.argv = [str(ROOT / "run_chen2d.py"), *rest]
    from board_sizes import selection
    # far_launch also passes ordinary scaled maps through the standard model/observation route.
    if seen.protocol == "matched" and seen.frameworks and "DMAS" in selection(seen.frameworks):
        import dmas_launch
        dmas_launch.main()
    else:
        import far_launch
        far_launch.main()


if __name__ == "__main__":
    main()
