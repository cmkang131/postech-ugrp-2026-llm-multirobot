"""ROOMS-HARD launcher: run_chen2d.py with --map-set scaled:far<R> (rooms env, matched protocol). Composes with mix_launch.py / obs_launch.py.

Not a hashed source (storage.ROOMS_SOURCES): code_version does not change. rooms_far.py is installed in memory before run_chen2d is
imported; the sha256 of rooms_far.py and far_launch.py go to stderr and to <out>/far_maps.json (not covered by code_version).

  python3 -B far_launch.py [--role-models ...] [--observation local] <run_chen2d.py arguments> --map-set scaled:far1
  LAUNCHER=far_launch.py MAPSET=scaled:far1 bash runs/nim-one.sh ...
Any other --map-set passes through unchanged (a plain scaled:R run through this launcher equals run_chen2d.py).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def main():
    sys.path.insert(0, str(ROOT))
    peek = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    peek.add_argument("--map-set")
    peek.add_argument("--out")
    seen, _ = peek.parse_known_args(sys.argv[1:])
    import rooms_far

    rooms_far.install()
    if seen.map_set and rooms_far.NAME.fullmatch(seen.map_set):
        if seen.out:
            from storage import local_path
            folder = local_path(seen.out)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "far_maps.json").write_text(json.dumps(dict(map_set=seen.map_set, rooms_far_py_sha256=sha("rooms_far.py"),
                                                                  far_launch_py_sha256=sha("far_launch.py")), indent=2) + "\n")
        print(f"far_launch.py map_set={seen.map_set}; rooms_far.py sha256 {sha('rooms_far.py')}, far_launch.py sha256 "
              f"{sha('far_launch.py')} (not covered by code_version)", file=sys.stderr, flush=True)
    import mix_launch

    mix_launch.main()


if __name__ == "__main__":
    main()
