"""CHEN2D-27 opt-in launcher: admits the 4x3, 5x3 and 6x3 BoxNet2 boards to run_chen2d.py.

This file is NOT one of the hashed sources (storage.PROTOCOL_SOURCES / BOXNET2_SOURCES), so no code_version
changes. It patches the three size catalogs of board_sizes.py in memory, before any other project module is
imported, then calls run_chen2d.main() with the arguments it was given. Plain `python3 run_chen2d.py --sizes 4x3`
is still rejected. The recorded code_version and source_sha256 describe the unmodified hashed sources only: they
do NOT cover this launcher. Its sha256 is printed to stderr at each start, so the run log records it.

run_chen2d.py rejects gai/ models; the gai hooks that accept them are installed by obs_launch.py, which mix_launch.py
calls. So a gai/ --model chains, after the same patch, through mix_launch.py. Every other model (nim/, fake, the
default) calls run_chen2d.main() directly, as before. The chain is decided by the --model value and by whether the gai
hooks are already installed (then the direct call is used, so a chain is never entered twice). UGRP_INNER_LAUNCHER is
not read here: think_launch.py, contain_launch.py and runs/nim-*.sh use that name with other meanings.

Requires the fork start method (Python 3.12 default on Linux): pool workers must inherit the patched catalogs.
Usage: python3 -B big_boards_launch.py <run_chen2d.py arguments>
"""
import hashlib
import multiprocessing
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEW_SIZES = ("4x3", "5x3", "6x3")
GAI_INNER = "mix_launch.py"


def requested_model(argv):
    """The last --model value among run_chen2d's arguments, or None. Plain token reading: nothing is printed or raised."""
    model = None
    for index, arg in enumerate(argv):
        if arg == "--model" and index + 1 < len(argv):
            model = argv[index + 1]
        elif arg.startswith("--model="):
            model = arg.partition("=")[2]
    return model


def chain_through_mix(argv):
    """True when a gai/ model must be routed through mix_launch.py because its hooks are not installed yet."""
    model = requested_model(argv)
    if model is None or not model.startswith("gai/"):
        return False
    return not getattr(getattr(sys.modules.get("run_chen2d"), "model_arg", None), "_gai_models", False)


def main():
    sys.path.insert(0, str(ROOT))
    import board_sizes  # first project import: patched before run_chen2d and the others bind their names

    if board_sizes.SCALED_ONLY_SIZES != ("1x3", "2x3", "3x3") or any(s in board_sizes.MATCHED_SIZES for s in NEW_SIZES):
        raise SystemExit("board_sizes is not the unmodified catalog; refusing to patch it twice")
    board_sizes.SCALED_ONLY_SIZES = (*board_sizes.SCALED_ONLY_SIZES, *NEW_SIZES)
    board_sizes.ENROL_SIZES = (*board_sizes.LEGACY_SIZES, *board_sizes.SCALED_ONLY_SIZES)
    board_sizes.MATCHED_SIZES = (*board_sizes.LEGACY_SIZES, "2x8", "4x6", "6x6", "8x8", *board_sizes.SCALED_ONLY_SIZES)
    if multiprocessing.get_start_method() != "fork":
        raise SystemExit("big_boards_launch.py needs the fork start method so pool workers keep the patch")

    gai = chain_through_mix(sys.argv[1:])
    if gai:
        import mix_launch  # noqa: E402  (imported after the patch; mix_launch imports no project module before its main)
    else:
        import run_chen2d  # noqa: E402  (imported after the patch)

    digest = hashlib.sha256((ROOT / "big_boards_launch.py").read_bytes()).hexdigest()
    print(f"big_boards_launch.py sha256 {digest} (not covered by code_version); "
          f"sizes admitted: {', '.join(NEW_SIZES)}" + (f"; gai/ model chained through {GAI_INNER}" if gai else ""),
          file=sys.stderr, flush=True)
    if gai:
        mix_launch.main()  # reads sys.argv[1:] itself and ends in run_chen2d.main() with the gai hooks installed
        return
    sys.argv = [str(ROOT / "run_chen2d.py"), *sys.argv[1:]]
    run_chen2d.main()


if __name__ == "__main__":
    main()
