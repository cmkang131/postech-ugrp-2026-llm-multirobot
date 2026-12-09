"""CHEN2D-29 opt-in launcher: run_chen2d.py with --role-models "leader=<provider id>,member=<provider id>" (BoxNet2, matched protocol).

Leader roles (CMAS writer, HMAS-2 central writer and its revision, GROUP / GROUP-HMAS2 team writers and their revisions) call
the leader model; member roles (OWN writers, HMAS-2 and GROUP-HMAS2 local checks) call the member model. member defaults to
--model, and --model defaults to the leader id. See role_models.py for the routing and the rate limiter placement.

Composes with obs_launch.py: this launcher removes --role-models, installs observation.py's patch through
obs_launch.main(), then installs role_models.py, so --observation {full, local, neighbor} works exactly as there. Not a hashed
source (storage.BOXNET2_SOURCES): code_version does not change and a plain run_chen2d.py is untouched. run.json and episode.json
keep --model as their "model"; <out>/role_models.json is the marker that says which models served which roles, and each saved call
record's "model" is the model that call actually went to. An --out folder holding another role-model setting (or none) is refused.

  python3 -B mix_launch.py --role-models leader=nim/a,member=gai/b [--observation local] <run_chen2d.py arguments>
  LAUNCHER=mix_launch.py UGRP_ROLE_MODELS=leader=nim/a,member=nim/b UGRP_NIM_RATE_DIR_LEADER=$PWD/.nim-rate-super \\
      bash runs/nim-one.sh ...   (env var = default for the flag; the last variable shares the live runs' slots for that model)

  python3 -B mix_launch.py --model or/<vendor>/<model>:free <run_chen2d.py arguments>
      OpenRouter ':free' route (or_route.py), loaded only for or/ ids. Exit 75 when an episode stopped at the daily free quota.
"""
import argparse
import json
import multiprocessing
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def split_args(argv):
    """(--role-models text or None, remaining argv, --model or None) without importing run_chen2d."""
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument("--role-models", default=os.environ.get("UGRP_ROLE_MODELS") or None)
    seen, rest = own.parse_known_args(argv)
    peek = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    peek.add_argument("--model")
    model, _ = peek.parse_known_args(rest)
    return seen.role_models, rest, model.model


def or_quota_markers(out):
    """The OpenRouter daily-quota markers that or_route.py left in the episodes of --out (one per cut episode)."""
    from storage import local_path
    return sorted(local_path(out).glob("episodes/*/or-quota-stop.json"))


def check_out(out, roles):
    """Refuse to mix role-model settings in one folder. Returns the marker path, or None when there is no --out."""
    if out is None:
        return None
    from storage import local_path
    import role_models
    folder = local_path(out)
    marker = folder / role_models.MARKER
    held = json.loads(marker.read_text()) if marker.is_file() else None
    has_results = (folder / "run.json").is_file() or (folder / "episodes").exists()
    now = None if roles is None else (roles.leader, roles.member)
    if held is not None and now != (held["leader"], held["member"]):
        raise SystemExit(f"--out {out} holds role models leader={held['leader']}, member={held['member']}; "
                         f"requested {now}. Use a new --out.")
    if held is None and has_results and roles is not None:
        raise SystemExit(f"--out {out} already holds results without role models; requested {now}. Use a new --out.")
    return marker


def main(after_install=None):
    sys.path.insert(0, str(ROOT))
    import obs_launch

    text, rest, base = split_args(sys.argv[1:])
    mode, _, env, protocol, out = obs_launch.split_args(rest)
    import role_models

    roles = None
    if text is not None:
        if protocol != "matched":
            raise SystemExit("--role-models requires --protocol matched (BoxNet2 defaults to it)")
        if base == "fake":
            raise SystemExit("--role-models needs real nim/ or gai/ models, not --model fake")
        if base is not None and not base.startswith(("nim/", "gai/")):
            raise SystemExit(f"--model {base} must be a nim/ or gai/ id when --role-models is given")
        try:
            roles = role_models.parse(text, base)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if base is None:  # --model defaults to the leader id
            base = roles.leader
            rest = [*rest, "--model", base]
        if multiprocessing.get_start_method() != "fork":
            raise SystemExit("mix_launch.py needs the fork start method so pool workers keep the patch")
    marker = check_out(out, roles)

    def hook():
        if roles is not None:
            role_models.install(roles)
            if marker is not None:
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps(role_models.marker_record(roles, base), indent=2) + "\n")
            print(f"mix_launch.py leader={roles.leader} member={roles.member}; role_models.py sha256 "
                  f"{role_models.sha('role_models.py')}, mix_launch.py sha256 {role_models.sha('mix_launch.py')} "
                  "(not covered by code_version)", file=sys.stderr, flush=True)
        if base is not None and base.startswith("or/"):
            # OpenRouter ':free' route (or_route.py). Only or/ ids load it; run_chen2d is imported here, after observation.install.
            import run_chen2d
            import or_route
            or_route.install(run_chen2d)
        if after_install is not None:
            after_install()

    or_run = base is not None and base.startswith("or/") and out is not None
    if or_run:
        for stale in or_quota_markers(out):  # markers from an earlier run into this --out do not count for this one
            stale.unlink()
    sys.argv = [sys.argv[0], *rest]
    obs_launch.main(after_install=hook)
    if or_run and or_quota_markers(out):
        # An episode was cut by the OpenRouter daily free quota. Exit 75 (EX_TEMPFAIL) so run1 does not record the combo as done.
        print(f"mix_launch.py: an episode stopped at the daily free quota ({', '.join(str(p) for p in or_quota_markers(out))}); "
              "exit 75", file=sys.stderr, flush=True)
        raise SystemExit(75)


if __name__ == "__main__":
    main()
