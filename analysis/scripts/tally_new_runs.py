#!/usr/bin/env python3
"""Read-only tally of newly completed runs for the UGRP final report.

Reads raw ugrp-b1h/runs/<folder>/episodes/*/episode.json (+ async_metrics.json).
Applies the same rules as paper-v3/build_v5_figdata.py:read_live_folder:
  - skip finished==False
  - exclude model-service / quota-cut failures from numerator and denominator
  - one episode per unique env_seed
Writes report/data/new_runs_tally.csv and prints a summary. Never writes under runs/.
"""
import csv
import json
import math
import statistics
import sys
from collections import Counter
import os
from pathlib import Path

RUNS = Path(os.environ.get("UGRP_RUNS", "runs"))  # raw 2D run records (not in this repository)
OUT = Path(__file__).resolve().parent.parent / "data_v5"

FOLDERS = [
    "me11-4x3-16k-CMAS", "me11-4x3-16k-GROUP", "me11-4x3-16k-OWN",
    "bd20k-super-5x3-CMAS", "bd20k-super-4x3-CMAS", "bd20k-superor-4x3-CMAS",
    "bd12k-ultra-4x3-GROUP", "bd12k-super-4x3-GROUP", "bd12k-super-4x3-OWN",
    "roi3v2-none-bolt-1x3-CMAS", "roi3v2-none-bolt-1x3-OWN", "roi3v2-none-bolt-1x3-HYBRID",
    "roi3v2-none-ultra-1x3-CMAS", "roi3v2-none-ultra-1x3-OWN", "roi3v2-none-ultra-1x3-HYBRID",
    "roi3v2-none-glm53-1x3-CMAS", "roi3v2-none-glm53-1x3-OWN", "roi3v2-none-glm53-1x3-HYBRID",
]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def med(xs):
    return statistics.median(xs) if xs else None


def tally(fn):
    d = RUNS / fn
    if not d.is_dir():
        return None
    by_seed, unfinished, infra, total_dirs = {}, 0, 0, 0
    for ep_dir in sorted((d / "episodes").iterdir()):
        if not ep_dir.is_dir():
            continue
        total_dirs += 1
        f = ep_dir / "episode.json"
        if not f.is_file():
            unfinished += 1
            continue
        try:
            ep = json.load(open(f))
        except Exception:
            unfinished += 1
            continue
        if ep.get("finished") is False:
            unfinished += 1
            continue
        sr = ep.get("stop_reason") or ep.get("status") or "unknown"
        if "model service" in sr.lower() or ("service" in sr.lower() and not ep.get("success")):
            infra += 1
            continue
        seed = ep.get("env_seed", ep_dir.name)
        if seed in by_seed:
            continue
        am_p = ep_dir / "async_metrics.json"
        am = json.load(open(am_p)) if am_p.is_file() else None
        bc, bl = ep.get("box_count"), ep.get("boxes_left")
        if am and am.get("delivery_ratio") is not None:
            dr = float(am["delivery_ratio"])
        elif bc and bl is not None:
            dr = (bc - bl) / bc
        else:
            dr = 1.0 if ep.get("success") else 0.0
        by_seed[seed] = dict(success=bool(ep.get("success")), sr=sr,
                             calls=int(ep.get("api_calls") or 0), dr=dr, am=am,
                             model=ep.get("model"), mot=ep.get("max_output_tokens"),
                             size=ep.get("size"), fw=ep.get("framework"),
                             trunc=int(ep.get("truncated_attempts") or 0),
                             reasoning=int(ep.get("reasoning_tokens") or 0),
                             completion=int(ep.get("completion_tokens") or 0))
    eps = list(by_seed.values())
    n = len(eps)
    k = sum(e["success"] for e in eps)
    lo, hi = wilson(k, n)
    mks = [e["am"]["makespan_s"] for e in eps if e["am"] and e["am"].get("makespan_s") is not None]
    sw = [e["am"]["hybrid_switch_t_s"] for e in eps if e["am"] and e["am"].get("hybrid_switch_t_s") is not None]
    doors = [e["am"].get("door_collision_skips", 0) for e in eps if e["am"]]
    run = json.load(open(d / "run.json")) if (d / "run.json").is_file() else {}
    m0 = eps[0] if eps else {}
    return dict(
        folder=fn, model=m0.get("model") or run.get("model"), size=m0.get("size"),
        framework=m0.get("fw"), max_output_tokens=m0.get("mot") or run.get("max_output_tokens"),
        reasoning_setting=run.get("reasoning_setting"),
        episode_dirs=total_dirs, unfinished=unfinished, infra_excluded=infra,
        n=n, successes=k, wilson_lo=round(lo, 3), wilson_hi=round(hi, 3),
        mean_dr=round(sum(e["dr"] for e in eps) / n, 4) if n else None,
        median_calls=med([e["calls"] for e in eps]),
        median_makespan_s=round(med(mks), 1) if mks else None,
        median_makespan_success_s=round(med([e["am"]["makespan_s"] for e in eps if e["success"] and e["am"] and e["am"].get("makespan_s") is not None]) or 0, 1) if mks else None,
        n_switched=len(sw), median_switch_s=round(med(sw), 1) if sw else None,
        door_skips_per_ep=round(sum(doors) / len(doors), 2) if doors else None,
        median_output_tokens=med([e["completion"] for e in eps]),
        median_reasoning_tokens=med([e["reasoning"] for e in eps]),
        stop_reasons="; ".join(f"{a}:{b}" for a, b in Counter(e["sr"] for e in eps).most_common()),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in (tally(f) for f in FOLDERS) if r]
    keys = list(rows[0].keys())
    with open(OUT / "new_runs_tally.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['folder']:34s} {r['successes']}/{r['n']} (dirs={r['episode_dirs']}, unfinished={r['unfinished']}, infra={r['infra_excluded']}) "
              f"DR={r['mean_dr']} calls={r['median_calls']} mks={r['median_makespan_s']} mks_succ={r['median_makespan_success_s']} sw={r['n_switched']}/{r['median_switch_s']} "
              f"doors={r['door_skips_per_ep']} out={r['median_output_tokens']} rsn={r['median_reasoning_tokens']} | {r['stop_reasons']}")
    missing = [f for f in FOLDERS if not (RUNS / f).is_dir()]
    if missing:
        print("missing folders:", missing, file=sys.stderr)


if __name__ == "__main__":
    main()
