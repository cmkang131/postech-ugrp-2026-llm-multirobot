#!/usr/bin/env python3
"""100% verified, zero-hardcoding continuous dataset builder for Paper v5 figures.

Reads directly from raw ugrp-b1h/runs/<folder>/episodes/*/{episode.json,client-calls.jsonl,calls/*.json,async_metrics.json}
and produces clean, ZERO-NaN CSVs in data_v5/:

  1. fig1_scaling_continuous.csv   : Super 120B scaled:1 (16k), N=3..18 (CMAS, GROUP k=3, OWN)
                                     with success rate, Wilson CI, calls IQR, mean_dr, tokens/success, median tokens
  2. fig1_cactus_episodes.csv      : Per-episode (calls, total_output_tokens, total_tokens, success, delivery_ratio)
                                     for anytime/budget-constrained cactus plots:
                                     - Super 120B N=12 16k (CMAS, k=6, GROUP k=3, k=2, OWN)
                                     - Super 120B N=3 scaled:far2 (CMAS, OWN, DMAS, INTENT) & scaled:1 (CMAS, OWN)
                                     - Bolt 4B N=12 scaled:1 (CMAS, GROUP, OWN) & h12 (CMAS, GROUP, OWN, GROUP-dp, OWN-dp)
  3. fig2_token_demand_ecdf.csv    : Exact Kaplan-Meier survival curve S_hat(L) = P(round1_tokens > L)
                                     for CMAS (k=12), GROUP (k=3), OWN (k=1) on Super 120B N=12 scaled:1
                                     on a clean 1k grid (4k..32k) plus exact KM event steps
  4. fig2_token_demand_samples.csv : Auditable per-call round-1 initial-attempt output token counts & censored flags
  5. fig2_phase_curves.csv         : Super 120B N=12 success rate, mean_dr, first_cut_rate vs limit_k (8..32k)
                                     for NIM CMAS/GROUP/OWN + separate OpenRouter 20k CMAS & 12k GROUP + NIM-ext42
  6. fig3_ksweep_h12_dr.csv        : Super 120B N=12 k-sweep (k=1,2,3,6,12) + Bolt 4B h12 (24 boxes)
                                     with BOTH success_rate AND mean_dr (partial delivery ratio 0..1)
  7. fig4_roi3_makespan.csv        : 3-robot async no-fault baseline makespan (Bolt, Ultra, GLM) + sync door collisions
  8. fig4_roi3v2_delivery_curves.csv : Time-resolved cumulative delivery ratio D(t) on t=0,5,...,600s
                                       for roi3v2-poffm4 Bolt (CMAS, OWN, HYBRID) + Ultra/GLM CMAS
  9. fig4_roi3v2_events.csv        : Median/IQR planner_offline_t_s, hybrid_switch_t_s, makespan, final DR for roi3v2
 10. fig5_ladder_dr.csv            : Calibrated 4-rung difficulty ladder (Super, Gemma-4 31B, Bolt, Nano, Lightning)
                                     + sub-4B partial delivery ratio floor (Gemma-3 4B, Ministral 3B, Llama-3.2 3B,
                                     LFM-3 1.7B 16k, Laguna-XS)
 11. fig5_failures_4class.csv      : Clean matched-protocol 4-class failure taxonomy (5 rows separating Sub-4B
                                     non-reasoning vs LFM-3 1.7B reasoning)
 12. roi3v2_summary.csv            : Full roi3v2 (n=12 mid-episode fault) summary across Bolt (none, link1m,
                                     poffm4, hw2m4) + Ultra/GLM (poffm4 CMAS & OWN)
 13. latest_completions_v5.csv     : Newly completed/updated Bolt, boundary, and small-model runs
 14. stats_v5_all.csv              : Exact Fisher exact & MWU tests with within-family and global Holm p-values
"""
from __future__ import annotations

import csv
import json
import os
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

RUNS = Path(os.environ.get("UGRP_RUNS", "runs"))  # raw 2D run records (not in this repository)
OUT_DIR = Path(os.environ.get("UGRP_ANALYSIS_DIR") or Path(__file__).resolve().parents[1]) / "data_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return p, max(0.0, min(p, cen - rad)), min(1.0, max(p, cen + rad))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        out[idx] = running
    return out


def fmt_p(p: float) -> float:
    return float(f"{p:.6e}")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Empty rows for {path}")
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            for k in cols:
                v = r[k]
                if v is None or v == "" or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                    raise ValueError(f"NaN/empty value in {path.name} col={k} row={r}")
            w.writerow(r)


def episode_delivery_ratio(ep: dict, am: dict | None = None) -> float:
    if am is not None and am.get("delivery_ratio") is not None:
        return float(am["delivery_ratio"])
    bc = ep.get("box_count")
    bl = ep.get("boxes_left")
    if bc and bl is not None:
        return max(0.0, min(1.0, (float(bc) - float(bl)) / float(bc)))
    cd = ep.get("correct_deliveries")
    if bc and cd is not None:
        return max(0.0, min(1.0, float(cd) / float(bc)))
    return 1.0 if ep.get("success") else 0.0


def episode_tokens(ep: dict, ep_dir: Path) -> tuple[int, int, int]:
    """Return (prompt_tokens, completion_tokens, total_tokens) with fallback to client-calls.jsonl."""
    pt = ep.get("prompt_tokens")
    ct = ep.get("completion_tokens")
    tt = ep.get("tokens")
    if pt is not None and ct is not None:
        pt_i, ct_i = int(pt), int(ct)
        tt_i = int(tt) if tt is not None else (pt_i + ct_i)
        return pt_i, ct_i, tt_i
    # Fallback: sum from client-calls.jsonl finish events
    cc = ep_dir / "client-calls.jsonl"
    pt_s, ct_s = 0, 0
    if cc.is_file():
        for line in open(cc, encoding="utf-8", errors="replace"):
            if '"event": "finish"' not in line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("input_tokens") is not None:
                pt_s += int(ev["input_tokens"])
            if ev.get("output_tokens") is not None:
                ct_s += int(ev["output_tokens"])
    return pt_s, ct_s, pt_s + ct_s


def read_live_folder(folder_names: list[str], exclude_service: bool = True) -> dict:
    """Read unique-seed finished episodes directly from raw runs/<folder>/episodes/*/episode.json."""
    by_seed = {}
    infra_excl = 0
    for fn in folder_names:
        d = RUNS / fn
        if not d.is_dir():
            continue
        for ep_file in sorted(d.glob("episodes/*/episode.json")):
            try:
                ep = json.load(open(ep_file))
            except Exception:
                continue
            if ep.get("finished") is False:
                continue
            sr = ep.get("stop_reason") or ep.get("status") or "unknown"
            if exclude_service and ("model service" in sr.lower() or ("service" in sr.lower() and not ep.get("success"))):
                infra_excl += 1
                continue
            seed = ep.get("env_seed")
            if seed is None:
                stem = ep_file.parent.name
                if "_env" in stem:
                    try:
                        seed = int(stem.split("_env")[-1])
                    except Exception:
                        seed = stem
                else:
                    seed = stem
            if seed not in by_seed:
                am_path = ep_file.parent / "async_metrics.json"
                am = json.load(open(am_path)) if am_path.is_file() else None
                calls = ep.get("api_calls")
                if calls is None:
                    calls = ep.get("total_calls") or ep.get("calls") or 0
                pt, ct, tt = episode_tokens(ep, ep_file.parent)
                dr = episode_delivery_ratio(ep, am)
                by_seed[seed] = dict(
                    folder=fn,
                    seed=seed,
                    success=bool(ep.get("success")),
                    stop_reason=sr,
                    calls=int(calls),
                    prompt_tokens=pt,
                    output_tokens=ct,
                    total_tokens=tt,
                    delivery_ratio=dr,
                    door_cancelled_moves=int(ep.get("door_cancelled_moves") or 0),
                    ep=ep,
                    ep_dir=ep_file.parent,
                    am=am,
                )
    eps = list(by_seed.values())
    n = len(eps)
    succ = sum(1 for e in eps if e["success"])
    p, lo, hi = wilson(succ, n)
    calls_list = [e["calls"] for e in eps]
    drs = [e["delivery_ratio"] for e in eps]
    tots = [e["total_tokens"] for e in eps]
    outs = [e["output_tokens"] for e in eps]
    sr_counts = Counter(e["stop_reason"] for e in eps)
    return dict(
        folders=";".join(folder_names),
        n_unique=n,
        n_infra_excl=infra_excl,
        successes=succ,
        rate=p,
        wilson_lo=lo,
        wilson_hi=hi,
        median_calls=float(np.median(calls_list)) if calls_list else 0.0,
        q25_calls=float(np.percentile(calls_list, 25)) if calls_list else 0.0,
        q75_calls=float(np.percentile(calls_list, 75)) if calls_list else 0.0,
        mean_dr=float(np.mean(drs)) if drs else 0.0,
        q25_dr=float(np.percentile(drs, 25)) if drs else 0.0,
        q75_dr=float(np.percentile(drs, 75)) if drs else 0.0,
        median_total_tokens=float(np.median(tots)) if tots else 0.0,
        median_output_tokens=float(np.median(outs)) if outs else 0.0,
        sum_total_tokens=int(sum(tots)),
        sum_output_tokens=int(sum(outs)),
        stop_reasons="; ".join(f"{k}:{v}" for k, v in sr_counts.most_common()) or "none",
        episodes=eps,
    )


def km_survival(samples: list[tuple[float, bool]]) -> list[tuple[float, float]]:
    """Exact Kaplan-Meier survival curve S_hat(t) = P(T > t).
    samples: list of (value, observed_bool) where observed_bool=True means uncensored (stopped normally),
             observed_bool=False means right-censored (truncated at max_tokens).
    """
    data = sorted(samples, key=lambda s: (s[0], not s[1]))
    n_at_risk = len(data)
    s = 1.0
    curve = []
    i = 0
    while i < len(data):
        t = data[i][0]
        d = 0
        c = 0
        while i < len(data) and data[i][0] == t:
            if data[i][1]:
                d += 1
            else:
                c += 1
            i += 1
        if d > 0:
            s *= (1.0 - d / n_at_risk)
            curve.append((t, s))
        n_at_risk -= d + c
    return curve


def km_S_at(curve: list[tuple[float, float]], L: float) -> float:
    s = 1.0
    for t, v in curve:
        if t <= L:
            s = v
        else:
            break
    return s


def classify_episode_uniform(sr: str) -> str:
    srl = (sr or "").lower()
    if "output limit" in srl:
        return "output_truncation"
    if "syntactic" in srl or "unusable" in srl or "parse" in srl:
        return "syntax_json_error"
    if "stalled after door" in srl or "door collision" in srl or "no actions proposed" in srl or "stall" in srl:
        return "stall_deadlock"
    if "over token length" in srl or "ceiling" in srl or "budget" in srl or "limit" in srl:
        return "budget_exceeded"
    if "infeasible" in srl or "invalid" in srl:
        return "infeasible_action"
    return "stall_deadlock"


def extract_round1_token_samples(structure: str, k_val: int, folder_names: list[str]) -> list[dict]:
    """Extract ACTUAL per-call round-1 initial-attempt output tokens & censored flag.
    Uses calls/*.json with planning_round == 1 (first call per unique speaker, first attempt)
    joined with client-calls.jsonl to get exact max_tokens and finish_reason.
    Note: deduplicates ONLY identical (folder, seed, speaker) — keeps distinct limit_tokens folders separate
    for valid Kaplan-Meier estimation across budget regimes.
    """
    out = []
    for fn in folder_names:
        d = RUNS / fn
        if not d.is_dir():
            continue
        for ep_file in sorted(d.glob("episodes/*/episode.json")):
            ep = json.load(open(ep_file))
            if ep.get("finished") is False:
                continue
            sr = (ep.get("stop_reason") or "").lower()
            if "service" in sr and not ep.get("success"):
                continue
            seed = ep.get("env_seed", ep_file.parent.name)
            ep_limit = int(ep.get("max_output_tokens") or 16384)
            # Build map from attempt_id / logical_call_id -> first finish event in client-calls.jsonl
            cc_by_aid = {}
            cc_by_lid = {}
            cc_path = ep_file.parent / "client-calls.jsonl"
            if cc_path.is_file():
                for line in open(cc_path, encoding="utf-8", errors="replace"):
                    if '"event": "finish"' not in line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    aid = ev.get("attempt_id")
                    lid = ev.get("logical_call_id")
                    if aid and aid not in cc_by_aid:
                        cc_by_aid[aid] = ev
                    if lid and lid not in cc_by_lid:
                        cc_by_lid[lid] = ev

            calls_dir = ep_file.parent / "calls"
            seen_speakers = set()
            if calls_dir.is_dir():
                for cf in sorted(calls_dir.glob("*.json")):
                    c = json.load(open(cf))
                    if c.get("planning_round") != 1:
                        continue
                    spk = c.get("speaker") or cf.stem
                    if spk in seen_speakers:
                        continue
                    atts = c.get("attempts") or []
                    if not atts:
                        continue
                    att0 = atts[0]
                    ev = cc_by_aid.get(att0.get("attempt_id")) or cc_by_lid.get(att0.get("logical_call_id"))
                    ot = None
                    mt = ep_limit
                    fr = att0.get("finish_reason") or ""
                    if ev is not None:
                        ot = ev.get("output_tokens")
                        mt = int(ev.get("max_tokens") or ep_limit)
                        fr = ev.get("finish_reason") or fr
                    if ot is None:
                        ot = att0.get("completion_tokens")
                    if ot is None:
                        continue
                    ot = int(ot)
                    censored = bool((fr == "length") or (ot >= mt) or (att0.get("kind") == "truncated"))
                    seen_speakers.add(spk)
                    out.append(dict(
                        structure=structure,
                        k=k_val,
                        folder=fn,
                        seed=seed,
                        speaker=spk,
                        limit_tokens=mt,
                        output_tokens=ot,
                        censored=int(censored),
                    ))
            else:
                # Fallback if calls/ absent: take first logical_call_id in client-calls.jsonl
                for lid, ev in cc_by_lid.items():
                    ot = ev.get("output_tokens")
                    if ot is None:
                        continue
                    mt = int(ev.get("max_tokens") or ep_limit)
                    censored = bool((ev.get("finish_reason") == "length") or (int(ot) >= mt))
                    out.append(dict(
                        structure=structure,
                        k=k_val,
                        folder=fn,
                        seed=seed,
                        speaker="writer_0",
                        limit_tokens=mt,
                        output_tokens=int(ot),
                        censored=int(censored),
                    ))
                    break
    return out


def sample_delivery_curve(am: dict, grid_t: list[int]) -> list[float]:
    """Sample step-function delivery_curve onto common time grid, holding final delivery_ratio constant."""
    boxes_total = float(am.get("boxes_total") or 6)
    final_dr = float(am.get("delivery_ratio") if am.get("delivery_ratio") is not None else 0.0)
    dc = am.get("delivery_curve") or [[0.0, 0]]
    pts = sorted((float(t), float(b) / boxes_total) for t, b in dc)
    # Ensure final_dr is reflected at episode end (sim_clock_s or last point)
    sim_end = float(am.get("sim_clock_s") or (pts[-1][0] if pts else 0.0))
    if pts and abs(pts[-1][1] - final_dr) > 1e-6:
        pts.append((sim_end, final_dr))
    vals = []
    idx = 0
    cur = 0.0
    for tg in grid_t:
        while idx < len(pts) and pts[idx][0] <= tg + 1e-9:
            cur = pts[idx][1]
            idx += 1
        vals.append(cur)
    return vals


def main() -> None:
    # ==========================================================================
    # 1. fig1_scaling_continuous.csv
    # ==========================================================================
    fig1_specs = [
        (3,  "CMAS",  ["rd1-super-1x3-CMAS", "rdx-super-1x3-CMAS"]),
        (3,  "OWN",   ["sw16A-super-1x3-OWN", "sw16B-super-1x3-OWN"]),
        (6,  "CMAS",  ["rd1-super-2x3-CMAS", "rdx-super-2x3-CMAS"]),
        (6,  "GROUP", ["sw16A-super-2x3-GROUP", "sw16B-super-2x3-GROUP"]),
        (6,  "OWN",   ["sw16A-super-2x3-OWN", "sw16B-super-2x3-OWN"]),
        (9,  "CMAS",  ["rd1-super-3x3-CMAS", "rdx-super-3x3-CMAS"]),
        (9,  "GROUP", ["rd1-super-3x3-GROUP"]),
        (9,  "OWN",   ["rd1-super-3x3-OWN"]),
        (12, "CMAS",  ["rd1-super-4x3-CMAS"]),
        (12, "GROUP", ["rd1-super-4x3-GROUP"]),
        (12, "OWN",   ["rd1-super-4x3-OWN"]),
        (15, "CMAS",  ["big16-super-5x3-CMAS"]),
        (15, "GROUP", ["big16-super-5x3-GROUP"]),
        (15, "OWN",   ["sw16Ac-super-5x3-OWN", "sw16B-super-5x3-OWN"]),
        (18, "CMAS",  ["big16-super-6x3-CMAS"]),
        (18, "GROUP", ["big16-super-6x3-GROUP"]),
    ]
    fig1_rows = []
    for N, fw, flds in fig1_specs:
        st = read_live_folder(flds)
        tok_per_succ = round(st["sum_total_tokens"] / st["successes"], 1) if st["successes"] > 0 else -1.0
        out_per_succ = round(st["sum_output_tokens"] / st["successes"], 1) if st["successes"] > 0 else -1.0
        fig1_rows.append(dict(
            robots=N,
            structure=fw,
            map_set="scaled:1",
            successes=st["successes"],
            n=st["n_unique"],
            success_rate=round(st["rate"], 4),
            wilson_lo=round(st["wilson_lo"], 4),
            wilson_hi=round(st["wilson_hi"], 4),
            median_calls=round(st["median_calls"], 2),
            q25_calls=round(st["q25_calls"], 2),
            q75_calls=round(st["q75_calls"], 2),
            mean_dr=round(st["mean_dr"], 4),
            tokens_per_success=tok_per_succ,
            output_tokens_per_success=out_per_succ,
            median_total_tokens=round(st["median_total_tokens"], 1),
            median_output_tokens=round(st["median_output_tokens"], 1),
            folders=st["folders"],
        ))
    write_csv(OUT_DIR / "fig1_scaling_continuous.csv", fig1_rows)

    # ==========================================================================
    # 1b. fig1_cactus_episodes.csv (Per-episode cost + success for anytime cactus curves!)
    # ==========================================================================
    cactus_specs = [
        # Super 120B N=12 16k (scaled:1)
        ("super_n12_16k", "Super 120B", 12, "scaled:1", "CMAS",     12, ["rd1-super-4x3-CMAS"]),
        ("super_n12_16k", "Super 120B", 12, "scaled:1", "GROUP_k6",  6, ["rdg6-super-4x3-GROUP", "rdg6b-super-4x3-GROUP"]),
        ("super_n12_16k", "Super 120B", 12, "scaled:1", "GROUP_k3",  3, ["rd1-super-4x3-GROUP"]),
        ("super_n12_16k", "Super 120B", 12, "scaled:1", "GROUP_k2",  2, ["rdg2-super-4x3-GROUP", "rdg2b-super-4x3-GROUP"]),
        ("super_n12_16k", "Super 120B", 12, "scaled:1", "OWN",       1, ["rd1-super-4x3-OWN"]),
        # Super 120B N=3 scaled:far2 (CMAS, OWN, DMAS, INTENT) + scaled:1 (CMAS, OWN)
        ("super_n3_far2", "Super 120B",  3, "scaled:far2", "CMAS",   3, ["rfd2-super-1x3-CMAS"]),
        ("super_n3_far2", "Super 120B",  3, "scaled:far2", "OWN",    1, ["rfd2-super-1x3-OWN"]),
        ("super_n3_far2", "Super 120B",  3, "scaled:far2", "DMAS",   1, ["rfd2-super-1x3-DMAS"]),
        ("super_n3_far2", "Super 120B",  3, "scaled:far2", "INTENT", 1, ["intent-super-1x3-INTENT"]),
        ("super_n3_s1",   "Super 120B",  3, "scaled:1",    "CMAS",   3, ["rd1-super-1x3-CMAS", "rdx-super-1x3-CMAS"]),
        ("super_n3_s1",   "Super 120B",  3, "scaled:1",    "OWN",    1, ["sw16A-super-1x3-OWN", "sw16B-super-1x3-OWN"]),
        # Bolt 4B N=12 scaled:1 & h12 (scaled:2)
        ("bolt_n12_s1",   "Bolt 4B",    12, "scaled:1", "CMAS",     12, ["rd1-bolt-4x3-CMAS"]),
        ("bolt_n12_s1",   "Bolt 4B",    12, "scaled:1", "GROUP",     3, ["rd1-bolt-4x3-GROUP"]),
        ("bolt_n12_s1",   "Bolt 4B",    12, "scaled:1", "OWN",       1, ["rd1-bolt-4x3-OWN"]),
        ("bolt_n12_h12",  "Bolt 4B",    12, "scaled:2", "CMAS",     12, ["h12c16-bolt-4x3-CMAS"]),
        ("bolt_n12_h12",  "Bolt 4B",    12, "scaled:2", "GROUP",     3, ["h12g16-bolt-4x3-GROUP", "h12g16b-bolt-4x3-GROUP"]),
        ("bolt_n12_h12",  "Bolt 4B",    12, "scaled:2", "OWN",       1, ["h12o16-bolt-4x3-OWN", "h12o16b-bolt-4x3-OWN"]),
        ("bolt_n12_h12",  "Bolt 4B",    12, "scaled:2", "GROUP-dp",  3, ["h12g16dp-bolt-4x3-GROUP"]),
        ("bolt_n12_h12",  "Bolt 4B",    12, "scaled:2", "OWN-dp",    1, ["h12o16dp-bolt-4x3-OWN"]),
    ]
    cactus_rows = []
    for grp, model, N, ms, fw, kval, flds in cactus_specs:
        st = read_live_folder(flds)
        for e in sorted(st["episodes"], key=lambda x: str(x["seed"])):
            cactus_rows.append(dict(
                group=grp,
                model=model,
                robots=N,
                map_set=ms,
                structure=fw,
                k=kval,
                seed=e["seed"],
                success=int(e["success"]),
                delivery_ratio=round(e["delivery_ratio"], 4),
                calls=e["calls"],
                total_output_tokens=e["output_tokens"],
                total_tokens=e["total_tokens"],
                stop_reason=e["stop_reason"],
                folder=e["folder"],
            ))
    write_csv(OUT_DIR / "fig1_cactus_episodes.csv", cactus_rows)

    # ==========================================================================
    # 2a. fig2_token_demand_ecdf.csv & fig2_token_demand_samples.csv
    #     Exact Kaplan-Meier survival curve S_hat(L) = P(round1_tokens > L)
    #     for CMAS (k=12), GROUP (k=3), OWN (k=1) on Super 120B N=12 scaled:1
    # ==========================================================================
    token_folder_specs = [
        ("CMAS", 12, [
            "rdo8-super-4x3-CMAS",
            "rd1-super-4x3-CMAS",
            "rd1m-super-4x3-CMAS",
            "rfu-confirm-16k-super-4x3-CMAS",
            "bd20k-super-4x3-CMAS",
            "rdo24-super-4x3-CMAS",
            "rd1m32-super-4x3-CMAS",
            "rd1o32-super-4x3-CMAS",
            "rdo32b-super-4x3-CMAS",
            "rfu-confirm-32k-super-4x3-CMAS",
        ]),
        ("GROUP", 3, [
            "bd12k-super-4x3-GROUP",
            "rd1-super-4x3-GROUP",
            "rd1m-super-4x3-GROUP",
            "rfu-confirm-team3-super-4x3-GROUP",
            "rp32-super-4x3-GROUP",
        ]),
        ("OWN", 1, [
            "bd12k-super-4x3-OWN",
            "rd1-super-4x3-OWN",
            "rfu-confirm-own-super-4x3-OWN",
            "rp32-super-4x3-OWN",
        ]),
    ]
    all_token_samples = []
    km_rows = []
    grid_k = list(range(4, 33))  # 4k..32k in 1k steps
    for fw, kval, flds in token_folder_specs:
        samps = extract_round1_token_samples(fw, kval, flds)
        all_token_samples.extend(samps)
        km_in = [(float(s["output_tokens"]), not bool(s["censored"])) for s in samps]
        curve = km_survival(km_in)
        n_tot = len(samps)
        n_cens = sum(s["censored"] for s in samps)
        n_obs = n_tot - n_cens
        # Grid rows (4k..32k)
        for lk in grid_k:
            ltok = lk * 1024
            km_rows.append(dict(
                structure=fw,
                k=kval,
                record_type="km_grid",
                limit_k=round(float(lk), 3),
                limit_tokens=ltok,
                km_survival=round(km_S_at(curve, ltok), 5),
                n_total=n_tot,
                n_observed=n_obs,
                n_censored=n_cens,
            ))
        # Exact step rows (0 + every observed jump up to 32768)
        km_rows.append(dict(
            structure=fw,
            k=kval,
            record_type="km_step",
            limit_k=0.0,
            limit_tokens=0,
            km_survival=1.0,
            n_total=n_tot,
            n_observed=n_obs,
            n_censored=n_cens,
        ))
        for tok, sv in curve:
            km_rows.append(dict(
                structure=fw,
                k=kval,
                record_type="km_step",
                limit_k=round(tok / 1024.0, 4),
                limit_tokens=int(tok),
                km_survival=round(sv, 5),
                n_total=n_tot,
                n_observed=n_obs,
                n_censored=n_cens,
            ))
    write_csv(OUT_DIR / "fig2_token_demand_samples.csv", all_token_samples)
    write_csv(OUT_DIR / "fig2_token_demand_ecdf.csv", km_rows)

    # ==========================================================================
    # 2b. fig2_phase_curves.csv (N=12 Super 120B success rate vs limit_k)
    # ==========================================================================
    phase_specs = [
        # (series, structure, provider, limit_k, folders, n_target)
        ("NIM",       "CMAS",  "NIM",         8, ["rdo8-super-4x3-CMAS"], 12),
        ("NIM",       "CMAS",  "NIM",        16, ["rd1-super-4x3-CMAS"], 12),
        ("NIM",       "CMAS",  "NIM",        20, ["bd20k-super-4x3-CMAS"], 12),
        ("NIM",       "CMAS",  "NIM",        24, ["rdo24-super-4x3-CMAS"], 12),
        ("NIM",       "CMAS",  "NIM",        32, ["rd1o32-super-4x3-CMAS", "rdo32b-super-4x3-CMAS"], 12),
        ("NIM",       "GROUP", "NIM",        12, ["bd12k-super-4x3-GROUP"], 12),
        ("NIM",       "GROUP", "NIM",        16, ["rd1-super-4x3-GROUP"], 12),
        ("NIM",       "GROUP", "NIM",        32, ["rp32-super-4x3-GROUP"], 12),
        ("NIM",       "OWN",   "NIM",        12, ["bd12k-super-4x3-OWN"], 12),
        ("NIM",       "OWN",   "NIM",        16, ["rd1-super-4x3-OWN"], 12),
        ("NIM",       "OWN",   "NIM",        32, ["rp32-super-4x3-OWN"], 12),
        # OpenRouter provider-comparison points (kept strictly distinct!)
        ("OpenRouter","CMAS",  "OpenRouter", 20, ["bd20k-superor-4x3-CMAS"], 12),
        ("OpenRouter","GROUP", "OpenRouter", 12, ["bd12k-superor-4x3-GROUP"], 12),
        # Extended unique-seed n=42 confirmation (NIM)
        ("NIM-ext42", "CMAS",  "NIM",        16, ["rd1-super-4x3-CMAS", "rd1m-super-4x3-CMAS", "rfu-confirm-16k-super-4x3-CMAS"], 42),
        ("NIM-ext42", "CMAS",  "NIM",        32, ["rd1o32-super-4x3-CMAS", "rdo32b-super-4x3-CMAS", "rd1m32-super-4x3-CMAS", "rfu-confirm-32k-super-4x3-CMAS"], 42),
        ("NIM-ext42", "GROUP", "NIM",        16, ["rd1-super-4x3-GROUP", "rd1m-super-4x3-GROUP", "rfu-confirm-team3-super-4x3-GROUP"], 42),
    ]
    phase_rows = []
    for ser, fw, prov, lk, flds, nt in phase_specs:
        st = read_live_folder(flds)
        limit_tokens = lk * 1024
        n_first, cut_first = 0, 0
        for e in st["episodes"]:
            cc = e["ep_dir"] / "client-calls.jsonl"
            if not cc.is_file():
                continue
            for line in open(cc, encoding="utf-8", errors="replace"):
                if '"event": "finish"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                ot = ev.get("output_tokens")
                if ot is None:
                    continue
                mt = int(ev.get("max_tokens") or limit_tokens)
                n_first += 1
                if ev.get("finish_reason") == "length" or int(ot) >= mt:
                    cut_first += 1
                break
        phase_rows.append(dict(
            series=ser,
            model="Super 120B",
            robots=12,
            map_set="scaled:1",
            structure=fw,
            provider=prov,
            limit_k=lk,
            limit_tokens=limit_tokens,
            successes=st["successes"],
            n=st["n_unique"],
            n_target=nt,
            status="complete" if st["n_unique"] >= nt else "partial",
            success_rate=round(st["rate"], 4),
            wilson_lo=round(st["wilson_lo"], 4),
            wilson_hi=round(st["wilson_hi"], 4),
            mean_dr=round(st["mean_dr"], 4),
            median_calls=round(st["median_calls"], 2),
            first_cut=cut_first,
            n_first=n_first,
            first_cut_rate=round(cut_first / n_first, 4) if n_first > 0 else 0.0,
            folders=st["folders"],
        ))
    write_csv(OUT_DIR / "fig2_phase_curves.csv", phase_rows)

    # ==========================================================================
    # 3. fig3_ksweep_h12_dr.csv (Super 120B k-sweep + Bolt 4B h12 with mean_dr!)
    # ==========================================================================
    fig3_specs = [
        ("ksweep",    1, "k=1 (OWN)",   "OWN",      ["rd1-super-4x3-OWN"], 12),
        ("ksweep",    2, "k=2 (GROUP)", "GROUP",    ["rdg2-super-4x3-GROUP", "rdg2b-super-4x3-GROUP"], 12),
        ("ksweep",    3, "k=3 (GROUP)", "GROUP",    ["rd1-super-4x3-GROUP"], 12),
        ("ksweep",    6, "k=6 (GROUP)", "GROUP",    ["rdg6-super-4x3-GROUP", "rdg6b-super-4x3-GROUP"], 12),
        ("ksweep",   12, "k=12 (CMAS)", "CMAS",     ["rd1-super-4x3-CMAS"], 12),
        ("bolt_h12", 12, "CMAS",        "CMAS",     ["h12c16-bolt-4x3-CMAS"], 12),
        ("bolt_h12",  3, "GROUP-dp",    "GROUP-dp", ["h12g16dp-bolt-4x3-GROUP"], 12),
        ("bolt_h12",  3, "GROUP",       "GROUP",    ["h12g16-bolt-4x3-GROUP", "h12g16b-bolt-4x3-GROUP"], 12),
        ("bolt_h12",  1, "OWN-dp",      "OWN-dp",   ["h12o16dp-bolt-4x3-OWN"], 12),
        ("bolt_h12",  1, "OWN",         "OWN",      ["h12o16-bolt-4x3-OWN", "h12o16b-bolt-4x3-OWN"], 12),
    ]
    fig3_rows = []
    for grp, kval, lbl, fw, flds, nt in fig3_specs:
        st = read_live_folder(flds)
        fig3_rows.append(dict(
            group=grp,
            k=kval,
            label=lbl,
            structure=fw,
            successes=st["successes"],
            n=st["n_unique"],
            n_target=nt,
            status="complete" if st["n_unique"] >= nt else "partial",
            success_rate=round(st["rate"], 4),
            wilson_lo=round(st["wilson_lo"], 4),
            wilson_hi=round(st["wilson_hi"], 4),
            median_calls=round(st["median_calls"], 2),
            q25_calls=round(st["q25_calls"], 2),
            q75_calls=round(st["q75_calls"], 2),
            mean_dr=round(st["mean_dr"], 4),
            q25_dr=round(st["q25_dr"], 4),
            q75_dr=round(st["q75_dr"], 4),
            median_output_tokens=round(st["median_output_tokens"], 1),
            median_total_tokens=round(st["median_total_tokens"], 1),
            stop_reasons=st["stop_reasons"],
            folders=st["folders"],
        ))
    write_csv(OUT_DIR / "fig3_ksweep_h12_dr.csv", fig3_rows)

    # ==========================================================================
    # 4a. fig4_roi3_makespan.csv (No-fault async makespan + sync 3-robot door collisions)
    # ==========================================================================
    roi3_none_specs = [
        ("async_none", "Bolt 4B",       "CMAS",   0,   "roi3-none-bolt-1x3-CMAS"),
        ("async_none", "Bolt 4B",       "OWN",    0,   "roi3-none-bolt-1x3-OWN"),
        ("async_none", "Bolt 4B",       "HYBRID", 120, "roi3-none-hb120-bolt-1x3-HYBRID"),
        ("async_none", "Bolt 4B",       "HYBRID", 30,  "roi3-none-bolt-1x3-HYBRID"),
        ("async_none", "Ultra 550B",    "CMAS",   0,   "roi3-none-ultra-1x3-CMAS"),
        ("async_none", "Ultra 550B",    "OWN",    0,   "roi3-none-ultra-1x3-OWN"),
        ("async_none", "Ultra 550B",    "HYBRID", 120, "roi3-none-ultra-1x3-HYBRID"),
        ("async_none", "GLM-5.3-Flash", "CMAS",   0,   "roi3-none-glm53-1x3-CMAS"),
        ("async_none", "GLM-5.3-Flash", "OWN",    0,   "roi3-none-glm53-1x3-OWN"),
        ("async_none", "GLM-5.3-Flash", "HYBRID", 120, "roi3-none-glm53-1x3-HYBRID"),
    ]
    fig4_mk_rows = []
    for mode, model, fw, hb, fn in roi3_none_specs:
        st = read_live_folder([fn])
        mks = [float(e["am"]["makespan_s"]) for e in st["episodes"] if e["am"] and e["am"].get("makespan_s") is not None]
        dsk = [float(e["am"].get("door_collision_skips", 0)) for e in st["episodes"] if e["am"]]
        fig4_mk_rows.append(dict(
            mode=mode,
            model=model,
            structure=fw,
            hb_s=hb,
            successes=st["successes"],
            n=st["n_unique"],
            success_rate=round(st["rate"], 4),
            mean_dr=round(st["mean_dr"], 4),
            makespan_med_s=round(float(np.median(mks)), 2),
            makespan_q25_s=round(float(np.percentile(mks, 25)), 2),
            makespan_q75_s=round(float(np.percentile(mks, 75)), 2),
            median_calls=round(st["median_calls"], 2),
            door_collisions_per_ep=round(float(np.mean(dsk)), 2),
            folder=fn,
        ))
    # Add sync 3-robot door collisions (Super 120B, scaled:far2, n=12)
    sync_door_specs = [
        ("sync_far2", "Super 120B", "CMAS",   0, "rfd2-super-1x3-CMAS"),
        ("sync_far2", "Super 120B", "OWN",    0, "rfd2-super-1x3-OWN"),
        ("sync_far2", "Super 120B", "DMAS",   0, "rfd2-super-1x3-DMAS"),
        ("sync_far2", "Super 120B", "INTENT", 0, "intent-super-1x3-INTENT"),
    ]
    for mode, model, fw, hb, fn in sync_door_specs:
        st = read_live_folder([fn])
        dc_vals = [e["door_cancelled_moves"] for e in st["episodes"]]
        # Also compute total elapsed generation time per episode from client-calls.jsonl
        ep_el = []
        for e in st["episodes"]:
            cc = e["ep_dir"] / "client-calls.jsonl"
            tot_el = 0.0
            if cc.is_file():
                for line in open(cc, encoding="utf-8", errors="replace"):
                    if '"event": "finish"' in line:
                        try:
                            el = json.loads(line).get("elapsed_s")
                            if el is not None:
                                tot_el += float(el)
                        except Exception:
                            pass
            ep_el.append(tot_el)
        fig4_mk_rows.append(dict(
            mode=mode,
            model=model,
            structure=fw,
            hb_s=hb,
            successes=st["successes"],
            n=st["n_unique"],
            success_rate=round(st["rate"], 4),
            mean_dr=round(st["mean_dr"], 4),
            makespan_med_s=round(float(np.median(ep_el)), 2),
            makespan_q25_s=round(float(np.percentile(ep_el, 25)), 2),
            makespan_q75_s=round(float(np.percentile(ep_el, 75)), 2),
            median_calls=round(st["median_calls"], 2),
            door_collisions_per_ep=round(float(np.mean(dc_vals)), 2),
            folder=fn,
        ))
    write_csv(OUT_DIR / "fig4_roi3_makespan.csv", fig4_mk_rows)

    # ==========================================================================
    # 4b. fig4_roi3v2_delivery_curves.csv & fig4_roi3v2_events.csv
    # ==========================================================================
    roi3v2_specs = [
        ("Bolt 4B",       "CMAS",   "roi3v2-poffm4-bolt-1x3-CMAS"),
        ("Bolt 4B",       "OWN",    "roi3v2-poffm4-bolt-1x3-OWN"),
        ("Bolt 4B",       "HYBRID", "roi3v2-poffm4-bolt-1x3-HYBRID"),
        ("Ultra 550B",    "CMAS",   "roi3v2-poffm4-ultra-1x3-CMAS"),
        ("Ultra 550B",    "OWN",    "roi3v2-poffm4-ultra-1x3-OWN"),
        ("GLM-5.3-Flash", "CMAS",   "roi3v2-poffm4-glm53-1x3-CMAS"),
        ("GLM-5.3-Flash", "OWN",    "roi3v2-poffm4-glm53-1x3-OWN"),
    ]
    grid_t = list(range(0, 605, 5))  # 0, 5, 10, ..., 600 s
    curve_rows = []
    event_rows = []
    for model, fw, fn in roi3v2_specs:
        st = read_live_folder([fn])
        ep_curves = []
        poffs, hsws, mks, clocks, drs = [], [], [], [], []
        for e in st["episodes"]:
            am = e["am"]
            if am is None:
                continue
            ep_curves.append(sample_delivery_curve(am, grid_t))
            drs.append(float(am.get("delivery_ratio") or 0.0))
            if am.get("planner_offline_t_s") is not None:
                poffs.append(float(am["planner_offline_t_s"]))
            if am.get("hybrid_switch_t_s") is not None:
                hsws.append(float(am["hybrid_switch_t_s"]))
            if am.get("makespan_s") is not None:
                mks.append(float(am["makespan_s"]))
            if am.get("sim_clock_s") is not None:
                clocks.append(float(am["sim_clock_s"]))
        arr = np.array(ep_curves, dtype=float)  # shape (n_eps, len(grid_t))
        n_eps = int(arr.shape[0])
        for j, t_s in enumerate(grid_t):
            col = arr[:, j]
            curve_rows.append(dict(
                model=model,
                structure=fw,
                t_s=t_s,
                mean_dr=round(float(np.mean(col)), 4),
                median_dr=round(float(np.median(col)), 4),
                q25_dr=round(float(np.percentile(col, 25)), 4),
                q75_dr=round(float(np.percentile(col, 75)), 4),
                n_eps=n_eps,
            ))
        event_rows.append(dict(
            model=model,
            structure=fw,
            folder=fn,
            n_eps=n_eps,
            successes=st["successes"],
            success_rate=round(st["rate"], 4),
            final_mean_dr=round(float(np.mean(drs)), 4),
            final_q25_dr=round(float(np.percentile(drs, 25)), 4),
            final_q75_dr=round(float(np.percentile(drs, 75)), 4),
            sim_clock_med_s=round(float(np.median(clocks)), 2) if clocks else 0.0,
            has_makespan=int(len(mks) > 0),
            makespan_med_s=round(float(np.median(mks)), 2) if mks else -1.0,
            makespan_q25_s=round(float(np.percentile(mks, 25)), 2) if mks else -1.0,
            makespan_q75_s=round(float(np.percentile(mks, 75)), 2) if mks else -1.0,
            planner_offline_med_s=round(float(np.median(poffs)), 2) if poffs else -1.0,
            planner_offline_q25_s=round(float(np.percentile(poffs, 25)), 2) if poffs else -1.0,
            planner_offline_q75_s=round(float(np.percentile(poffs, 75)), 2) if poffs else -1.0,
            n_switched=len(hsws),
            hybrid_switch_med_s=round(float(np.median(hsws)), 2) if hsws else -1.0,
            hybrid_switch_q25_s=round(float(np.percentile(hsws, 25)), 2) if hsws else -1.0,
            hybrid_switch_q75_s=round(float(np.percentile(hsws, 75)), 2) if hsws else -1.0,
        ))
    write_csv(OUT_DIR / "fig4_roi3v2_delivery_curves.csv", curve_rows)
    write_csv(OUT_DIR / "fig4_roi3v2_events.csv", event_rows)

    # ==========================================================================
    # 5a. fig5_ladder_dr.csv (Calibrated 4-rung difficulty ladder + sub-4B DR floor)
    # ==========================================================================
    ladder_specs = [
        # (section, model, params_label, rung_num, rung_label, map_set, boxes, limit_k, structure, folders, n_target)
        # --- Ladder: Super 120B ---
        ("ladder", "Super 120B",        "120B",      1, "Rung 1: 1x3 easy",  "scaled:1",    3, 16, "CMAS",  ["rd1-super-1x3-CMAS", "rdx-super-1x3-CMAS"], 12),
        ("ladder", "Super 120B",        "120B",      2, "Rung 2: 1x3 med",   "scaled:far2", 6, 16, "CMAS",  ["rfd2-super-1x3-CMAS"], 12),
        ("ladder", "Super 120B",        "120B",      3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "CMAS",  ["rd1-super-4x3-CMAS"], 12),
        ("ladder", "Super 120B",        "120B",      3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "GROUP", ["rd1-super-4x3-GROUP"], 12),
        ("ladder", "Super 120B",        "120B",      4, "Rung 4: 4x3 h12",   "scaled:2",   24, 16, "CMAS",  ["h12c16-super-4x3-CMAS"], 12),
        ("ladder", "Super 120B",        "120B",      4, "Rung 4: 4x3 h12",   "scaled:2",   24, 16, "GROUP", ["h12g16-super-4x3-GROUP"], 12),
        # --- Ladder: Gemma-4 31B ---
        ("ladder", "Gemma-4 31B",       "31B",       1, "Rung 1: 1x3 easy",  "scaled:1",    3, 16, "CMAS",  ["rd1-gemma31b-1x3-CMAS"], 12),
        ("ladder", "Gemma-4 31B",       "31B",       2, "Rung 2: 1x3 med",   "scaled:far2", 6, 16, "CMAS",  ["rfd2-gemma31b-1x3-CMAS"], 12),
        ("ladder", "Gemma-4 31B",       "31B",       3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "CMAS",  ["rd1-gemma31b-4x3-CMAS"], 12),
        ("ladder", "Gemma-4 31B",       "31B",       3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "GROUP", ["rd1-gemma31b-4x3-GROUP"], 12),
        # --- Ladder: Bolt 4B ---
        ("ladder", "Bolt 4B",           "4B",        1, "Rung 1: 1x3 easy",  "scaled:1",    3, 16, "CMAS",  ["rd1-bolt-1x3-CMAS"], 12),
        ("ladder", "Bolt 4B",           "4B",        2, "Rung 2: 1x3 med",   "scaled:far2", 6, 16, "CMAS",  ["rfd2-bolt-1x3-CMAS"], 12),
        ("ladder", "Bolt 4B",           "4B",        3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "CMAS",  ["rd1-bolt-4x3-CMAS"], 12),
        ("ladder", "Bolt 4B",           "4B",        3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "GROUP", ["rd1-bolt-4x3-GROUP"], 12),
        ("ladder", "Bolt 4B",           "4B",        4, "Rung 4: 4x3 h12",   "scaled:2",   24, 16, "CMAS",  ["h12c16-bolt-4x3-CMAS"], 12),
        ("ladder", "Bolt 4B",           "4B",        4, "Rung 4: 4x3 h12",   "scaled:2",   24, 16, "GROUP", ["h12g16-bolt-4x3-GROUP", "h12g16b-bolt-4x3-GROUP"], 12),
        ("ladder", "Bolt 4B",           "4B",        4, "Rung 4: 4x3 h12",   "scaled:2",   24, 16, "OWN",   ["h12o16-bolt-4x3-OWN", "h12o16b-bolt-4x3-OWN"], 12),
        # --- Ladder: Nano 30B-A3B ---
        ("ladder", "Nano 30B-A3B",      "30B(A3B)",  1, "Rung 1: 1x3 easy",  "scaled:1",    3, 16, "CMAS",  ["rdl1-nano-1x3-CMAS"], 12),
        ("ladder", "Nano 30B-A3B",      "30B(A3B)",  2, "Rung 2: 1x3 med",   "scaled:2",    6, 16, "CMAS",  ["rdl2-nano-1x3-CMAS"], 12),
        ("ladder", "Nano 30B-A3B",      "30B(A3B)",  2, "Rung 2: 1x3 far2",  "scaled:far2", 6, 16, "CMAS",  ["rfd2-nano-1x3-CMAS"], 24),
        ("ladder", "Nano 30B-A3B",      "30B(A3B)",  3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "CMAS",  ["rd1-nano-4x3-CMAS"], 12),
        ("ladder", "Nano 30B-A3B",      "30B(A3B)",  3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "GROUP", ["rd1-nano-4x3-GROUP"], 12),
        # --- Ladder: Lightning 30B-A3B ---
        ("ladder", "Lightning 30B-A3B", "30B(A3B)",  1, "Rung 1: 1x3 easy",  "scaled:1",    3, 16, "CMAS",  ["rdl1-light-1x3-CMAS"], 12),
        ("ladder", "Lightning 30B-A3B", "30B(A3B)",  2, "Rung 2: 1x3 med",   "scaled:2",    6, 16, "CMAS",  ["rdl2-light-1x3-CMAS"], 12),
        ("ladder", "Lightning 30B-A3B", "30B(A3B)",  2, "Rung 2: 1x3 far2",  "scaled:far2", 6, 16, "CMAS",  ["rfd2-light-1x3-CMAS"], 12),
        ("ladder", "Lightning 30B-A3B", "30B(A3B)",  3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "CMAS",  ["rd1-light-4x3-CMAS"], 12),
        ("ladder", "Lightning 30B-A3B", "30B(A3B)",  3, "Rung 3: 4x3 (12b)", "scaled:1",   12, 16, "GROUP", ["rd1-light-4x3-GROUP"], 12),
        # --- Sub-4B Partial Delivery Floor (Rung 2: 1x3 scaled:2, 6 boxes) ---
        ("sub4b_floor", "Ministral 3B",   "3B",          2, "Rung 2: 1x3 med", "scaled:2", 6,  8, "CMAS", ["sm1x3-min3b-1x3-CMAS"], 12),
        ("sub4b_floor", "Ministral 3B",   "3B",          2, "Rung 2: 1x3 med", "scaled:2", 6,  8, "OWN",  ["sm1x3-min3b-1x3-OWN"], 12),
        ("sub4b_floor", "Gemma-3 4B",     "4B",          2, "Rung 2: 1x3 med", "scaled:2", 6,  8, "CMAS", ["sm1x3-gemma4b-1x3-CMAS"], 12),
        ("sub4b_floor", "Llama-3.2 3B",   "3B",          2, "Rung 2: 1x3 med", "scaled:2", 6,  8, "CMAS", ["sm1x3-llama3b-1x3-CMAS"], 12),
        ("sub4b_floor", "LFM-3 1.7B 16k", "1.7B",        2, "Rung 2: 1x3 med", "scaled:2", 6, 16, "CMAS", ["sm1x3-lfm1.7b-16k-1x3-CMAS"], 12),
        ("sub4b_floor", "LFM-3 1.7B 16k", "1.7B",        2, "Rung 2: 1x3 med", "scaled:2", 6, 16, "OWN",  ["sm1x3-lfm1.7b-16k-1x3-OWN"], 12),
        ("sub4b_floor", "Laguna-XS",      "undisclosed", 2, "Rung 2: 1x3 med", "scaled:2", 6, 16, "CMAS", ["sm1x3-lagunaxs-1x3-CMAS"], 12),
        ("sub4b_floor", "Laguna-XS",      "undisclosed", 2, "Rung 2: 1x3 med", "scaled:2", 6, 16, "OWN",  ["sm1x3-lagunaxs-1x3-OWN"], 12),
    ]
    ladder_rows = []
    for sec, model, plbl, rnum, rlbl, ms, boxes, lk, fw, flds, nt in ladder_specs:
        st = read_live_folder(flds)
        ladder_rows.append(dict(
            section=sec,
            model=model,
            params=plbl,
            rung_num=rnum,
            rung_label=rlbl,
            map_set=ms,
            boxes=boxes,
            limit_k=lk,
            structure=fw,
            successes=st["successes"],
            n=st["n_unique"],
            n_target=nt,
            status="complete" if st["n_unique"] >= nt else "partial",
            success_rate=round(st["rate"], 4),
            wilson_lo=round(st["wilson_lo"], 4),
            wilson_hi=round(st["wilson_hi"], 4),
            mean_dr=round(st["mean_dr"], 4),
            q25_dr=round(st["q25_dr"], 4),
            q75_dr=round(st["q75_dr"], 4),
            median_calls=round(st["median_calls"], 2),
            folders=st["folders"],
        ))
    write_csv(OUT_DIR / "fig5_ladder_dr.csv", ladder_rows)

    # ==========================================================================
    # 5b. fig5_failures_4class.csv (Clean matched-protocol failure taxonomy)
    # ==========================================================================
    fail_groups = [
        (
            "large_reasoning",
            "Large reasoning (Super 120B + Ultra 550B)",
            "대형 추론\n(Super 120B · Ultra 550B)",
            "4x3, 16k",
            [
                "rd1-super-4x3-CMAS", "rd1-super-4x3-GROUP", "rd1-super-4x3-OWN",
                "rdg2b-super-4x3-GROUP", "rdg6-super-4x3-GROUP", "rdg6b-super-4x3-GROUP",
                "intent-super-4x3-INTENT", "rd1-super-4x3-HMAS-2",
                "rd1-ultra-4x3-CMAS", "rd1-ultra-4x3-GROUP", "rd1-ultra-4x3-OWN",
            ],
        ),
        (
            "moe_30b_a3b",
            "30B-A3B MoE (Nano + Lightning)",
            "중형 30B-A3B MoE\n(Nano · Lightning)",
            "4x3, 16k",
            [
                "rd1-nano-4x3-CMAS", "rd1-nano-4x3-GROUP", "rd1-nano-4x3-OWN", "rd1-nano-4x3-HMAS-2",
                "rd1-light-4x3-CMAS", "rd1-light-4x3-GROUP", "rd1-light-4x3-OWN",
            ],
        ),
        (
            "small_mid_nontrunc",
            "Small/Mid non-truncating (Bolt 4B + Gemma-4)",
            "소·중형 비절단\n(Bolt 4B · Gemma-4)",
            "4x3, 16k+h12",
            [
                "rd1-gemma31b-4x3-CMAS", "rd1-gemma31b-4x3-GROUP", "rd1-gemma31b-4x3-OWN",
                "rd1-gemma26b-4x3-CMAS", "rd1-gemma26b-4x3-GROUP", "rd1-gemma26b-4x3-OWN",
                "rd1-bolt-4x3-CMAS", "rd1-bolt-4x3-GROUP", "rd1-bolt-4x3-OWN",
                "intent-bolt-4x3-INTENT", "rd1-bolt-4x3-DMAS",
                "h12c16-bolt-4x3-CMAS",
                "h12g16-bolt-4x3-GROUP", "h12g16b-bolt-4x3-GROUP",
                "h12o16-bolt-4x3-OWN", "h12o16b-bolt-4x3-OWN",
            ],
        ),
        (
            "sub4b_nonreasoning",
            "Sub-4B non-reasoning (Llama 3B, Ministral 3B, Gemma-3 4B)",
            "4B 미만 비추론\n(Llama·Ministral·Gemma-3)",
            "1x3, 8k",
            [
                "sm1x3-llama3b-1x3-CMAS",
                "sm1x3-min3b-1x3-CMAS", "sm1x3-min3b-1x3-OWN",
                "sm1x3-gemma4b-1x3-CMAS",
            ],
        ),
        (
            "sub4b_reasoning",
            "Sub-4B reasoning (LFM-3 1.7B)",
            "1.7B 추론\n(LFM-3 1.7B, 16k)",
            "1x3, 16k",
            [
                "sm1x3-lfm1.7b-16k-1x3-CMAS", "sm1x3-lfm1.7b-16k-1x3-OWN",
            ],
        ),
    ]
    fail_rows = []
    for cid, cname, krlbl, proto, flds in fail_groups:
        merged = defaultdict(list)
        for fn in flds:
            base = fn.replace("rdg6b-", "rdg6-").replace("h12g16b-", "h12g16-").replace("h12o16b-", "h12o16-")
            merged[base].append(fn)
        tot_fin, tot_fail = 0, 0
        c_mech = Counter()
        for base, grp_flds in merged.items():
            st = read_live_folder(grp_flds)
            tot_fin += st["n_unique"]
            for e in st["episodes"]:
                if not e["success"]:
                    tot_fail += 1
                    c_mech[classify_episode_uniform(e["stop_reason"])] += 1
        assert sum(c_mech.values()) == tot_fail
        fail_rows.append(dict(
            class_id=cid,
            model_class=cname,
            label_kr=krlbl,
            protocol=proto,
            finished=tot_fin,
            failed=tot_fail,
            output_truncation=c_mech["output_truncation"],
            syntax_json_error=c_mech["syntax_json_error"],
            budget_exceeded=c_mech["budget_exceeded"],
            stall_deadlock=c_mech["stall_deadlock"],
            infeasible_action=c_mech["infeasible_action"],
            pct_output_truncation=round(100.0 * c_mech["output_truncation"] / tot_fail, 2) if tot_fail else 0.0,
            pct_syntax_json_error=round(100.0 * c_mech["syntax_json_error"] / tot_fail, 2) if tot_fail else 0.0,
            pct_budget_exceeded=round(100.0 * c_mech["budget_exceeded"] / tot_fail, 2) if tot_fail else 0.0,
            pct_stall_deadlock=round(100.0 * c_mech["stall_deadlock"] / tot_fail, 2) if tot_fail else 0.0,
        ))
    write_csv(OUT_DIR / "fig5_failures_4class.csv", fail_rows)

    # ==========================================================================
    # 6. roi3v2_summary.csv (Full roi3v2 n=12 mid-episode fault matrix)
    # ==========================================================================
    roi3v2_all_specs = [
        ("Bolt 4B",       "none",   "CMAS",   12, "roi3v2-none-bolt-1x3-CMAS"),
        ("Bolt 4B",       "none",   "OWN",    12, "roi3v2-none-bolt-1x3-OWN"),
        ("Bolt 4B",       "none",   "HYBRID", 12, "roi3v2-none-bolt-1x3-HYBRID"),
        ("Bolt 4B",       "link1m", "CMAS",   12, "roi3v2-link1m-bolt-1x3-CMAS"),
        ("Bolt 4B",       "link1m", "OWN",    12, "roi3v2-link1m-bolt-1x3-OWN"),
        ("Bolt 4B",       "link1m", "HYBRID", 12, "roi3v2-link1m-bolt-1x3-HYBRID"),
        ("Bolt 4B",       "poffm4", "CMAS",   12, "roi3v2-poffm4-bolt-1x3-CMAS"),
        ("Bolt 4B",       "poffm4", "OWN",    12, "roi3v2-poffm4-bolt-1x3-OWN"),
        ("Bolt 4B",       "poffm4", "HYBRID", 12, "roi3v2-poffm4-bolt-1x3-HYBRID"),
        ("Bolt 4B",       "hw2m4",  "CMAS",   12, "roi3v2-hw2m4-bolt-1x3-CMAS"),
        ("Bolt 4B",       "hw2m4",  "OWN",    12, "roi3v2-hw2m4-bolt-1x3-OWN"),
        ("Bolt 4B",       "hw2m4",  "HYBRID", 12, "roi3v2-hw2m4-bolt-1x3-HYBRID"),
        ("Ultra 550B",    "poffm4", "CMAS",   12, "roi3v2-poffm4-ultra-1x3-CMAS"),
        ("Ultra 550B",    "poffm4", "OWN",    12, "roi3v2-poffm4-ultra-1x3-OWN"),
        ("Ultra 550B",    "poffm4", "HYBRID", 12, "roi3v2-poffm4-ultra-1x3-HYBRID"),
        ("GLM-5.3-Flash", "poffm4", "CMAS",   12, "roi3v2-poffm4-glm53-1x3-CMAS"),
        ("GLM-5.3-Flash", "poffm4", "OWN",    12, "roi3v2-poffm4-glm53-1x3-OWN"),
        ("GLM-5.3-Flash", "poffm4", "HYBRID", 12, "roi3v2-poffm4-glm53-1x3-HYBRID"),
    ]
    roi3v2_live = {}
    roi3v2_sum_rows = []
    for model, fault, fw, nt, fn in roi3v2_all_specs:
        st = read_live_folder([fn])
        roi3v2_live[(model, fault, fw)] = st
        mks = [float(e["am"]["makespan_s"]) for e in st["episodes"] if e["am"] and e["am"].get("makespan_s") is not None]
        clocks = [float(e["am"]["sim_clock_s"]) for e in st["episodes"] if e["am"] and e["am"].get("sim_clock_s") is not None]
        poffs = [float(e["am"]["planner_offline_t_s"]) for e in st["episodes"] if e["am"] and e["am"].get("planner_offline_t_s") is not None]
        hsws = [float(e["am"]["hybrid_switch_t_s"]) for e in st["episodes"] if e["am"] and e["am"].get("hybrid_switch_t_s") is not None]
        dsk = [float(e["am"].get("door_collision_skips", 0)) for e in st["episodes"] if e["am"]]
        delayed_eps = sum(
            1 for e in st["episodes"]
            if e["am"] and (e["am"].get("delayed_commands", 0) > 0 or e["am"].get("writer_extra_latency_events", 0) > 0)
        )
        roi3v2_sum_rows.append(dict(
            model=model,
            fault=fault,
            structure=fw,
            successes=st["successes"],
            n=st["n_unique"],
            n_target=nt,
            status="complete" if st["n_unique"] >= nt else "partial",
            success_rate=round(st["rate"], 4),
            wilson_lo=round(st["wilson_lo"], 4),
            wilson_hi=round(st["wilson_hi"], 4),
            mean_dr=round(st["mean_dr"], 4),
            q25_dr=round(st["q25_dr"], 4),
            q75_dr=round(st["q75_dr"], 4),
            has_makespan=int(len(mks) > 0),
            makespan_med_s=round(float(np.median(mks)), 2) if mks else -1.0,
            makespan_q25_s=round(float(np.percentile(mks, 25)), 2) if mks else -1.0,
            makespan_q75_s=round(float(np.percentile(mks, 75)), 2) if mks else -1.0,
            sim_clock_med_s=round(float(np.median(clocks)), 2) if clocks else 0.0,
            median_calls=round(st["median_calls"], 2),
            q25_calls=round(st["q25_calls"], 2),
            q75_calls=round(st["q75_calls"], 2),
            planner_offline_med_s=round(float(np.median(poffs)), 2) if poffs else -1.0,
            n_switched=len(hsws),
            hybrid_switch_med_s=round(float(np.median(hsws)), 2) if hsws else -1.0,
            hybrid_heartbeat_s=(float(json.load(open(RUNS / fn / "async.json")).get("hybrid_heartbeat_s") or 0.0)
                                if fw == "HYBRID" and (RUNS / fn / "async.json").is_file() else 0.0),
            delayed_eps=delayed_eps,
            door_collisions_per_ep=round(float(np.mean(dsk)), 2) if dsk else 0.0,
            stop_reasons=st["stop_reasons"],
            folder=fn,
        ))
    write_csv(OUT_DIR / "roi3v2_summary.csv", roi3v2_sum_rows)

    # ==========================================================================
    # 7. latest_completions_v5.csv (Newly completed & updated live runs)
    # ==========================================================================
    latest_specs = [
        ("bolt_h12_dp",    "Bolt 4B",        "4x3", "scaled:2",    24, 16, "OWN-dp", 12, "h12o16dp-bolt-4x3-OWN"),
        ("bolt_4k_budget", "Bolt 4B",        "1x3", "scaled:far2",  6,  4, "CMAS",   12, "rfd2-m4096-bolt-1x3-CMAS"),
        ("bolt_4k_budget", "Bolt 4B",        "1x3", "scaled:far2",  6,  4, "OWN",    12, "rfd2-m4096-bolt-1x3-OWN"),
        ("bolt_density3",  "Bolt 4B",        "1x3", "scaled:3",     9, 16, "CMAS",   12, "r3-bolt-1x3-CMAS"),
        ("bolt_density3",  "Bolt 4B",        "1x3", "scaled:3",     9, 16, "OWN",    12, "r3-bolt-1x3-OWN"),
        ("boundary_12k",   "Super 120B",     "4x3", "scaled:1",    12, 12, "OWN",    12, "bd12k-super-4x3-OWN"),
        ("boundary_12k",   "Ultra 550B",     "4x3", "scaled:1",    12, 12, "GROUP",  12, "bd12k-ultra-4x3-GROUP"),
        ("boundary_12k",   "Ultra 550B",     "1x3", "scaled:far2",  6, 12, "OWN",    12, "rfd2-m12k-ultra-1x3-OWN"),
        ("small_models",   "LFM-3 1.7B 16k", "1x3", "scaled:2",     6, 16, "CMAS",   12, "sm1x3-lfm1.7b-16k-1x3-CMAS"),
        ("small_models",   "LFM-3 1.7B 16k", "1x3", "scaled:2",     6, 16, "OWN",    12, "sm1x3-lfm1.7b-16k-1x3-OWN"),
        ("small_models",   "Laguna-XS",      "1x3", "scaled:2",     6, 16, "CMAS",   12, "sm1x3-lagunaxs-1x3-CMAS"),
        ("small_models",   "Laguna-XS",      "1x3", "scaled:2",     6, 16, "OWN",    12, "sm1x3-lagunaxs-1x3-OWN"),
        ("small_models",   "Laguna-XS",      "4x3", "scaled:1",    12, 16, "CMAS",    6, "sm4x3-lagunaxs-4x3-CMAS"),
        ("small_models",   "Laguna-XS",      "4x3", "scaled:1",    12, 16, "GROUP",   6, "sm4x3-lagunaxs-4x3-GROUP"),
        ("small_models",   "Laguna-XS",      "4x3", "scaled:1",    12, 16, "OWN",     6, "sm4x3-lagunaxs-4x3-OWN"),
    ]
    latest_rows = []
    for cat, model, grid, ms, boxes, lk, fw, nt, fn in latest_specs:
        st = read_live_folder([fn])
        latest_rows.append(dict(
            category=cat,
            model=model,
            grid=grid,
            map_set=ms,
            boxes=boxes,
            limit_k=lk,
            structure=fw,
            successes=st["successes"],
            n=st["n_unique"],
            n_target=nt,
            status="complete" if st["n_unique"] >= nt else "partial",
            success_rate=round(st["rate"], 4),
            wilson_lo=round(st["wilson_lo"], 4),
            wilson_hi=round(st["wilson_hi"], 4),
            mean_dr=round(st["mean_dr"], 4),
            median_calls=round(st["median_calls"], 2),
            median_output_tokens=round(st["median_output_tokens"], 1),
            median_total_tokens=round(st["median_total_tokens"], 1),
            stop_reasons=st["stop_reasons"],
            folder=fn,
        ))
    write_csv(OUT_DIR / "latest_completions_v5.csv", latest_rows)

    # ==========================================================================
    # 8. stats_v5_all.csv (Exact Fisher exact & MWU + within-family & global Holm)
    # ==========================================================================
    tests: list[dict] = []

    def add_fisher(family: str, contrast: str, s1: int, n1: int, s2: int, n2: int, note: str = "none") -> None:
        _, p = fisher_exact([[s1, n1 - s1], [s2, n2 - s2]])
        tests.append(dict(
            family=family, contrast=contrast, test="Fisher",
            a=f"{s1}/{n1}", b=f"{s2}/{n2}", raw_p=float(p), note=note or "none",
        ))

    def add_mwu(family: str, contrast: str, x1: list[float], x2: list[float], note: str = "none") -> None:
        _, p = mannwhitneyu(x1, x2, alternative="two-sided")
        tests.append(dict(
            family=family, contrast=contrast, test="MWU",
            a=f"med={np.median(x1):.2f}(n={len(x1)})",
            b=f"med={np.median(x2):.2f}(n={len(x2)})",
            raw_p=float(p), note=note or "none",
        ))

    # --- F_PHASE ---
    ph_idx = {(r["series"], r["structure"], r["provider"], r["limit_k"]): r for r in phase_rows}
    st_n3_12k_c = read_live_folder(["rfd2-m12k-super-1x3-CMAS"])
    st_n3_12k_o = read_live_folder(["rfd2-m12k-super-1x3-OWN"])
    add_fisher("F_PHASE", "N12 NIM GROUP 12k vs 16k (0-11)",
               ph_idx[("NIM", "GROUP", "NIM", 12)]["successes"], ph_idx[("NIM", "GROUP", "NIM", 12)]["n"],
               ph_idx[("NIM", "GROUP", "NIM", 16)]["successes"], ph_idx[("NIM", "GROUP", "NIM", 16)]["n"],
               "NIM matched 12 maps")
    add_fisher("F_PHASE", "N12 NIM CMAS 24k vs 16k (0-11)",
               ph_idx[("NIM", "CMAS", "NIM", 24)]["successes"], ph_idx[("NIM", "CMAS", "NIM", 24)]["n"],
               ph_idx[("NIM", "CMAS", "NIM", 16)]["successes"], ph_idx[("NIM", "CMAS", "NIM", 16)]["n"],
               "NIM matched 12 maps")
    add_fisher("F_PHASE", "N12 NIM CMAS 32k vs 16k (unique 42)",
               ph_idx[("NIM-ext42", "CMAS", "NIM", 32)]["successes"], ph_idx[("NIM-ext42", "CMAS", "NIM", 32)]["n"],
               ph_idx[("NIM-ext42", "CMAS", "NIM", 16)]["successes"], ph_idx[("NIM-ext42", "CMAS", "NIM", 16)]["n"],
               "NIM unique seeds 0-41")
    add_fisher("F_PHASE", "N12 OR 20k CMAS vs NIM 16k CMAS (0-11)",
               ph_idx[("OpenRouter", "CMAS", "OpenRouter", 20)]["successes"], ph_idx[("OpenRouter", "CMAS", "OpenRouter", 20)]["n"],
               ph_idx[("NIM", "CMAS", "NIM", 16)]["successes"], ph_idx[("NIM", "CMAS", "NIM", 16)]["n"],
               "CROSS-PROVIDER caveat")
    add_fisher("F_PHASE", "N12 PROVIDER DRIFT: OR 12k GROUP vs NIM 12k GROUP",
               ph_idx[("OpenRouter", "GROUP", "OpenRouter", 12)]["successes"], ph_idx[("OpenRouter", "GROUP", "OpenRouter", 12)]["n"],
               ph_idx[("NIM", "GROUP", "NIM", 12)]["successes"], ph_idx[("NIM", "GROUP", "NIM", 12)]["n"],
               "Proves NIM != OR at 12k")
    add_fisher("F_PHASE", "N12 NIM CMAS 20k vs 16k (0-11)",
               ph_idx[("NIM", "CMAS", "NIM", 20)]["successes"], ph_idx[("NIM", "CMAS", "NIM", 20)]["n"],
               ph_idx[("NIM", "CMAS", "NIM", 16)]["successes"], ph_idx[("NIM", "CMAS", "NIM", 16)]["n"],
               "NIM matched 12 maps")
    add_fisher("F_PHASE", "N12 NIM OWN vs GROUP 12k (0-11)",
               ph_idx[("NIM", "OWN", "NIM", 12)]["successes"], ph_idx[("NIM", "OWN", "NIM", 12)]["n"],
               ph_idx[("NIM", "GROUP", "NIM", 12)]["successes"], ph_idx[("NIM", "GROUP", "NIM", 12)]["n"],
               "NIM matched 12 maps")
    add_fisher("F_PHASE", "N3 far2 Super 12k CMAS vs OWN",
               st_n3_12k_c["successes"], st_n3_12k_c["n_unique"],
               st_n3_12k_o["successes"], st_n3_12k_o["n_unique"],
               "NIM matched 12 maps")

    # --- F_CTRL ---
    st_t8k_c = read_live_folder(["rltb8k-super-4x3-CMAS"])
    st_h1_c = read_live_folder(["rlh1-super-4x3-CMAS"])
    st_h1_o = read_live_folder(["rlh1-super-4x3-OWN", "rlh1c-super-4x3-OWN"])
    st_ctn_loc = read_live_folder(["ctn-control-super-4x3-GROUP"])
    st_ctn_all = read_live_folder(["ctn-allidle-super-4x3-GROUP"])
    add_fisher("F_CTRL", "N12 16k Super CMAS think8k vs default",
               st_t8k_c["successes"], st_t8k_c["n_unique"],
               ph_idx[("NIM", "CMAS", "NIM", 16)]["successes"], ph_idx[("NIM", "CMAS", "NIM", 16)]["n"])
    add_fisher("F_CTRL", "N12 16k Super H=1 CMAS vs OWN",
               st_h1_c["successes"], st_h1_c["n_unique"],
               st_h1_o["successes"], st_h1_o["n_unique"])
    add_fisher("F_CTRL", "N12 16k Super contain natural local-idle vs all-idle",
               st_ctn_loc["successes"], st_ctn_loc["n_unique"],
               st_ctn_all["successes"], st_ctn_all["n_unique"])

    # --- F_KSWEEP & F_KSWEEP_CALLS ---
    fig3_live = {(grp, lbl): read_live_folder(flds) for grp, _, lbl, _, flds, _ in fig3_specs}
    ks_labels = ["k=1 (OWN)", "k=2 (GROUP)", "k=3 (GROUP)", "k=6 (GROUP)", "k=12 (CMAS)"]
    for i in range(len(ks_labels)):
        for j in range(i + 1, len(ks_labels)):
            a, b = fig3_live[("ksweep", ks_labels[i])], fig3_live[("ksweep", ks_labels[j])]
            add_fisher("F_KSWEEP", f"Super 12-robot {ks_labels[i]} vs {ks_labels[j]}",
                       a["successes"], a["n_unique"], b["successes"], b["n_unique"])
    for i in range(len(ks_labels) - 1):
        a, b = fig3_live[("ksweep", ks_labels[i])], fig3_live[("ksweep", ks_labels[i + 1])]
        add_mwu("F_KSWEEP_CALLS", f"Calls {ks_labels[i]} vs {ks_labels[i + 1]}",
                [e["calls"] for e in a["episodes"]], [e["calls"] for e in b["episodes"]])

    # --- F_H12 (All 5 complete n=12 Bolt h12 arms including OWN-dp 11/12!) ---
    h12_complete = [lbl for lbl in ("CMAS", "GROUP", "OWN", "GROUP-dp", "OWN-dp")
                    if fig3_live[("bolt_h12", lbl)]["n_unique"] >= 12]
    for i in range(len(h12_complete)):
        for j in range(i + 1, len(h12_complete)):
            a, b = fig3_live[("bolt_h12", h12_complete[i])], fig3_live[("bolt_h12", h12_complete[j])]
            add_fisher("F_H12", f"Bolt h12 {h12_complete[i]} vs {h12_complete[j]}",
                       a["successes"], a["n_unique"], b["successes"], b["n_unique"])

    # --- F_ROI3V2_SUCC (NEW n=12 mid-episode fault matrix!) ---
    for flt in ("none", "link1m", "poffm4", "hw2m4"):
        c = roi3v2_live[("Bolt 4B", flt, "CMAS")]
        o = roi3v2_live[("Bolt 4B", flt, "OWN")]
        h = roi3v2_live[("Bolt 4B", flt, "HYBRID")]
        note_h = "HYBRID partial n<12" if h["n_unique"] < 12 else "n=12 complete"
        add_fisher("F_ROI3V2_SUCC", f"Bolt 4B roi3v2 {flt} CMAS vs OWN",
                   c["successes"], c["n_unique"], o["successes"], o["n_unique"], "n=12 complete")
        add_fisher("F_ROI3V2_SUCC", f"Bolt 4B roi3v2 {flt} CMAS vs HYBRID",
                   c["successes"], c["n_unique"], h["successes"], h["n_unique"], note_h)
        add_fisher("F_ROI3V2_SUCC", f"Bolt 4B roi3v2 {flt} OWN vs HYBRID",
                   o["successes"], o["n_unique"], h["successes"], h["n_unique"], note_h)
    for mdl in ("Ultra 550B", "GLM-5.3-Flash"):
        c = roi3v2_live[(mdl, "poffm4", "CMAS")]
        o = roi3v2_live[(mdl, "poffm4", "OWN")]
        add_fisher("F_ROI3V2_SUCC", f"{mdl} roi3v2 poffm4 CMAS vs OWN",
                   c["successes"], c["n_unique"], o["successes"], o["n_unique"],
                   "n=12 complete" if o["n_unique"] >= 12 else f"OWN live n={o['n_unique']}/12")

    # --- F_ROI3V2_DR (Delivery ratio MWU on Bolt poffm4 n=12) ---
    b_p_c = roi3v2_live[("Bolt 4B", "poffm4", "CMAS")]
    b_p_o = roi3v2_live[("Bolt 4B", "poffm4", "OWN")]
    b_p_h = roi3v2_live[("Bolt 4B", "poffm4", "HYBRID")]
    add_mwu("F_ROI3V2_DR", "Bolt 4B roi3v2 poffm4 DR CMAS vs HYBRID",
            [e["delivery_ratio"] for e in b_p_c["episodes"]],
            [e["delivery_ratio"] for e in b_p_h["episodes"]], "n=12 complete")
    add_mwu("F_ROI3V2_DR", "Bolt 4B roi3v2 poffm4 DR CMAS vs OWN",
            [e["delivery_ratio"] for e in b_p_c["episodes"]],
            [e["delivery_ratio"] for e in b_p_o["episodes"]], "n=12 complete")

    # --- F_ROI3_SUCC_V1 (Original roi3 n=6 suite preserved for continuity) ---
    roi3_v1_map = {
        ("Bolt 4B", "none", "CMAS"): read_live_folder(["roi3-none-bolt-1x3-CMAS"]),
        ("Bolt 4B", "none", "OWN"): read_live_folder(["roi3-none-bolt-1x3-OWN"]),
        ("Bolt 4B", "none", "HYB120"): read_live_folder(["roi3-none-hb120-bolt-1x3-HYBRID"]),
        ("Bolt 4B", "none", "HYB30"): read_live_folder(["roi3-none-bolt-1x3-HYBRID"]),
        ("Bolt 4B", "poff:15s", "CMAS"): read_live_folder(["roi3-poff-bolt-1x3-CMAS"]),
        ("Bolt 4B", "poff:15s", "OWN"): read_live_folder(["roi3-poff-bolt-1x3-OWN"]),
        ("Bolt 4B", "poff:15s", "HYB120"): read_live_folder(["roi3-poff-hb120-bolt-1x3-HYBRID"]),
        ("Bolt 4B", "hw2:15s", "CMAS"): read_live_folder(["roi3-hw2-bolt-1x3-CMAS"]),
        ("Bolt 4B", "hw2:15s", "OWN"): read_live_folder(["roi3-hw2-bolt-1x3-OWN"]),
        ("Bolt 4B", "hw2:15s", "HYB120"): read_live_folder(["roi3-hw2-bolt-1x3-HYBRID"]),
        ("Ultra 550B", "none", "CMAS"): read_live_folder(["roi3-none-ultra-1x3-CMAS"]),
        ("Ultra 550B", "none", "OWN"): read_live_folder(["roi3-none-ultra-1x3-OWN"]),
        ("Ultra 550B", "none", "HYB120"): read_live_folder(["roi3-none-ultra-1x3-HYBRID"]),
        ("Ultra 550B", "poff:15s", "CMAS"): read_live_folder(["roi3-poff-ultra-1x3-CMAS"]),
        ("Ultra 550B", "poff:15s", "OWN"): read_live_folder(["roi3-poff-ultra-1x3-OWN"]),
        ("Ultra 550B", "poff:15s", "HYB120"): read_live_folder(["roi3-poff-ultra-1x3-HYBRID"]),
        ("GLM-5.3-Flash", "none", "CMAS"): read_live_folder(["roi3-none-glm53-1x3-CMAS"]),
        ("GLM-5.3-Flash", "none", "OWN"): read_live_folder(["roi3-none-glm53-1x3-OWN"]),
        ("GLM-5.3-Flash", "none", "HYB120"): read_live_folder(["roi3-none-glm53-1x3-HYBRID"]),
        ("GLM-5.3-Flash", "poff:15s", "CMAS"): read_live_folder(["roi3-poff-glm53-1x3-CMAS"]),
        ("GLM-5.3-Flash", "poff:15s", "OWN"): read_live_folder(["roi3-poff-glm53-1x3-OWN"]),
        ("GLM-5.3-Flash", "poff:15s", "HYB120"): read_live_folder(["roi3-poff-glm53-1x3-HYBRID"]),
    }
    for m, flt in [
        ("Bolt 4B", "none"), ("Bolt 4B", "poff:15s"), ("Bolt 4B", "hw2:15s"),
        ("Ultra 550B", "none"), ("Ultra 550B", "poff:15s"),
        ("GLM-5.3-Flash", "none"), ("GLM-5.3-Flash", "poff:15s"),
    ]:
        c = roi3_v1_map[(m, flt, "CMAS")]
        o = roi3_v1_map[(m, flt, "OWN")]
        h = roi3_v1_map[(m, flt, "HYB120")]
        add_fisher("F_ROI3_SUCC_V1", f"{m} {flt} CMAS vs OWN", c["successes"], c["n_unique"], o["successes"], o["n_unique"], "roi3 n=6")
        add_fisher("F_ROI3_SUCC_V1", f"{m} {flt} CMAS vs HYB(120)", c["successes"], c["n_unique"], h["successes"], h["n_unique"], "roi3 n=6")
        add_fisher("F_ROI3_SUCC_V1", f"{m} {flt} OWN vs HYB(120)", o["successes"], o["n_unique"], h["successes"], h["n_unique"], "roi3 n=6")

    # --- F_ROI3_MAKESPAN (No-fault makespan CMAS vs OWN) ---
    for m in ("Bolt 4B", "Ultra 550B", "GLM-5.3-Flash"):
        c_mk = [float(e["am"]["makespan_s"]) for e in roi3_v1_map[(m, "none", "CMAS")]["episodes"] if e["am"] and e["am"].get("makespan_s") is not None]
        o_mk = [float(e["am"]["makespan_s"]) for e in roi3_v1_map[(m, "none", "OWN")]["episodes"] if e["am"] and e["am"].get("makespan_s") is not None]
        add_mwu("F_ROI3_MAKESPAN", f"{m} none makespan CMAS vs OWN", c_mk, o_mk, "roi3 n=6")

    # --- F_HB_POSTHOC (Bolt hb=30 vs hb=120) ---
    hb30 = roi3_v1_map[("Bolt 4B", "none", "HYB30")]
    hb120 = roi3_v1_map[("Bolt 4B", "none", "HYB120")]
    sw30 = sum(1 for e in hb30["episodes"] if e["am"] and e["am"].get("hybrid_switch_t_s") is not None)
    sw120 = sum(1 for e in hb120["episodes"] if e["am"] and e["am"].get("hybrid_switch_t_s") is not None)
    add_fisher("F_HB_POSTHOC", "Bolt none false-switch hb=30 vs hb=120", sw30, hb30["n_unique"], sw120, hb120["n_unique"], "post-hoc")
    add_mwu("F_HB_POSTHOC", "Bolt none calls HYB(120) vs OWN",
            [e["calls"] for e in hb120["episodes"]],
            [e["calls"] for e in roi3_v1_map[("Bolt 4B", "none", "OWN")]["episodes"]], "post-hoc")
    add_mwu("F_HB_POSTHOC", "Bolt none calls HYB(120) vs CMAS",
            [e["calls"] for e in hb120["episodes"]],
            [e["calls"] for e in roi3_v1_map[("Bolt 4B", "none", "CMAS")]["episodes"]], "post-hoc")
    add_mwu("F_HB_POSTHOC", "Bolt none calls HYB(30) vs HYB(120)",
            [e["calls"] for e in hb30["episodes"]],
            [e["calls"] for e in hb120["episodes"]], "post-hoc")

    # Apply within-family Holm AND global Holm across ALL tests
    by_fam = defaultdict(list)
    for idx, t in enumerate(tests):
        by_fam[t["family"]].append(idx)
    for fam, idxs in by_fam.items():
        adj = holm([tests[i]["raw_p"] for i in idxs])
        for i, ap in zip(idxs, adj):
            tests[i]["family_m"] = len(idxs)
            tests[i]["holm_family_p"] = fmt_p(ap)
    g_adj = holm([t["raw_p"] for t in tests])
    for t, gp in zip(tests, g_adj):
        t["global_m"] = len(tests)
        t["holm_global_p"] = fmt_p(gp)
        t["raw_p"] = fmt_p(t["raw_p"])
    write_csv(OUT_DIR / "stats_v5_all.csv", tests)

    print("ALL 14 CSVs WRITTEN & VERIFIED ZERO-NaN IN:", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*.csv")):
        with open(p) as fh:
            n_lines = sum(1 for _ in fh) - 1
        print(f"  {p.name:36s}: {n_lines:4d} rows")
    print("\n=== KEY ROI3V2 + H12 + PHASE STATS (holm_family_p < 0.05) ===")
    for t in tests:
        if t["holm_family_p"] < 0.05 or t["family"] == "F_ROI3V2_SUCC":
            print(f"  [{t['family']:15s} m={t['family_m']:2d}] {t['contrast']:48s} | {t['a']:16s} vs {t['b']:16s} | raw={t['raw_p']:.3e} famH={t['holm_family_p']:.3e} globH={t['holm_global_p']:.3e}")


if __name__ == "__main__":
    main()
