import csv
import json
import os
import statistics
import sys
import time
from collections import deque

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SIM_DIR = os.path.join(REPO_ROOT, "sim_2d")
MAN_DIR = os.path.join(REPO_ROOT, "analysis", "run_manifests")
sys.path.insert(0, SIM_DIR)

import rooms_doors as rd
from map_events import agent_at, cell_key

# =====================================================================
# PART 1: 2D Token Breakdown & Role-Coordination Telemetry from Manifests
# =====================================================================
print("=" * 95)
print("PART 1: 2D TOKEN BREAKDOWN & ROLE COORDINATION TELEMETRY (run_manifests)")
print("=" * 95)

target_manifests = [
    "rd1-super-4x3-CMAS",
    "rltb8k-super-4x3-CMAS",
    "rdo24-super-4x3-CMAS",
    "rd1-super-4x3-GROUP",
    "rd1-super-4x3-OWN",
    "bd12k-super-4x3-GROUP",
    "bd12k-super-4x3-OWN",
    "rd1-super-1x3-CMAS",
    "rd1-super-2x3-CMAS",
    "rd1-super-3x3-CMAS",
    "big16-super-5x3-GROUP",
    "big16-super-6x3-GROUP",
    "roi3v2-none-bolt-1x3-CMAS",
    "roi3v2-none-bolt-1x3-OWN",
    "roi3v2-none-bolt-1x3-HYBRID",
    "roi3v2-poffm4-ultra-1x3-OWN",
    "roi3v2-poffm4-ultra-1x3-HYBRID",
]

def fval(r, col):
    v = r.get(col, "")
    if v in ("", None, "NA"):
        return None
    return float(v)

def med(rows, col):
    vals = [fval(r, col) for r in rows]
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else 0.0

def mean(rows, col):
    vals = [fval(r, col) for r in rows]
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else 0.0

for d in target_manifests:
    p = os.path.join(MAN_DIR, d, "episodes.csv")
    if not os.path.exists(p):
        print(f"MISSING: {d}")
        continue
    rows = list(csv.DictReader(open(p)))
    n = len(rows)
    succ = [r for r in rows if r["success"] == "True"]
    ns = len(succ)
    pr = sum(fval(r, "prompt_tokens") or 0 for r in rows)
    co = sum(fval(r, "completion_tokens") or 0 for r in rows)
    re = sum(fval(r, "reasoning_tokens") or 0 for r in rows)
    act = max(0.0, co - re)
    blk_g = sum(fval(r, "blocked_generated_tokens") or 0 for r in rows)
    exe_g = sum(fval(r, "executed_generated_tokens") or 0 for r in rows)
    deliv = sum(fval(r, "correct_deliveries") or 0 for r in rows)
    reas_pct = 100.0 * re / co if co else 0.0
    act_pct = 100.0 * act / co if co else 0.0
    blk_pct = 100.0 * blk_g / (blk_g + exe_g) if (blk_g + exe_g) else 0.0
    tok_per_box = (pr + co) / deliv if deliv else 0.0
    # Compute step metrics on successful episodes if any, else all
    ref_rows = succ if ns > 0 else rows
    print(
        f"{d:32s} | {ns:2d}/{n:2d} | calls={med(rows,'api_calls'):5.1f} (rep={mean(rows,'repair_calls'):3.1f}) "
        f"| steps={med(ref_rows,'steps'):4.1f} eff={med(ref_rows,'effective_steps'):4.1f} skip={med(ref_rows,'empty_steps_skipped'):4.1f} disc={med(ref_rows,'discarded_steps'):4.1f} "
        f"| door_col={mean(rows,'door_cancelled_moves'):4.2f} taken={mean(rows,'door_box_taken_skips'):4.2f} "
        f"| pr={pr/n:7.0f} reas={re/n:7.0f}({reas_pct:4.1f}%) act={act/n:5.0f}({act_pct:4.1f}%) blk_gen={blk_pct:4.1f}% tok/box={tok_per_box:7.0f}"
    )

# Also check if any think8k runs exist across all scales
print("\nAll manifests mentioning tb8k or think:")
for d in sorted(os.listdir(MAN_DIR)):
    rp = os.path.join(MAN_DIR, d, "run.json")
    if os.path.exists(rp):
        rj = json.load(open(rp))
        if "8192" in str(rj.get("reasoning_setting", "")) or "tb8" in d or "think" in d:
            ep = list(csv.DictReader(open(os.path.join(MAN_DIR, d, "episodes.csv"))))
            ns = sum(1 for r in ep if r["success"] == "True")
            print(f"  {d:35s} size={rj.get('size')} model={rj.get('model','').split('/')[-1]} reas={rj.get('reasoning_setting')} succ={ns}/{len(ep)}")

# =====================================================================
# PART 2: Deterministic Rule/BFS Relay Baseline on EXACT 2D Maps
# =====================================================================
print("\n" + "=" * 95)
print("PART 2: DETERMINISTIC RULE/BFS RELAY BASELINE ON EXACT 2D rooms-doors MAPS (cap=1)")
print("=" * 95)

def bfs_dist(rows, cols):
    cells = rd.cells(rows, cols)
    dist = {}
    for s in cells:
        d = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in rd.neighbours(rows, cols, u):
                if v not in d:
                    d[v] = d[u] + 1
                    q.append(v)
        dist[s] = d
    return dist

def count_remaining_boxes(state):
    total = 0
    for items in state.values():
        for it in items:
            if rd.is_box(it):
                total += 1
    return total

def run_bfs_baseline(rows, cols, init_state, max_steps=120, central_disconnect_after_moves=None):
    dist = bfs_dist(rows, cols)
    state = rd.add_doors(init_state, rows, cols)
    cells = list(rd.cells(rows, cols))
    total_boxes = count_remaining_boxes(state)
    per_robot_moves = {agent_at(c): 0 for c in cells}
    total_valid_moves = 0
    door_collisions = 0
    t0 = time.perf_counter()

    for step in range(1, max_steps + 1):
        if count_remaining_boxes(state) == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return dict(success=True, steps=step - 1, delivered=total_boxes, total_boxes=total_boxes,
                        door_collisions=door_collisions, elapsed_ms=elapsed_ms,
                        per_robot_moves=per_robot_moves, total_moves=total_valid_moves)

        if central_disconnect_after_moves is not None and total_valid_moves >= central_disconnect_after_moves:
            # Centralized rule planner loses server connection -> cannot plan further
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rem = count_remaining_boxes(state)
            return dict(success=False, steps=step - 1, delivered=total_boxes - rem, total_boxes=total_boxes,
                        door_collisions=door_collisions, elapsed_ms=elapsed_ms,
                        per_robot_moves=per_robot_moves, total_moves=total_valid_moves)

        # Find all unmatched targets by color
        targets_by_color = {}
        for c in cells:
            for it in state[cell_key(c)]:
                if it.startswith("target_"):
                    col_name = it[7:]
                    targets_by_color.setdefault(col_name, []).append(c)

        # Track doors occupied at start of step (capacity=1 rule: occupied door blocks arrivals)
        door_occ_start = {d: sum(rd.is_box(x) for x in state[cell_key(d)]) for d in rd.door_spots(rows, cols)}
        reserved_doors = {d for d, cnt in door_occ_start.items() if cnt >= 1}

        plan = {}
        # Priority 1: Deliver box to matching target in own room
        # Priority 2: Collect/forward box waiting on adjacent door for this robot (frees door capacity!)
        # Priority 3: Push room box onto vacant adjacent door strictly reducing BFS distance to nearest matching target
        for c in cells:
            name = agent_at(c)
            own_items = state[cell_key(c)]
            doors = rd.doors_of(rows, cols, c)

            # 1) Direct target delivery in own room
            chosen = None
            for it in own_items:
                b = rd.door_box_name(it)
                if b and ("target_" + b[4:]) in own_items:
                    chosen = f"move({b}, target_{b[4:]})"
                    break
            if chosen:
                plan[name] = chosen
                continue

            # 2) Clear incoming door box addressed to this robot
            for d in doors:
                for it in state[cell_key(d)]:
                    b = rd.door_box_name(it)
                    if b and rd.is_door_box_for(it, c):
                        color = b[4:]
                        tlist = targets_by_color.get(color, [])
                        # If target is in our own room, collect into room so next step delivers
                        if c in tlist:
                            chosen = f"move({b}, {rd.square_text(c)})"
                        else:
                            # Try forwarding directly to another vacant door closer to target
                            cur_d = min((dist[c][t] for t in tlist), default=999)
                            best_nd = None
                            for od in doors:
                                if od == d or od in reserved_doors:
                                    continue
                                r1, r2 = rd.door_rooms(od)
                                nbr = r2 if r1 == c else r1
                                nd = min((dist[nbr][t] for t in tlist), default=999)
                                if nd < cur_d:
                                    best_nd = od
                                    cur_d = nd
                            if best_nd is not None:
                                reserved_doors.add(best_nd)
                                chosen = f"move({b}, {rd.door_text(best_nd)})"
                            else:
                                chosen = f"move({b}, {rd.square_text(c)})"
                        break
                if chosen:
                    break
            if chosen:
                plan[name] = chosen
                continue

            # 3) Push a room box toward nearest matching target via vacant adjacent door
            best_move = None
            best_score = (999, 999)
            for it in own_items:
                b = rd.door_box_name(it)
                if not b:
                    continue
                color = b[4:]
                tlist = targets_by_color.get(color, [])
                if not tlist:
                    continue
                cur_d = min(dist[c][t] for t in tlist)
                for d in doors:
                    if d in reserved_doors:
                        continue
                    r1, r2 = rd.door_rooms(d)
                    nbr = r2 if r1 == c else r1
                    nd = min(dist[nbr][t] for t in tlist)
                    if nd < cur_d:
                        # Prefer boxes farthest from target (critical path first)
                        score = (-cur_d, nd)
                        if score < best_score:
                            best_score = score
                            best_move = (b, d)
            if best_move:
                b, d = best_move
                reserved_doors.add(d)
                plan[name] = f"move({b}, {rd.door_text(d)})"

        if not plan:
            break
        res = rd.execute(rows, cols, state, plan, capacity=1, step=step)
        state = res.state
        for rob in res.robots:
            per_robot_moves[rob] += 1
            total_valid_moves += 1
        door_collisions += sum(1 for e in res.events if e.get("event") == "door_collision")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rem = count_remaining_boxes(state)
    return dict(success=(rem == 0), steps=max_steps, delivered=total_boxes - rem, total_boxes=total_boxes,
                door_collisions=door_collisions, elapsed_ms=elapsed_ms,
                per_robot_moves=per_robot_moves, total_moves=total_valid_moves)

scales = [(1,3,"1x3"), (2,3,"2x3"), (3,3,"3x3"), (4,3,"4x3"), (5,3,"5x3"), (6,3,"6x3")]
for r, c, label in scales:
    mdir = os.path.join(SIM_DIR, "envs-rooms", "r1", label)
    outs = []
    for seed in range(12):
        st = json.load(open(os.path.join(mdir, f"env{seed}.json")))
        outs.append(run_bfs_baseline(r, c, st))
    ns = sum(1 for o in outs if o["success"])
    med_steps = statistics.median(o["steps"] for o in outs)
    med_ms = statistics.median(o["elapsed_ms"] for o in outs)
    tot_col = sum(o["door_collisions"] for o in outs)
    # Workload CV across robots per episode
    cvs = []
    active_fracs = []
    for o in outs:
        vals = list(o["per_robot_moves"].values())
        m = statistics.mean(vals)
        sd = statistics.pstdev(vals)
        cvs.append(sd / m if m > 0 else 0.0)
        active_fracs.append(100.0 * sum(1 for v in vals if v > 0) / len(vals))
    print(f"Rule/BFS {label:4s} (N={r*c:2d}): succ={ns:2d}/12 | med_steps={med_steps:4.1f} | med_time={med_ms:5.2f} ms | door_col={tot_col} | robot_active={statistics.mean(active_fracs):5.1f}% | workload_CV={statistics.mean(cvs):.2f}")

# Also test central disconnect poffm4 on 1x3 r2 (scaled:2, matching roi3v2!)
mdir_r2 = os.path.join(SIM_DIR, "envs-rooms", "r2", "1x3")
if os.path.exists(mdir_r2):
    outs_stat, outs_poff = [], []
    for seed in range(12):
        st = json.load(open(os.path.join(mdir_r2, f"env{seed}.json")))
        outs_stat.append(run_bfs_baseline(1, 3, st))
        outs_poff.append(run_bfs_baseline(1, 3, st, central_disconnect_after_moves=4))
    print(f"Rule/BFS 1x3 scaled:2 static : succ={sum(o['success'] for o in outs_stat)}/12 | med_steps={statistics.median(o['steps'] for o in outs_stat):.1f} | med_time={statistics.median(o['elapsed_ms'] for o in outs_stat):.2f} ms")
    dr_poff = 100.0 * sum(o["delivered"] for o in outs_poff) / sum(o["total_boxes"] for o in outs_poff)
    print(f"Rule/BFS 1x3 scaled:2 poffm4 : succ={sum(o['success'] for o in outs_poff)}/12 | DR={dr_poff:.1f}% (central SPOF halts identically to CMAS)")
