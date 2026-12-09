"""Asynchronous event-driven execution overlay for matched CMAS, GROUP, OWN (and CMAS->OWN Hybrid) runs.

Patches horizon.run_rounds and episode.run_rounds in-process without touching any hashed protocol
file. Writes an `async.json` sidecar marker in `--out` and an `async_metrics.json` file in each
episode directory (written in a `finally`, so a terminal StopEpisode keeps its metrics).

Discrete-event model (2026-12-07 revision, see CLAUDE-CRITIQUE-20261207.md section 2):
  - Writers: 1 central (CMAS), G blocks (GROUP) or N robots (OWN). A writer is dispatched when it
    has no open plan cycle. Its LLM call(s) take the measured per-call `elapsed_seconds` (or the
    synthetic `UGRP_ASYNC_FAKE_LATENCY` profile for fake-model tests); the reply arrives at
    `dispatch_t + latency`.
  - Peer lists (`UGRP_ASYNC_EARLIER`, default `pending`): an OWN/GROUP writer sees the not yet
    executed commands of the other writers that have already ARRIVED (never in-flight replies),
    the async analogue of the synchronous `earlier` lists. `none` reproduces the old `earlier={}`.
  - Per-robot command queues: plan step i for robot r completes at `deliver_t + (i+1)*step_s`
    (one physical move takes `UGRP_ASYNC_STEP_S` seconds; a move is validated and applied at
    completion). Moves completing at the same instant are executed as ONE joint step through the
    same executor as the synchronous run (door collisions included). Robot order inside that joint
    step is a deterministic sha256 hash of (episode seed, robot, command serial), not writer 0 first.
    With step_s=0 the H steps keep their order through an explicit rank.
  - Stale validation: each move is re-checked against the live doable list at completion. If a move
    is stale, the rest of THAT robot's moves from the same plan are discarded (they assumed it).
  - Failure semantics follow horizon.py: up to matched.REPAIRS_PER_WRITER repairs for an unreadable
    reply or a first step that is not doable; `--failed-writer idle` blocks the writer on
    OUTPUT_LIMIT / UNUSABLE_REPLY (no repair) and records a `writer_blocked` event; `drop` re-raises
    the StopEpisode (episode ends like the synchronous run); `fail` re-raises for a required writer
    and drops an optional one.
  - Stall: a writer's plan cycle closes when its reply was processed and its non-detached moves
    were executed or discarded. Any applied move resets every counter. The episode stalls when every
    participating writer (open cycle, or >=1 closed cycle since the last progress) has
    `max_stalled_rounds` (default 3) consecutive closed cycles without progress: CMAS stalls after 3
    empty cycles, exactly like 3 synchronous stalled rounds; OWN/GROUP only when all writers do.
    Each cycle is counted exactly once.
  - Wake (`UGRP_ASYNC_WAKE=event`, default): a writer is dispatched only when one of its robots has
    a doable action. For rooms-doors and BoxNet1 that list is computed from the robot's own square
    and its own door spots only (rooms_doors.square_actions), i.e. local information. `poll`
    dispatches regardless (ablation). `wake_skips_saved` counts one suppressed call per (writer,
    board version), i.e. at most the number of calls polling could have spent on a new board; the
    real saving is (calls in poll) - (calls in event) measured on paired runs.
  - Hybrid (`UGRP_HYBRID_HEARTBEAT_S`, with `--frameworks CMAS`): runs CMAS until the central reply
    is later than heartbeat_s after dispatch, or the planner host is offline for heartbeat_s; then
    switches one-way to OWN writers (late central replies are discarded).
  - Fault hooks (`FAULT`, installed by fault_3r_launch.py): planner alive, robot disabled (its
    doable list becomes empty in prompts AND execution), command delivery delay for robot k
    (central/group writers), and extra reply latency for robot k's own writer.
  - Concurrency: calls are issued sequentially and their measured latencies are overlaid as if
    independent (no endpoint queueing / rate-limit model). This is documented, not modelled.
  - Caps: per writer `max_planning_rounds` dispatches; per robot `max_env_steps` applied moves;
    `max_env_steps * robots` executed joint steps as a safety cap; the episode call ceiling.

Usage:
  UGRP_ASYNC_EXEC=1 python3 -B async_launch.py <run_chen2d arguments>
  UGRP_ASYNC_EXEC=1 UGRP_ASYNC_STEP_S=3.0 UGRP_ASYNC_INNER_LAUNCHER=far_launch.py \
    python3 -B async_launch.py <args> --map-set scaled:far2
"""
from __future__ import annotations

import collections
import hashlib
import heapq
import json
import math
import multiprocessing
import os
import runpy
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENABLE_ENV = "UGRP_ASYNC_EXEC"
INNER_ENV = "UGRP_ASYNC_INNER_LAUNCHER"
WAKE_ENV = "UGRP_ASYNC_WAKE"
STEP_S_ENV = "UGRP_ASYNC_STEP_S"
FAKE_LAT_ENV = "UGRP_ASYNC_FAKE_LATENCY"
EARLIER_ENV = "UGRP_ASYNC_EARLIER"
HYBRID_ENV = "UGRP_HYBRID_HEARTBEAT_S"

DEFAULT_INNER = "run_chen2d.py"
ALLOWED_INNER = (
    "cap_launch.py",
    "think_launch.py",
    "big_boards_launch.py",
    "sensitivity_launch.py",
    "far_launch.py",
    "run_chen2d.py",
)
MARKER = "async.json"
REFUSED_FRAMEWORKS = ("HMAS-2", "GROUP-HMAS2", "DMAS")
MATCHED_ENVS = ("rooms", "boxnet2")
PLANNER_OFFLINE = "planner_offline"
CURVE_LIMIT = 400
TIMELINE_LIMIT = 600


class NoFault:
    """Fault hooks. Robot indices are row-major (the OWN writer index)."""

    def describe(self):
        return dict(fault_mode="none")

    def boundaries(self):
        return []

    def planner_alive(self, t, moves=0):
        return True

    def robot_disabled(self, robot_idx, t, moves=0):
        return False

    def command_delay(self, robot_idx, t, moves=0):
        """Extra delivery delay of a central/group command for robot_idx arriving at t."""
        return 0.0

    def writer_extra_latency(self, robot_idx, t, moves=0):
        """Extra reply latency of robot_idx's own writer dispatched at t."""
        return 0.0

    def validate(self, runtime):
        return None


FAULT = NoFault()
_DISABLED = set()  # speaker names whose doable lists are emptied (robot hardware fault)


def require_enabled():
    if os.environ.get(ENABLE_ENV) != "1":
        raise SystemExit(f"{ENABLE_ENV}=1 is required; async_launch.py runs nothing without it")


def inner_launcher():
    name = os.environ.get(INNER_ENV, DEFAULT_INNER)
    if name not in ALLOWED_INNER:
        raise SystemExit(f"{INNER_ENV} must be one of {', '.join(ALLOWED_INNER)}")
    launcher = (ROOT / name).resolve()
    if not launcher.is_file() or not launcher.is_relative_to(ROOT) or launcher == Path(__file__).resolve():
        raise SystemExit(f"{INNER_ENV} must name another local Python launcher")
    return launcher


def step_seconds():
    raw = os.environ.get(STEP_S_ENV, "0.0").strip() or "0.0"
    value = float(raw)
    if not value >= 0.0 or value == float("inf"):
        raise SystemExit(f"{STEP_S_ENV} must be a finite number >= 0")
    return value


def wake_mode():
    mode = os.environ.get(WAKE_ENV, "event").strip().lower()
    if mode not in ("event", "poll"):
        raise SystemExit(f"{WAKE_ENV} must be 'event' or 'poll'")
    return mode


def earlier_mode():
    mode = os.environ.get(EARLIER_ENV, "pending").strip().lower()
    if mode not in ("pending", "none"):
        raise SystemExit(f"{EARLIER_ENV} must be 'pending' or 'none'")
    return mode


def hybrid_heartbeat():
    raw = os.environ.get(HYBRID_ENV, "").strip()
    if not raw:
        return None
    value = float(raw)
    if not value > 0.0 or value == float("inf"):
        raise SystemExit(f"{HYBRID_ENV} must be a finite number > 0")
    return value


def option_values(argv, option):
    values = []
    for index, arg in enumerate(argv):
        name, equals, inline = arg.partition("=")
        if not (name.startswith("--") and len(name) > 2 and option.startswith(name)):
            continue
        if equals:
            values.append(inline)
        elif index + 1 < len(argv):
            values.append(argv[index + 1])
    return values


def check_arguments(argv):
    env = (option_values(argv, "--env") or ["boxnet1"])[-1]
    default = "matched" if env in MATCHED_ENVS else "legacy"
    protocols = option_values(argv, "--protocol")
    if (protocols[-1] if protocols else default) != "matched":
        raise SystemExit("async_launch.py requires --protocol matched")
    frameworks = ",".join(option_values(argv, "--frameworks"))
    if any(name in frameworks for name in REFUSED_FRAMEWORKS):
        raise SystemExit("async_launch.py supports CMAS, GROUP, and OWN only")
    if hybrid_heartbeat() is not None and any(f.strip() not in ("CMAS", "") for f in frameworks.split(",")):
        raise SystemExit(f"{HYBRID_ENV} (Hybrid CMAS->OWN) requires --frameworks CMAS")
    step_seconds(), wake_mode(), earlier_mode()


def _fake_latency(profile: str, writer_idx: int, total_writers: int, dispatch_num: int) -> float:
    """Deterministic synthetic latency (seconds) for offline fake_model testing."""
    kind, _, param = profile.partition(":")
    if kind == "uniform":
        return max(0.01, float(param or "2.0"))
    if kind == "straggler":
        # e.g. straggler:2.0,20.0 -> last writer (or writer 0 if 1 writer) takes 20.0s, others 2.0s
        parts = [float(x) for x in param.split(",") if x]
        fast = parts[0] if len(parts) >= 1 else 2.0
        slow = parts[1] if len(parts) >= 2 else 20.0
        if total_writers == 1:
            return slow
        return slow if writer_idx == total_writers - 1 else fast
    if kind == "scaled":
        base = float(param.split(",")[0]) if param else 2.0
        return max(0.01, base)
    return 1.0


def _call_latency_s(call_record: dict, writer_idx: int, total_writers: int, dispatch_num: int):
    """Seconds one call took, or None when the record holds no timing (the caller substitutes)."""
    fake_prof = os.environ.get(FAKE_LAT_ENV, "").strip()
    if fake_prof:
        return _fake_latency(fake_prof, writer_idx, total_writers, dispatch_num)
    el = call_record.get("elapsed_seconds")
    if isinstance(el, (int, float)) and el > 0:
        return float(el)
    atts = call_record.get("attempts") or []
    s = sum(float(a.get("elapsed_s", 0.0)) for a in atts if isinstance(a, dict) and isinstance(a.get("elapsed_s"), (int, float)))
    return s if s > 0 else None


def _build_writers(rt, framework=None):
    """Writer dicts: {id, idx, speaker, role, members, robot_coord, block}."""
    spec = rt.spec
    wf = framework or spec.writer_framework
    writers = []
    if wf == "GROUP":
        for idx, block in enumerate(spec.partition.blocks):
            writers.append(dict(id=block[0], idx=idx, speaker=block[0], role="group",
                                members=tuple(block), robot_coord=None, block=block))
    elif wf == "OWN":
        for idx in range(len(rt.robots)):
            r, c = divmod(idx, spec.cols)
            sp = f"Agent[{r + 0.5}, {c + 0.5}]"
            writers.append(dict(id="own:" + sp, idx=idx, speaker=sp, role="own",
                                members=(sp,), robot_coord=(r, c), block=None))
    else:
        writers.append(dict(id="central:" + rt.leader, idx=0, speaker=rt.leader, role="central",
                            members=tuple(rt.robots), robot_coord=None, block=None))
    return writers


def _install_disabled_patch():
    """Empty a disabled robot's doable list in prompts (board_text) and in the executor check."""
    import rooms_doors
    from map_events import agent_at

    original = rooms_doors.square_actions
    if getattr(original, "_ugrp_async_disabled", False):
        return

    def square_actions(rows, cols, state, cell, capacity=1, include_occupied=False):
        if _DISABLED and agent_at(cell) in _DISABLED:
            return []
        return original(rows, cols, state, cell, capacity, include_occupied)

    square_actions._ugrp_async_disabled = True
    rooms_doors.square_actions = square_actions


def _tiebreak(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def async_run_rounds(directory, runtime, limit, method):
    """Discrete-event asynchronous planner+executor drop-in for horizon.run_rounds."""
    import horizon
    import matched_protocol as matched
    from env1_create import action_from_response
    from limits import MODEL_SERVICE, OUTPUT_LIMIT, UNUSABLE_REPLY, StopEpisode
    from planning_metrics import MATCHED_CALL_CAP, MATCHED_ENV_CAP, MATCHED_ROUND_CAP, writer_block_event
    from plan_parse import cut_reply_prefix, speaker_coordinates
    from prompt_env1 import message_construct_func

    folder = Path(directory)
    for name in ("prompt", "response", "pg_state", "dialogue_history"):
        (folder / name).mkdir(exist_ok=True)

    spec = runtime.spec
    wake = wake_mode()
    step_s = step_seconds()
    earlier_kind = earlier_mode()
    heartbeat = hybrid_heartbeat()
    hybrid = heartbeat is not None
    if hybrid and spec.writer_framework != "CMAS":
        raise ValueError(f"{HYBRID_ENV} requires the CMAS framework")
    idle = spec.failed_writer == "idle"
    stall_k = spec.max_stalled_rounds or 3
    returned_only = runtime.condition == "e2"
    door_env = spec.prompt_env == "rooms-doors"
    if door_env:
        _install_disabled_patch()
    FAULT.validate(runtime)
    _DISABLED.clear()

    history = ([], [runtime.state], [])
    (folder / "pg_state" / "pg_state1.json").write_text(json.dumps(runtime.state))

    if spec.max_env_steps == 0:
        return "success" if horizon.complete(runtime) else MATCHED_ENV_CAP
    if not limit or horizon.complete(runtime):
        return "success" if horizon.complete(runtime) else MATCHED_ROUND_CAP
    if runtime.session.ceiling == 0:
        return MATCHED_CALL_CAP
    if spec.history_window == 0:
        method = "_wo_any_dialogue_history"

    runtime.relay_after_step(0)

    robots = list(runtime.robots)
    robot_index = {r: i for i, r in enumerate(robots)}
    central_writers = _build_writers(runtime)
    own_writers = _build_writers(runtime, "OWN") if hybrid else []
    writer_map = {w["id"]: w for w in central_writers + own_writers}
    active = list(central_writers)
    structure = "HYBRID" if hybrid else spec.writer_framework
    boxes_total = runtime.boxes_left

    # ---- simulation state -------------------------------------------------------------------
    clock = dict(t=0.0)
    heap = []
    serial = dict(seq=0, cmd=0, dispatch=0, sweep=0, board=0, batches=0)
    cycles = {}                 # cycle id -> cycle dict
    open_cycle = {}             # writer id -> cycle id (in flight or with pending moves)
    queues = {r: collections.deque() for r in robots}
    robot_last_due = dict.fromkeys(robots, 0.0)
    exec_scheduled = {}         # robot -> (due, rank) of its scheduled head event
    planner = dict(alive=True, dead_t=None)
    switch = dict(t=None, reason=None, scheduled=False)

    # ---- metrics -----------------------------------------------------------------------------
    per_writer_dispatches = collections.Counter()
    per_writer_gen_s = collections.Counter()
    per_robot_moves = collections.Counter()
    calls_by_role = collections.Counter()
    delayed_by_robot = collections.Counter()
    no_progress = collections.Counter()   # writer id -> closed cycles without progress since last progress
    participants = set()                  # writers with a closed cycle since the last progress
    m = dict(commit_events=0, robot_moves_executed=0, stale_action_skips=0, stale_rest_discarded=0,
             door_collision_skips=0, wake_skips_saved=0, wake_skip_checks_raw=0, latency_fallbacks=0,
             lost_replies=0, disabled_moves_dropped=0, delayed_commands=0, writer_extra_latency_events=0,
             blocked_cycles=0, dropped_cycles=0, repair_calls=0, stalled_cycles=0)
    wake_seen = set()
    call_latencies = []
    timeline = []
    delivery_curve = [(0.0, 0)]
    first_delivery = dict(t=None)
    last_failure = dict(label=None)
    stall_hit = dict(label=None)
    env_cap_hit = dict(flag=False)
    final = dict(label=None)

    def now():
        return clock["t"]

    def log(ev, **kw):
        if len(timeline) < TIMELINE_LIMIT:
            timeline.append(dict(t=round(now(), 3), ev=ev, **kw))

    def push(t, order, rank, tb, kind, payload):
        serial["seq"] += 1
        heapq.heappush(heap, (round(t, 6), order, rank, tb, serial["seq"], kind, payload))

    def delivered():
        return boxes_total - runtime.boxes_left

    def live_actions():
        return horizon.available_actions(runtime)

    def role_is_own(w):
        return w["role"] == "own"

    def required(w, avail):
        return any(avail.get(r) for r in w["members"])

    def writer_busy(w):
        if w["id"] in open_cycle:
            return True
        # A robot's own writer waits until its robot finished the moves it already holds
        # (matters after a Hybrid switch, when the robot still runs central commands).
        return role_is_own(w) and bool(queues[w["speaker"]])

    def writer_down(w):
        if w["role"] == "central" and not planner["alive"]:
            return True
        return role_is_own(w) and w["speaker"] in _DISABLED

    # ---- fault boundaries --------------------------------------------------------------------
    for bt in sorted(set(FAULT.boundaries())):
        if bt >= 0:
            push(bt, -1, 0, 0, "fault", None)

    def apply_fault_state(t):
        moves_now = m["robot_moves_executed"]
        for r in robots:
            disabled = FAULT.robot_disabled(robot_index[r], t, moves=moves_now)
            if disabled and r not in _DISABLED:
                _DISABLED.add(r)
                dropped = 0
                while queues[r]:
                    cmd = queues[r].popleft()
                    dropped += 1
                    release(cmd)
                exec_scheduled.pop(r, None)
                m["disabled_moves_dropped"] += dropped
                log("robot_disabled", robot=r, dropped=dropped)
            elif not disabled and r in _DISABLED:
                _DISABLED.discard(r)
                log("robot_enabled", robot=r)
        alive = FAULT.planner_alive(t, moves=moves_now)
        if planner["alive"] and not alive:
            planner.update(alive=False, dead_t=t)
            log("planner_offline")
            for w in central_writers:
                cid = open_cycle.get(w["id"])
                if cid is not None and cycles[cid]["in_flight"]:
                    lose_reply(cycles[cid], "planner_offline")
            if hybrid and not switch["scheduled"]:
                switch["scheduled"] = True
                push(t + heartbeat, 0, 0, 0, "switch", PLANNER_OFFLINE)
        elif not planner["alive"] and alive:
            planner.update(alive=True)
            log("planner_online")

    # ---- cycles --------------------------------------------------------------------------------
    def release(cmd):
        c = cycles[cmd["cycle"]]
        if not cmd["detached"]:
            c["pending"] -= 1
        maybe_close(c)

    def lose_reply(c, why):
        c["in_flight"] = False
        c["lost"] = True
        c["rlog"]["stop_reason"] = why
        m["lost_replies"] += 1
        log("reply_lost", writer=c["writer"], why=why)
        open_cycle.pop(c["writer"], None)

    def maybe_close(c):
        if c["closed"] or c["in_flight"] or c["pending"] > 0 or c["lost"]:
            return
        c["closed"] = True
        open_cycle.pop(c["writer"], None)
        rlog = c["rlog"]
        rlog["stalled"] = not c["progressed"]
        if c["progressed"]:
            return
        label = c["label"] or ("stalled after door collisions" if c["collided"] else "no actions proposed")
        rlog["stall_cause"] = c["cause"] or label
        last_failure["label"] = label
        m["stalled_cycles"] += 1
        no_progress[c["writer"]] += 1
        participants.add(c["writer"])
        check_stall(label)

    def check_stall(label=None):
        """Stall only when no queued move anywhere can still make progress (a delayed robot's
        commands count as pending), and every participating writer has stall_k empty cycles."""
        if label is not None:
            stall_hit["pending_label"] = label
        if any(queues.values()):
            return
        pool = participants | set(open_cycle)
        if pool and all(no_progress[w] >= stall_k for w in pool):
            stall_hit["label"] = stall_hit["label"] or stall_hit.get("pending_label") or "no actions proposed"

    def progress():
        no_progress.clear()
        participants.clear()

    # ---- peer lists ------------------------------------------------------------------------
    def earlier_for(w):
        """Other robots' arrived, not yet executed moves, in the order each robot will run them
        (slot 0 = its next move). An OWN viewer gets one list per robot; a GROUP viewer gets one
        joint list per owning writer."""
        if earlier_kind == "none" or w["role"] == "central":
            return {}
        earlier = {}
        for r in robots:
            pending = [cmd for cmd in queues[r] if cmd["writer"] != w["id"] and r not in w["members"]]
            if not pending:
                continue
            if role_is_own(w):
                earlier[r] = [cmd["action"] for cmd in pending]
                continue
            for slot, cmd in enumerate(pending):
                rows = earlier.setdefault(writer_map[cmd["writer"]]["speaker"], [])
                rows.extend({} for _ in range(slot + 1 - len(rows)))
                rows[slot][r] = cmd["action"]
        return earlier

    # ---- planning call -----------------------------------------------------------------------
    def parse_entries(reply, w):
        own = role_is_own(w)
        positions = {speaker_coordinates(name) for name in w["members"]}
        raw = runtime.parser.sequence(reply, spec.horizon, own=own, speaker=w["speaker"],
                                      agent_positions=positions, format_errors=[], matched_shape=True)
        return raw

    def as_joint(entries, w):
        if role_is_own(w):
            return [{w["speaker"]: act} if act else {} for act in entries]
        joint = []
        for step in entries:
            kept = {}
            for r, a in (step or {}).items():
                if r in _DISABLED:
                    m["disabled_moves_dropped"] += 1
                elif r in w["members"] and isinstance(a, str) and a:
                    kept[r] = a
            joint.append(kept)
        return joint

    def latency_of(rec, w, dnum):
        lat = _call_latency_s(rec, w["idx"], len(active), dnum)
        if lat is None:
            m["latency_fallbacks"] += 1
            lat = (sum(call_latencies) / len(call_latencies)) if call_latencies else 1.0
        return lat

    def request_plan(w, prompt, avail, dnum, rlog):
        """Returns (entries or None, latency, call number, status, label, cause, block_calls)."""
        own = role_is_own(w)
        users, replies, calls = [prompt], [], []
        scope = spec.partition.call_scope(w["members"], avail) if (spec.grouped and w["role"] == "group") else None
        reader = None
        if spec.cut_answer == "prefix":
            reader = partial(cut_reply_prefix, horizon=spec.horizon, own=own, speaker=w["speaker"],
                             agent_positions={speaker_coordinates(name) for name in w["members"]},
                             syntax=runtime.parser.syntax)
        latency, feedback, status = 0.0, "", None
        for attempt in range(matched.REPAIRS_PER_WRITER + 1):
            if attempt:
                if runtime.session.api_calls >= runtime.session.ceiling:
                    break
                runtime.address(w["speaker"], w["role"])
                users.append(feedback.rstrip() + " " + matched.REPAIR_INSTRUCTION)
                rlog["repair_calls"] += 1
                rlog["repair_calls_by_writer"][w["speaker"]] = rlog["repair_calls_by_writer"].get(w["speaker"], 0) + 1
                m["repair_calls"] += 1
            messages = message_construct_func(users, replies, "_w_all_dialogue_history")
            prev = runtime.session.cursor
            try:
                reply, _ = runtime.session.call(messages, scope=scope, prefix_reader=reader)
            except StopEpisode as stop:
                if runtime.session.cursor > prev:
                    rec = runtime.session.records[prev]
                    calls.append(rec)
                    latency += latency_of(rec, w, dnum)
                    calls_by_role[w["role"]] += 1
                    if attempt:
                        rlog["repair_attempts"] += rec.get("api_calls", 0)
                rlog["checks"].append(dict(call=runtime.session.cursor, speaker=w["speaker"], repair=bool(attempt),
                                           status=stop.label, rejected_actions={}))
                if stop.interrupted:
                    raise
                if idle and stop.label in (OUTPUT_LIMIT, UNUSABLE_REPLY):
                    return None, latency, runtime.session.cursor, "blocked", stop.label, stop.label, calls
                if (spec.failed_writer == "fail" and stop.label in (OUTPUT_LIMIT, UNUSABLE_REPLY, MODEL_SERVICE)
                        and not required(w, avail)):
                    rlog["checks"][-1]["optional_writer_dropped"] = True
                    return None, latency, runtime.session.cursor, "dropped", stop.label, stop.label, calls
                rlog["stop_reason"] = "output limit" if stop.label == OUTPUT_LIMIT else stop.label
                raise
            rec = runtime.session.records[prev]
            calls.append(rec)
            latency += latency_of(rec, w, dnum)
            calls_by_role[w["role"]] += 1
            if attempt:
                rlog["repair_attempts"] += rec.get("api_calls", 0)
            replies.append(reply)
            salvaged = rec.get("salvaged_steps")
            parsed = parse_entries(reply, w) if reply is not None else None
            if parsed is None or (not parsed and not horizon.complete(runtime)):
                status = "parse failure"
                shape = runtime.parser.last_shape
                detail = shape.detail if shape and shape.detail else "The reply contains no readable plan in the requested format."
                feedback = f"{detail} Return a JSON list of {spec.horizon} entries."
                rlog["checks"].append(dict(call=rec["number"], speaker=w["speaker"], repair=bool(attempt),
                                           status=status, rejected_actions={}))
                continue
            if salvaged is not None:
                parsed = parsed[:salvaged]
                rlog["writer_cut_prefix"].append(dict(event="writer_cut_prefix", speaker=w["speaker"],
                                                      robots=list(w["members"]), salvaged_steps=salvaged,
                                                      horizon=spec.horizon, call=rec["number"]))
            first = parsed[0] if parsed else ({} if not own else None)
            plan = ({w["speaker"]: first} if first else {}) if own else (first or {})
            if _DISABLED and plan:
                # A dead robot cannot take a command in any structure: drop its actions at the
                # system level instead of failing the whole plan as not doable.
                plan = {a: act for a, act in plan.items() if a not in _DISABLED}
            fb, bad = horizon.check_joint(runtime.state, plan, avail, returned_only, spec.prompt_env)
            if fb:
                status = "invalid"
                rejected = [dict(agent=a, action=act, doable_actions=avail.get(a, [])) for a, act in bad.items()]
                feedback = "First-step actions are not doable now. Doable actions now: " + json.dumps(rejected)
                rlog["checks"].append(dict(call=rec["number"], speaker=w["speaker"], repair=bool(attempt),
                                           status=status, rejected_actions=bad))
                continue
            rlog["checks"].append(dict(call=rec["number"], speaker=w["speaker"], repair=bool(attempt),
                                       status="valid", rejected_actions={}))
            return parsed, latency, rec["number"], "valid", None, None, calls
        # Repairs exhausted (or the ceiling stopped them).
        cause_status = status or "parse failure"
        if idle:
            return None, latency, runtime.session.cursor, "blocked", "Syntactic Error", cause_status, calls
        if (required(w, avail) if spec.failed_writer == "fail" else not w["role"] in ("own", "group")):
            rlog["stop_reason"] = cause_status
            raise StopEpisode("Syntactic Error")
        return None, latency, runtime.session.cursor, "dropped", "Syntactic Error", cause_status, calls

    def dispatch(w):
        wid = w["id"]
        if writer_busy(w) or writer_down(w) or horizon.complete(runtime):
            return False
        if runtime.session.api_calls >= runtime.session.ceiling or per_writer_dispatches[wid] >= limit:
            return False
        if no_progress[wid] >= stall_k:
            return False  # waits for someone's progress, like a synchronous round that already stalled
        avail = live_actions()
        if wake == "event" and not required(w, avail):
            m["wake_skip_checks_raw"] += 1
            key = (wid, serial["board"])
            if key not in wake_seen:
                wake_seen.add(key)
                m["wake_skips_saved"] += 1
                log("wake_skip", writer=wid)
            return False

        serial["dispatch"] += 1
        cid = serial["dispatch"]
        per_writer_dispatches[wid] += 1
        dnum = per_writer_dispatches[wid]
        t0 = now()

        runtime.session.planning_round = cid
        step_now = len(history[1])
        runtime.begin_iteration(step_now)
        runtime.set_round(1)
        notice = runtime.address(w["speaker"], w["role"])
        earlier = earlier_for(w)
        prompt = matched.build_prompt(
            spec.rows, spec.cols, runtime.state, history[0], history[1],
            horizon=spec.horizon, history_method=method, history_window=spec.history_window,
            state_position=spec.state_position, robot=w["robot_coord"], block=w["block"],
            earlier=earlier, returned_only=returned_only, announcement=notice,
            dropoff_rule=spec.dropoff_rule, plan_note=spec.plan_note,
            failed_writer=spec.failed_writer, env=spec.prompt_env,
            capacity=spec.handoff_capacity or 1,
        )
        prompt = runtime.relay.insert(prompt, w["speaker"], w["role"])
        (folder / "prompt" / f"user_prompt_async_{cid}").write_text(prompt)

        rlog = dict(planning_round=cid, first_step=step_now, async_writer=wid, async_role=w["role"],
                    async_dispatch_t=round(t0, 4), async_ready_t=None, async_latency_s=None,
                    plans_proposed=0, plans_executed=0, effective_steps=0, empty_steps_skipped=0,
                    discarded_steps=0, proposed_plans=[], stop_reason=None, invalid_position=None,
                    checks=[], repair_calls=0, repair_calls_by_writer={}, repair_attempts=0, dropped_robots=[],
                    writer_blocked=[], stalled=None, stall_cause=None, stall_call=None, writer_cut_prefix=[],
                    final_call=None, final_speaker=w["speaker"], own_robots_dropped=0, own_unreachable_skipped=0,
                    earlier_peers=len(earlier), async_moves_attempted=0, async_moves_applied=0)
        runtime.round_log.append(rlog)
        cycle = dict(id=cid, writer=wid, rlog=rlog, in_flight=True, pending=0, progressed=False, collided=False,
                     closed=False, lost=False, label=None, cause=None, entries=None, call=None)
        cycles[cid] = cycle
        open_cycle[wid] = cid

        try:
            entries, lat, call_num, status, label, cause, calls = request_plan(w, prompt, avail, dnum, rlog)
        except StopEpisode:
            cycle["in_flight"] = False
            raise
        if role_is_own(w):
            extra_lat = FAULT.writer_extra_latency(w["idx"], t0, moves=m["robot_moves_executed"])
            if extra_lat > 0:
                lat += extra_lat
                m["writer_extra_latency_events"] += 1
        ready = t0 + lat
        per_writer_gen_s[wid] += lat
        call_latencies.append(lat)
        rlog.update(async_ready_t=round(ready, 4), async_latency_s=round(lat, 4), final_call=call_num)
        if status == "blocked":
            event = writer_block_event(spec.framework, w["members"], required(w, avail),
                                       cause if cause in (OUTPUT_LIMIT, UNUSABLE_REPLY, "invalid", "parse failure")
                                       else "parse failure", calls) if calls else None
            if event:
                rlog["writer_blocked"].append(event)
                rlog["stall_call"] = event["call"]
            # horizon.stall_label: only a REQUIRED blocked writer gives its end label to a stall.
            if event and event["required"]:
                cycle.update(label=event["end_label"], cause=event["cause"])
            elif event:
                cycle.update(cause=event["cause"])
            else:
                cycle.update(label=label, cause=cause)
            m["blocked_cycles"] += 1
        elif status == "dropped":
            rlog["dropped_robots"].extend(w["members"])
            cycle.update(label=label, cause=cause)
            m["dropped_cycles"] += 1
        if entries is not None:
            joint = as_joint(entries, w)
            rlog.update(proposed_plans=joint, plans_proposed=len(joint))
            cycle["entries"] = joint
        cycle["call"] = call_num
        push(ready, 0, 0, _tiebreak(spec.seed, wid, cid), "response", cid)
        if hybrid and w["role"] == "central" and lat > heartbeat and not switch["scheduled"]:
            switch["scheduled"] = True
            push(t0 + heartbeat, 0, 0, 0, "switch", f"heartbeat timeout ({lat:.1f}s > {heartbeat:.1f}s)")
        log("dispatch", writer=wid, ready_t=round(ready, 3), lat_s=round(lat, 3), status=status)
        return True

    def dispatch_all():
        if not active:
            return 0
        serial["sweep"] += 1
        start = serial["sweep"] % len(active)  # round-robin start, not writer 0 first
        sent = 0
        for w in active[start:] + active[:start]:
            if dispatch(w):
                sent += 1
        return sent

    # ---- delivery & execution ---------------------------------------------------------------
    def schedule_head(r):
        if not queues[r] or r in exec_scheduled:
            return
        head = queues[r][0]
        exec_scheduled[r] = (head["due"], head["rank"])
        push(head["due"], 1, head["rank"], head["tb"], "exec", r)

    def deliver(c):
        w = writer_map[c["writer"]]
        t = now()
        rlog = c["rlog"]
        joint = c["entries"] or []
        for index, step in enumerate(joint):
            if not step:
                rlog["empty_steps_skipped"] += 1
                continue
            for r, action in step.items():
                if r not in queues:
                    continue
                delay = 0.0 if role_is_own(w) else FAULT.command_delay(robot_index[r], t, moves=m["robot_moves_executed"])
                if r in _DISABLED:
                    m["disabled_moves_dropped"] += 1
                    continue
                serial["cmd"] += 1
                nominal = t + delay + (index + 1) * step_s
                # Round once here: the heap key and exec_scheduled must hold the identical float.
                due = round(max(nominal, robot_last_due[r] + step_s) if queues[r] else nominal, 6)
                robot_last_due[r] = due
                cmd = dict(cycle=c["id"], writer=w["id"], robot=r, action=action, index=index,
                           due=due, rank=index if step_s == 0 else 0,
                           tb=_tiebreak(spec.seed, r, serial["cmd"]), detached=delay > 0, call=c["call"])
                if delay > 0:
                    m["delayed_commands"] += 1
                    delayed_by_robot[r] += 1
                else:
                    c["pending"] += 1
                queues[r].append(cmd)
                schedule_head(r)

    def drop_rest(r, cycle_id):
        kept = collections.deque()
        while queues[r]:
            cmd = queues[r].popleft()
            if cmd["cycle"] == cycle_id:
                m["stale_rest_discarded"] += 1
                cycles[cycle_id]["rlog"]["discarded_steps"] += 1
                release(cmd)
            else:
                kept.append(cmd)
        queues[r].extend(kept)

    def run_batch(robots_due):
        """Execute the head move of each robot in robots_due as one joint step at now()."""
        avail = live_actions()
        plan, cmds = {}, {}
        for r in robots_due:
            exec_scheduled.pop(r, None)
            if not queues[r] or queues[r][0]["due"] > now() + 1e-9:
                continue  # head changed since the event was scheduled; schedule_head below re-arms it
            cmd = queues[r].popleft()
            c = cycles[cmd["cycle"]]
            if r in _DISABLED or cmd["action"] not in avail.get(r, ()):
                m["stale_action_skips"] += 1
                c["rlog"]["discarded_steps"] += 1
                log("stale", robot=r, writer=cmd["writer"])
                release(cmd)
                drop_rest(r, cmd["cycle"])
                continue
            plan[r] = cmd["action"]
            cmds[r] = cmd
        if plan and not horizon.complete(runtime):
            execute_joint(plan, cmds)
        else:
            for cmd in cmds.values():
                release(cmd)
        for r in robots_due:
            schedule_head(r)
        if participants:
            check_stall()

    def execute_joint(plan, cmds):
        serial["batches"] += 1
        m["commit_events"] += 1
        step_idx = len(history[1])
        first_cycle = cycles[next(iter(cmds.values()))["cycle"]]
        runtime.session.planning_round = first_cycle["id"]
        runtime.begin_iteration(step_idx, continuation=True)
        row = runtime.iterations[-1]
        row["async_t_s"] = round(now(), 4)
        row["async_writers"] = sorted({cmd["writer"] for cmd in cmds.values()})
        if door_env:
            from rooms_doors import execute as door_execute
            result = door_execute(spec.rows, spec.cols, runtime.state, plan, spec.handoff_capacity, step_idx)
            collisions = [e for e in result.events if e["event"] == "door_collision"]
            row["collisions"] = collisions
            row["box_taken"] = [e for e in result.events if e["event"] == "box_taken"]
            m["door_collision_skips"] += len(collisions)
            state, applied, feedback = result.state, result.applied, result.feedback
            moved = list(result.robots)
        else:
            applied = []
            feedback, state = action_from_response(runtime.state, plan, applied, returned_only=returned_only)
            moved = list(plan) if applied else []
            collisions = []
        executed_plan = {r: plan[r] for r in moved}
        row["action_calls"] = {r: cmds[r]["call"] for r in executed_plan}
        writers_here = {cmd["writer"] for cmd in cmds.values()}
        single_central = len(writers_here) == 1 and writer_map[next(iter(writers_here))]["role"] == "central"
        state = runtime.executed(state, plan, applied, feedback, first_cycle["call"] if single_central else None)
        history[0].append(json.dumps(executed_plan))
        history[1].append(state)
        history[2].append("")
        (folder / "response" / f"response{step_idx}.json").write_text(history[0][-1])
        (folder / "pg_state" / f"pg_state{step_idx + 1}.json").write_text(json.dumps(state))
        runtime.relay_after_step(step_idx)

        # summarize.py: steps == sum(plans_executed). Each joint step is credited once, to the cycle
        # of its first move; per-cycle move counts live in async_moves_* fields.
        first_cycle["rlog"]["plans_executed"] += 1
        first_cycle["rlog"]["effective_steps"] += int(bool(applied))
        collided = {e.get("robot") for e in collisions}
        for r, cmd in cmds.items():
            c = cycles[cmd["cycle"]]
            c["rlog"]["async_moves_attempted"] += 1
            if r in executed_plan and applied:
                per_robot_moves[r] += 1
                c["progressed"] = True
                c["rlog"]["async_moves_applied"] += 1
            elif r in collided:
                c["collided"] = True
        if applied:
            serial["board"] += 1
            m["robot_moves_executed"] += len(applied)
            progress()
            count = delivered()
            if count != delivery_curve[-1][1]:
                if first_delivery["t"] is None and count > 0:
                    first_delivery["t"] = now()
                delivery_curve.append((round(now(), 4), count))
        log("exec", robots=sorted(plan), moved=len(executed_plan), collisions=len(collisions))
        for cmd in cmds.values():
            release(cmd)
        if applied:
            apply_fault_state(now())
        if (max(per_robot_moves.values(), default=0) >= spec.max_env_steps
                or serial["batches"] >= spec.max_env_steps * max(1, len(robots))):
            env_cap_hit["flag"] = True

    def handle_response(cid):
        c = cycles[cid]
        if not c["in_flight"]:
            return  # lost (planner offline / heartbeat switch)
        w = writer_map[c["writer"]]
        if w["role"] == "central" and (not planner["alive"] or (switch["t"] is not None)):
            lose_reply(c, "planner_offline" if not planner["alive"] else "hybrid switched")
            return
        c["in_flight"] = False
        if c["entries"]:
            deliver(c)
        log("response", writer=w["id"], moves=c["pending"])
        maybe_close(c)

    def do_switch(reason):
        if switch["t"] is not None:
            return
        switch.update(t=now(), reason=reason)
        for w in central_writers:
            cid = open_cycle.get(w["id"])
            if cid is not None and cycles[cid]["in_flight"]:
                lose_reply(cycles[cid], "hybrid switched")
        active[:] = own_writers
        log("hybrid_switch", reason=reason)

    def quiescent():
        return not open_cycle and not any(queues.values())

    # ---- main loop ------------------------------------------------------------------------------
    try:
        apply_fault_state(0.0)
        while True:
            if horizon.complete(runtime):
                final["label"] = "success"
                break
            if stall_hit["label"] or env_cap_hit["flag"]:
                break
            dispatch_all()
            if stall_hit["label"]:
                break
            if not heap:
                break
            if quiescent() and all(item[5] == "fault" for item in heap):
                # Nothing can happen before the next fault boundary; do not jump the clock to it
                # unless it can revive work (a planner coming back online or a robot re-enabled).
                moves_now = m["robot_moves_executed"]
                if not (any(not FAULT.robot_disabled(robot_index[r], heap[0][0], moves=moves_now) for r in _DISABLED)
                        or (not planner["alive"] and FAULT.planner_alive(heap[0][0], moves=moves_now))):
                    break
            t, order, rank, _, _, kind, payload = heapq.heappop(heap)
            clock["t"] = max(clock["t"], t)
            if kind == "fault":
                apply_fault_state(clock["t"])
            elif kind == "switch":
                do_switch(payload)
            elif kind == "response":
                handle_response(payload)
            elif kind == "exec":
                due = [payload] if exec_scheduled.get(payload) == (t, rank) else []
                while heap and heap[0][5] == "exec" and heap[0][0] == t and heap[0][2] == rank:
                    other = heapq.heappop(heap)[6]
                    if exec_scheduled.get(other) == (t, rank) and other not in due:
                        due.append(other)
                if due:
                    run_batch(due)

        if final["label"] is None:
            if horizon.complete(runtime):
                final["label"] = "success"
            elif stall_hit["label"]:
                final["label"] = stall_hit["label"]
            elif env_cap_hit["flag"]:
                final["label"] = MATCHED_ENV_CAP
            elif not planner["alive"] and any(w["role"] == "central" for w in active):
                final["label"] = PLANNER_OFFLINE
            elif runtime.session.api_calls >= runtime.session.ceiling:
                final["label"] = MATCHED_CALL_CAP
            elif any(per_writer_dispatches[w["id"]] >= limit for w in active):
                final["label"] = MATCHED_ROUND_CAP
            else:
                final["label"] = last_failure["label"] or "no actions proposed"
        return final["label"]
    finally:
        _DISABLED.clear()
        sorted_lat = sorted(call_latencies)
        if sorted_lat:
            pos = 0.95 * (len(sorted_lat) - 1)
            lo_i, hi_i = int(math.floor(pos)), int(math.ceil(pos))
            p95_lat = sorted_lat[lo_i] + (pos - lo_i) * (sorted_lat[hi_i] - sorted_lat[lo_i])
            max_lat = sorted_lat[-1]
        else:
            p95_lat = 0.0
            max_lat = 0.0
        count = delivered()
        curve = delivery_curve if len(delivery_curve) <= CURVE_LIMIT else delivery_curve[:CURVE_LIMIT - 1] + [delivery_curve[-1]]
        metrics = {
            "async_mode": True,
            "async_model_version": 2,
            "wake_mode": wake,
            "step_s": step_s,
            "earlier_mode": earlier_kind,
            "fake_latency": os.environ.get(FAKE_LAT_ENV, ""),
            "framework": spec.framework,
            "writer_framework": spec.writer_framework,
            "structure": structure,
            "effective_structure_at_end": ("OWN" if switch["t"] is not None else structure) if hybrid else structure,
            "hybrid_heartbeat_s": heartbeat,
            "hybrid_switch_t_s": None if switch["t"] is None else round(switch["t"], 4),
            "hybrid_switch_reason": switch["reason"],
            "fault": FAULT.describe(),
            "planner_offline_t_s": planner["dead_t"],
            "num_writers": len(central_writers),
            "final_label": final["label"] or "error (StopEpisode propagated)",
            "sim_clock_s": round(now(), 4),
            "makespan_s": round(now(), 4) if final["label"] == "success" else None,
            "boxes_total": boxes_total,
            "boxes_delivered": count,
            "delivery_ratio": round(count / boxes_total, 4) if boxes_total else None,
            "first_delivery_t_s": None if first_delivery["t"] is None else round(first_delivery["t"], 4),
            "delivery_curve": [list(p) for p in curve],
            "total_gen_s": round(sum(call_latencies), 4),
            "max_writer_gen_s": round(max(per_writer_gen_s.values(), default=0.0), 4),
            "avg_call_latency_s": round(sum(call_latencies) / len(call_latencies), 4) if call_latencies else 0.0,
            "p95_call_latency_s": round(p95_lat, 4),
            "max_call_latency_s": round(max_lat, 4),
            "max_call_latency_s": round(max(call_latencies, default=0.0), 4),
            "dispatches_total": serial["dispatch"],
            "dispatches_by_writer": dict(per_writer_dispatches),
            "calls_by_role": dict(calls_by_role),
            "delayed_commands_by_robot": dict(delayed_by_robot),
            "api_calls": runtime.session.api_calls,
            "per_robot_applied_moves": dict(per_robot_moves),
            "max_robot_moves": max(per_robot_moves.values(), default=0),
            "joint_steps_executed": serial["batches"],
            "stall_rule": f"every participating writer has {stall_k} consecutive closed cycles without an applied move",
            "caps": dict(per_writer_dispatch_limit=limit, per_robot_applied_move_limit=spec.max_env_steps,
                         joint_step_limit=spec.max_env_steps * max(1, len(robots)),
                         episode_call_ceiling=runtime.session.ceiling),
            "concurrency_model": "independent per-call latency overlay (no endpoint queueing)",
            **m,
            "timeline_len": len(timeline),
            "timeline": timeline,
        }
        (folder / "async_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def install_async():
    import episode
    import horizon

    if getattr(horizon.run_rounds, "_ugrp_async_exec", False):
        raise SystemExit("async execution is already installed in this process")
    async_run_rounds._ugrp_async_exec = True
    horizon.run_rounds = async_run_rounds
    episode.run_rounds = async_run_rounds


def marker_setting(sha):
    return dict(
        async_exec=True,
        async_model_version=2,
        wake_mode=wake_mode(),
        step_s=step_seconds(),
        earlier_mode=earlier_mode(),
        hybrid_heartbeat_s=hybrid_heartbeat(),
        fake_latency=os.environ.get(FAKE_LAT_ENV, "").strip(),
        inner_launcher=os.environ.get(INNER_ENV, DEFAULT_INNER),
        async_launch_py_sha256=sha,
    )


def install_marker(sha):
    import storage

    original = storage.locked
    setting = marker_setting(sha)

    def check(folder):
        marker = folder / MARKER
        if marker.is_file():
            if storage.read_json(marker) != setting:
                raise SystemExit(f"{marker} holds a different async setting. Use a new --out.")
        elif (folder / "run.json").is_file() or (folder / "episodes").exists():
            raise SystemExit(f"{folder} already has results without {MARKER}. Use a new --out.")
        else:
            storage.write_json(marker, setting)

    @contextmanager
    def locked(path):
        with original(path):
            p = Path(path)
            if p.name == ".runner.lock":
                if os.environ.get(INNER_ENV) == "sensitivity_launch.py" and not (p.parent / "sensitivity.json").is_file():
                    yield
                    check(p.parent)
                    return
                check(p.parent)
            yield

    storage.locked = locked


def main():
    sys.dont_write_bytecode = True
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    launcher = inner_launcher()
    if not any(argument in ("-h", "--help") for argument in sys.argv[1:]):
        require_enabled()
        if multiprocessing.get_start_method() != "fork":
            raise SystemExit("async_launch.py requires the fork multiprocessing start method")
        check_arguments(sys.argv[1:])
        sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
        install_async()
        install_marker(sha)
    sys.argv = [str(launcher), *sys.argv[1:]]
    runpy.run_path(str(launcher), run_name="__main__")


if __name__ == "__main__":
    main()
