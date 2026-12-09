"""Opt-in rooms-door sensitivity rules installed by ``sensitivity_launch.py``.

This module is deliberately outside ``storage.ROOMS_SOURCES``.  It changes
only the in-memory executor/prompt layer used by the launcher; normal runs and
their published source fingerprint are untouched.
"""
from __future__ import annotations

import hashlib
import threading
import ast
import json
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    door_priority: bool = False
    receiver_pause: int = 0

    def __post_init__(self):
        if type(self.receiver_pause) is not int or self.receiver_pause < 0:
            raise ValueError("--receiver-pause must be a non-negative integer")

_LOCAL = threading.local()
_SETTINGS = Settings()


def priority_digest(seed, step, robot):
    """Stable, structure-independent rank for a simultaneous door arrival."""
    return hashlib.sha256(f"{seed}:{step}:{canonical_robot(robot)}".encode("utf-8")).hexdigest()


def canonical_robot(robot):
    """Normalize equivalent ``Agent[r, c]`` spellings before hashing."""
    from map_events import agent_at
    from plan_parse import PLAN_AGENT

    parsed = PLAN_AGENT.fullmatch(robot) if isinstance(robot, str) else None
    return agent_at(tuple(map(float, parsed.groups()))) if parsed else str(robot)


def _context():
    return getattr(_LOCAL, "runtime", None)


@contextmanager
def committed_execution(runtime):
    """Mark only the engine's executor call as treatment-eligible.

    Fake/oracle planners use ``rooms_doors.execute`` to score hypothetical
    boards.  They must remain observationally pure.
    """
    previous_runtime = _context()
    previous_committed = getattr(_LOCAL, "committed", False)
    _LOCAL.runtime, _LOCAL.committed = runtime, True
    try:
        yield
    finally:
        _LOCAL.runtime, _LOCAL.committed = previous_runtime, previous_committed


def _pause(runtime):
    if not hasattr(runtime, "_receiver_pause"):
        runtime._receiver_pause = {}
    return runtime._receiver_pause


def _current_step(runtime):
    return runtime.iterations[-1]["step"] if runtime.iterations else 0


def _action_step(runtime):
    """The step whose action list is being admitted.

    Horizon continuations ask for the next list before creating its iteration;
    a fresh planning round has already created the new (unexecuted) iteration.
    """
    if runtime.iterations and runtime.iterations[-1]["executed"]:
        return _current_step(runtime) + 1
    return _current_step(runtime)


def _busy(runtime, robot, step=None):
    window = _pause(runtime).get(canonical_robot(robot))
    step = _current_step(runtime) if step is None else step
    return window is not None and window[0] <= step <= window[1]


def _record(runtime, item):
    if runtime.iterations:
        runtime.iterations[-1].setdefault("sensitivity", []).append(item)


def _is_door_pull(rooms_doors, runtime, robot, action):
    """Whether this action would bind a door-resident box under the stock rules."""
    bound, _, _ = rooms_doors._bind(runtime.spec.rows, runtime.spec.cols, runtime.state, {robot: action})
    return bool(bound and bound[0]["source"][0] != rooms_doors.cell_key(bound[0]["cell"]))


def _priority_execute(rooms_doors, rows, cols, state, plan, capacity, step, seed):
    """Stock door executor with only simultaneous door-arrival admission ranked.

    Binding, start-of-step capacity, source occupancy, collision records and
    output plan spelling are otherwise identical to ``rooms_doors.execute``.
    """
    from map_events import coordinates

    bound, feedback, events = rooms_doors._bind(rows, cols, state, plan)
    arrivals = {rooms_doors.cell_key(s): [] for s in rooms_doors.door_spots(rows, cols)}
    for move in bound:
        if move["dest_key"] in arrivals:
            arrivals[move["dest_key"]].append(move)
    accepted, cancelled = [], []
    ranks = {}
    for door, moves in arrivals.items():
        if not moves:
            continue
        available = max(0, capacity - rooms_doors._door_count(state, coordinates(door)))
        digests = {m["robot"]: priority_digest(seed, step, m["robot"]) for m in moves}
        ordered = sorted(moves, key=lambda m: digests[m["robot"]])
        ranks[door] = [(m["robot"], digests[m["robot"]]) for m in ordered]
        accepted.extend(ordered[:available])
        cancelled.extend(ordered[available:])
    # Commit simultaneous arrivals in rank order even when more than one slot is free.
    ordinary = [m for m in bound if m["dest_key"] not in arrivals]
    board = rooms_doors._apply(state, ordinary + accepted)
    admitted = {m["robot"] for m in accepted}
    live = [m for m in bound if m["dest_key"] not in arrivals or m["robot"] in admitted]
    for move in cancelled:
        door = move["dest_key"]
        winners = [candidate["robot"] for candidate in accepted if candidate["dest_key"] == door]
        events.append(dict(event="door_collision", step=step, robot=move["robot"], box=move["box"], door=door,
                           action=move["action"],
                           reason="occupied_at_start" if rooms_doors._door_count(state, coordinates(door)) >= capacity
                           else "later_arrival", accepted_arrivals=winners,
                           initial_occupants=list(state[door]), final_occupants=list(board[door]),
                           priority="sha256(seed:step:canonical_robot)", priority_rank=ranks[door]))
    events.extend(dict(event="door_priority", step=step, door=door,
                       priority="sha256(seed:step:canonical_robot)", rank=rank)
                  for door, rank in ranks.items() if len(rank) > 1)
    # Preserve the caller's original joint-plan ordering in traces; only the
    # admission decision above is ranked.
    live_robots = {move["robot"] for move in live}
    robots = [robot for robot in plan if robot in live_robots]
    applied = [(move["cell"], move["box"], move["dest"]) for move in live]
    return rooms_doors.Step(board, applied, robots, feedback, events)


def _start_receiver_pause(rooms_doors, runtime, result, state, plan, step):
    """Record exactly one actual first-door arrival for an episode."""
    if _SETTINGS.receiver_pause <= 0 or runtime.spec.prompt_env != "rooms-doors":
        return False
    pauses = _pause(runtime)
    if pauses:
        return False
    bound = rooms_doors._bind(runtime.spec.rows, runtime.spec.cols, state, plan)[0]
    applied = {(origin, box, dest) for origin, box, dest in result.applied}
    arrivals = [move for move in bound if move["kind"] == "door" and
                (move["cell"], move["box"], move["dest"]) in applied]
    if not arrivals:
        return False
    first = min(arrivals, key=lambda move: priority_digest(runtime.spec.seed, step, move["robot"]))
    receiver = first["recipient"]
    robot = rooms_doors.agent_at(receiver)
    until = step + _SETTINGS.receiver_pause
    pauses[robot] = (step + 1, until)
    _record(runtime, dict(event="receiver_pause_start", arrival_step=step, receiver=robot,
                          busy_steps=_SETTINGS.receiver_pause, busy_from=step + 1, busy_until=until,
                          box=first["box"], door=rooms_doors.cell_key(first["dest"]),
                          tie_rule="sha256(seed:step:canonical_robot)"))
    return True


def install(settings: Settings):
    """Install an idempotent in-process overlay before importing the runner."""
    global _SETTINGS
    _SETTINGS = settings
    import horizon
    import rooms_doors

    if not hasattr(horizon, "_sensitivity_original_available"):
        horizon._sensitivity_original_available = horizon.available_actions
        original_available = horizon.available_actions

        def available_actions(runtime):
            _LOCAL.runtime = runtime
            actions = original_available(runtime)
            if (_SETTINGS.receiver_pause <= 0 or runtime.spec.prompt_env != "rooms-doors"):
                return actions
            step = _action_step(runtime)
            busy = [robot for robot in actions if _busy(runtime, robot, step)]
            if not busy:
                return actions
            out = {robot: list(items) for robot, items in actions.items()}
            for robot in busy:
                out[robot] = [action for action in out[robot]
                              if not _is_door_pull(rooms_doors, runtime, robot, action)]
            return out

        horizon.available_actions = available_actions

    if not hasattr(horizon.PlanningRound, "_sensitivity_original_execute"):
        horizon.PlanningRound._sensitivity_original_execute = horizon.PlanningRound.execute

        def execute_round(self, plans):
            """Stock list executor plus pause-safe neutral environment ticks.

            A stale H-step plan cannot pull a paused receiver: it is retained as
            ``issued_plan`` evidence, its busy action is omitted physically, and
            the environment still advances.  Empty plans during a pause advance
            in exactly the same way, so K is measured in environment steps, not
            model calls or successful pulls.
            """
            rt = self.rt
            responses, states, dialogues = self.history
            rt.finish_planning()
            transcript = self.peer_lists() if self.multi_writer else self.dialogue
            for position, original_plan in enumerate(plans, 1):
                if horizon.complete(rt):
                    break
                step = len(states)
                busy = [robot for robot in _pause(rt) if _busy(rt, robot, step)]
                blocked = {robot: action for robot, action in original_plan.items()
                           if canonical_robot(robot) in busy and _is_door_pull(rooms_doors, rt, robot, action)}
                plan = {robot: action for robot, action in original_plan.items() if robot not in blocked}
                if not plan and not busy:
                    self.log["empty_steps_skipped"] += 1
                    continue
                if plan:
                    available = self.available if position == 1 else horizon.available_actions(rt)
                    feedback, bad = horizon.check_joint(rt.state, plan, available, self.returned_only, self.spec.prompt_env)
                    if feedback:
                        self.log.update(stop_reason="invalid", invalid_position=position,
                                        feedback=feedback, discarded_steps=len(plans) - position + 1,
                                        rejected_actions=bad, rejected_calls={agent: self.action_call(agent) for agent in bad})
                        return
                first_executed = self.log["plans_executed"] == 0
                if not first_executed:
                    rt.begin_iteration(step, continuation=True)
                row = rt.iterations[-1]
                if busy:
                    receiver, = busy
                    report = rooms_doors.board_text(self.spec.rows, self.spec.cols, rt.state, self.spec.handoff_capacity)
                    line = next(line for line in report.splitlines() if line.startswith(receiver + ":"))
                    _record(rt, dict(event="receiver_busy", step=step, receiver=receiver,
                                     busy_until=_pause(rt)[receiver][1], pulls_removed=True, report_line=line))
                pause_started = False
                if plan:
                    before = rt.state
                    with committed_execution(rt):
                        result = rooms_doors.execute(self.spec.rows, self.spec.cols, before, plan,
                                                     self.spec.handoff_capacity, step)
                    pause_started = _start_receiver_pause(rooms_doors, rt, result, before, plan, step)
                    row["collisions"] = [e for e in result.events if e["event"] == "door_collision"]
                    row["box_taken"] = [e for e in result.events if e["event"] == "box_taken"]
                    state, applied, feedback = result.state, result.applied, result.feedback
                    executed_plan = {robot: plan[robot] for robot in result.robots}
                else:
                    state, applied, executed_plan = rt.state, [], {}
                    self.log["receiver_pause_clock_progress"] = True
                    feedback = "receiver_busy: neutral environment tick; no pull applied"
                    _record(rt, dict(event="receiver_pause_idle", step=step, busy_receivers=busy, blocked_actions=blocked))
                if blocked:
                    feedback = (feedback + " " if feedback else "") + "receiver_busy: stale pull action(s) not applied"
                    _record(rt, dict(event="receiver_busy_block", step=step, blocked_actions=blocked,
                                     execution="neutralized before executor"))
                if self.multi_writer:
                    row["action_calls"] = {agent: self.action_call(agent) for agent in executed_plan}
                plan_call = None if self.multi_writer or not plan else self.log["final_call"]
                state = rt.executed(state, original_plan, applied, feedback, plan_call)
                responses.append(json.dumps(executed_plan))
                states.append(state)
                dialogues.append(transcript if first_executed else "")
                (self.folder / "response" / f"response{step}.json").write_text(responses[-1])
                (self.folder / "pg_state" / f"pg_state{step + 1}.json").write_text(json.dumps(state))
                if self.multi_writer or self.dmas:
                    (self.folder / "dialogue_history" / f"dialogue_history{step - 1}.txt").write_text(dialogues[-1])
                self.log["plans_executed"] += 1
                self.log["effective_steps"] += int(bool(applied))
                rt.relay_after_step(step)
                if step == self.spec.max_env_steps and not horizon.complete(rt):
                    self.log["stop_reason"] = "environment step limit"
                    return
                if pause_started or not plan:
                    # Let writers observe the changed state after arrival or a scheduled wait.
                    self.log.update(stop_reason="receiver pause replan",
                                    discarded_steps=len(plans) - position)
                    return
            if horizon.complete(rt):
                self.log["stop_reason"] = "complete"
            elif plans and not plans[-1] and (self.matched or self.spec.horizon > 1):
                self.log["stop_reason"] = "empty tail" if self.log["effective_steps"] else "all empty"
            elif self.log["stop_reason"] is None:
                self.log["stop_reason"] = "all executed"

        def execute_with_sensitivity(self, plans):
            # Hash-only runs retain the stock Horizon executor exactly; the
            # tiny context gate only distinguishes its real executor calls from
            # the fake/oracle planning that happened before this method started.
            if _SETTINGS.receiver_pause == 0 or self.spec.prompt_env != "rooms-doors":
                with committed_execution(self.rt):
                    return self._sensitivity_original_execute(plans)
            return execute_round(self, plans)

        horizon.PlanningRound.execute = execute_with_sensitivity

    if not hasattr(horizon.PlanningRound, "_sensitivity_original_stall_label"):
        horizon.PlanningRound._sensitivity_original_stall_label = horizon.PlanningRound.stall_label

        def stall_label(self):
            if self.log.get("receiver_pause_clock_progress"):
                self.log.update(stalled=False, stall_cause="scheduled receiver pause")
                return None
            return self._sensitivity_original_stall_label()

        horizon.PlanningRound.stall_label = stall_label

    if not hasattr(rooms_doors, "_sensitivity_original_execute"):
        rooms_doors._sensitivity_original_execute = rooms_doors.execute
        original_execute = rooms_doors.execute

        def execute(rows, cols, state, plan, capacity, step=1):
            runtime = _context()
            use_priority = (getattr(_LOCAL, "committed", False) and _SETTINGS.door_priority and runtime is not None and
                            runtime.spec.prompt_env == "rooms-doors")
            result = (_priority_execute(rooms_doors, rows, cols, state, plan, capacity, step, runtime.spec.seed)
                      if use_priority else original_execute(rows, cols, state, plan, capacity, step))
            return result

        rooms_doors.execute = execute

    if not hasattr(rooms_doors, "_sensitivity_original_board_text"):
        rooms_doors._sensitivity_original_board_text = rooms_doors.board_text
        original_board_text = rooms_doors.board_text

        def board_text(rows, cols, state, capacity=1):
            text = original_board_text(rows, cols, state, capacity)
            runtime = _context()
            if runtime is None or _SETTINGS.receiver_pause <= 0 or runtime.state is not state:
                return text
            step = _current_step(runtime)
            lines = []
            for line in text.splitlines(keepends=True):
                robot = line.partition(":")[0]
                if _busy(runtime, robot, step):
                    # Keep the stock ``my doors contain ..., I can do [...]``
                    # grammar intact: the offline fake reads that exact clause.
                    # Putting busy before it still makes the robot's report line
                    # visibly busy and makes the listed actions match admission.
                    marker = ", my doors contain "
                    if marker in line:
                        before, after = line.split(marker, 1)
                        actions_marker = ", I can do "
                        door_part, listed = after.rsplit(actions_marker, 1)
                        try:
                            listed_actions = ast.literal_eval(listed.rstrip("\n"))
                        except (SyntaxError, ValueError):
                            listed_actions = None
                        if isinstance(listed_actions, list):
                            listed_actions = [action for action in listed_actions
                                              if not _is_door_pull(rooms_doors, runtime, robot, action)]
                            listed = repr(listed_actions) + "\n"
                        line = (before + f", busy (receiver pause through env step {_pause(runtime)[robot][1]})" +
                                marker + door_part + actions_marker + listed)
                lines.append(line)
            return "".join(lines)

        rooms_doors.board_text = board_text
