"""Partial observation for the matched BoxNet2 and rooms (BoxNet1 rules) protocols (opt-in, not a hashed source).

Today every planner reads the whole board. With --observation local or neighbor each robot knows only its own
square (its "report") and a planner reads only the reports of the robots it plans for. The reports are the
unchanged per-robot lines of boxnet2.board_text, so they cost no LLM call.

  full      nothing is installed (the default; byte-identical to run_chen2d.py).
  local     a writer reads the reports of the robots in its block only.
  neighbor  ... plus the reports of the squares that share an edge with any robot of the block (read-only info).

What changes, and only this:
  * Writer prompt (matched_protocol.build_prompt): the report lines under "Current board and doable actions:".
    A writer whose visible squares are all squares (CMAS, the HMAS-2 central writer, GROUP with g = N) gets the
    original function untouched, so its prompt is byte-identical to full.
  * Writer prompt, "Earlier executed state and action pairs:": the same steps full would show (the step selection is
    made on the full text), but each State dict keeps only the keys a visible report shows (the square's own key and
    its four corner keys), and each Action line (the executed joint plan) keeps only the actions of the visible robots.
  * Local checker prompt (HMAS-2, GROUP-HMAS2; matched_protocol.build_local_check_prompt): own report only. The
    "all other agents" section is dropped under local; under neighbor it holds the edge neighbours' reports under the
    heading LOCAL_NEIGHBORS. History is restricted the same way.
Nothing else is touched: no sentence tells the model that other squares are hidden, and the peer plans written
earlier in the same round stay visible as they are today.

The module must be installed before the pool forks (obs_launch.py does it), and never edits a hashed source.

rooms with --handoff-capacity (door spots, rooms_doors.py; prompt-layer env "rooms-doors"): the reports are the unchanged per-robot
lines of rooms_doors.board_text ("... my doors contain {...}, I can do [...]"), so a door spot is visible to both squares it joins
(each adjacent robot's report lists it). A report's State keys are the square's key plus every door-spot key on one of its edges
(VisibleKeys). local = own square and its door spots; neighbor = plus the edge-adjacent squares and their door spots. The local checker
keeps the door wording (rooms_doors.LOCAL_ROLE, LOCAL_QUESTION, collision_rule).

rooms (--env rooms, the BoxNet1 rules): the same, with the reports being the unchanged per-robot lines of
env1_create.state_update_func (the lines of the writer board, "I am in square[..], I can observe [..], I can do [..]") and
a report's State keys being the square's own key only (a rooms state has no corner keys). The local checker keeps the
authors' BoxNet1 wording (rooms.LOCAL_ROLE, rooms.LOCAL_QUESTION). local = own square only; neighbor = plus the squares
that share an edge. BoxNet2 behaviour is untouched: its code paths run exactly as before.
"""
import json

import matched_protocol as matched
import boxnet2
import rooms
import rooms_doors
from map_events import agent_at, cell_key, coordinates
from plan_parse import PLAN_AGENT
from prompt_env1 import AfterHistoryPrompt, history_tokens

MODES = ("full", "local", "neighbor")
ENVS = ("boxnet2", "rooms", "rooms-doors")
LOCAL_NEIGHBORS = "The current states and possible actions of the agents in the squares next to yours are:"

_ORIGINAL = dict(board_text=boxnet2.board_text, history=matched.state_action_history,
                 build_prompt=matched.build_prompt, build_check=matched.build_local_check_prompt,
                 state_update=matched.state_update_func, door_board=rooms_doors.board_text)
_SCOPE = None  # (rows, cols, members, mode, env) while one writer prompt is being built
_MODE = "full"


def robot_cell(name):
    match = PLAN_AGENT.fullmatch(name)
    if match is None:
        raise ValueError(f"Not a robot name: {name!r}")
    return tuple(map(float, match.groups()))


def visible_cells(rows, cols, members, mode):
    """The squares whose reports a reader of `members` gets: own squares, plus edge neighbours for neighbor."""
    if mode not in ("local", "neighbor"):
        raise ValueError(f"Unknown observation mode: {mode}")
    grid = set(boxnet2.cells(rows, cols))
    shown = {robot_cell(name) for name in members}
    if not shown <= grid:
        raise ValueError(f"Robots outside the {rows}x{cols} board: {sorted(members)}")
    if mode == "neighbor":
        for x, y in tuple(shown):
            shown.update(c for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if c in grid)
    return shown


def report_lines(rows, cols, state, shown, env="boxnet2", capacity=1):
    """The unchanged board_text line of each shown square, in board order."""
    cells = boxnet2.cells(rows, cols)
    if env == "rooms-doors":
        text = _ORIGINAL["door_board"](rows, cols, state, capacity)
    else:
        text = _ORIGINAL["state_update"](rows, cols, state) if env == "rooms" else _ORIGINAL["board_text"](rows, cols, state)
    lines = text.splitlines(keepends=True)
    if len(lines) != len(cells):
        raise ValueError("board_text no longer gives one line per square")
    return "".join(line for cell, line in zip(cells, lines) if cell in shown)


class VisibleKeys(set):
    """State keys of rooms with door spots that the reports of `shown` squares show: the squares, and every door spot on an edge of
    one of them (a door spot is visible to both adjacent squares). A door key is the midpoint of the two squares it joins."""
    def __init__(self, shown):
        super().__init__(cell_key(cell) for cell in shown)
        self.shown = tuple(shown)

    def __contains__(self, key):
        if super().__contains__(key):
            return True
        x, y = coordinates(key)
        return any(abs(x - cx) + abs(y - cy) == .5 for cx, cy in self.shown)


def visible_keys(shown, env="boxnet2"):
    """State keys a report shows: the square itself and, in BoxNet2, its four corners (a rooms state has only squares)."""
    if env == "rooms-doors":
        return VisibleKeys(shown)
    keys = set()
    for cell in shown:
        keys.add(cell_key(cell))
        if env != "rooms":
            keys.update(cell_key(corner) for corner in boxnet2.corners(cell))
    return keys


def visible_robots(shown):
    return {agent_at(cell) for cell in shown}


def restricted_actions(response, robots):
    """An executed joint plan (the JSON text kept in the history) cut to the actions of `robots`, in plan order."""
    try:
        plan = json.loads(response)
    except (TypeError, ValueError):
        return response
    if not isinstance(plan, dict):
        return response
    return json.dumps({robot: action for robot, action in plan.items() if robot in robots})


def restricted_history(responses, states, window, keys, robots, base_tokens=0, step_offset=0):
    """prompt_env1.state_action_history with each State dict cut to `keys` and each Action line cut to the actions of
    `robots`. The kept steps are those the full text would keep (the window is measured on the unrestricted text)."""
    if len(states) != len(responses) + 1:
        raise ValueError("state and response list do not match")
    full = past = ""
    for i in range(len(responses) - 1, -1, -1):
        step = step_offset + i + 1
        candidate = f"State{step}: {states[i]}\nAction{step}: {responses[i]}\n\n" + full
        if base_tokens + history_tokens(candidate) >= window:
            break
        full = candidate
        seen = {key: value for key, value in states[i].items() if key in keys}
        past = f"State{step}: {seen}\nAction{step}: {restricted_actions(responses[i], robots)}\n\n" + past
    return past


def _scoped_board_text(rows, cols, state):
    if _SCOPE is None:
        return _ORIGINAL["board_text"](rows, cols, state)
    scope_rows, scope_cols, members, mode, env = _SCOPE
    return report_lines(rows, cols, state, visible_cells(scope_rows, scope_cols, members, mode), env)


def _scoped_state_update(rows, cols, state, returned_only=False):
    """env1_create.state_update_func as the rooms writer board reads it (the one caller that matters is matched.build_prompt)."""
    if _SCOPE is None or _SCOPE[4] != "rooms":
        return _ORIGINAL["state_update"](rows, cols, state, returned_only)
    scope_rows, scope_cols, members, mode, env = _SCOPE
    return report_lines(rows, cols, state, visible_cells(scope_rows, scope_cols, members, mode), env)


def _scoped_door_board(rows, cols, state, capacity=1):
    """rooms_doors.board_text as the rooms-doors writer board reads it (matched.build_prompt calls it through the module)."""
    if _SCOPE is None or _SCOPE[4] != "rooms-doors":
        return _ORIGINAL["door_board"](rows, cols, state, capacity)
    scope_rows, scope_cols, members, mode, env = _SCOPE
    return report_lines(rows, cols, state, visible_cells(scope_rows, scope_cols, members, mode), env, capacity)


def _scoped_history(responses, states, window, base_tokens=0, step_offset=0):
    if _SCOPE is None:
        return _ORIGINAL["history"](responses, states, window, base_tokens, step_offset)
    rows, cols, members, mode, env = _SCOPE
    shown = visible_cells(rows, cols, members, mode)
    return restricted_history(responses, states, window, visible_keys(shown, env), visible_robots(shown), base_tokens,
                              step_offset)


def writer_members(kwargs):
    """Robots the caller plans for: its block, its own robot, or all (None) for the central writer."""
    if kwargs.get("block") is not None:
        return tuple(kwargs["block"])
    if kwargs.get("robot") is not None:
        row, col = kwargs["robot"]
        return (agent_at((row + .5, col + .5)),)
    return None


def build_prompt_obs(rows, cols, state, responses, states, **kwargs):
    global _SCOPE
    original = _ORIGINAL["build_prompt"]
    members = writer_members(kwargs)
    env = kwargs.get("env")
    if _MODE == "full" or env not in ENVS or members is None:
        return original(rows, cols, state, responses, states, **kwargs)
    if visible_cells(rows, cols, members, _MODE) == set(boxnet2.cells(rows, cols)):
        return original(rows, cols, state, responses, states, **kwargs)
    _SCOPE = (rows, cols, members, _MODE, env)
    try:
        return original(rows, cols, state, responses, states, **kwargs)
    finally:
        _SCOPE = None


def _check_prompt(rows, cols, state, responses, states, robot, plan, shown, others_heading, *, horizon,
                  history_method, history_window, state_position, announcement="", step_offset=0, env="boxnet2", capacity=1):
    """matched_protocol.build_local_check_prompt for a checker that reads the squares `shown` (its own among them)."""
    if state_position not in ("before", "after") or horizon < 1 or history_window < 0:
        raise ValueError("Invalid matched prompt settings")
    if not states or states[-1] != state or len(states) != len(responses) + 1:
        raise ValueError("Expected one source state for each step, including the current state")
    if history_method in ("none", "_wo_any_dialogue_history"):
        history_window = 0
    elif history_method not in ("authors", "dialogue", "_w_only_state_action_history", "_w_all_dialogue_history"):
        raise ValueError("Unknown history method")
    own_cell = robot_cell(robot)
    own = report_lines(rows, cols, state, {own_cell}, env, capacity)
    others = report_lines(rows, cols, state, set(shown) - {own_cell}, env, capacity)
    keys = visible_keys(shown, env)
    history = (matched.HISTORY_HEADING + "\n"
               + restricted_history(responses, states, history_window, keys, visible_robots(shown),
                                    step_offset=step_offset))
    board = announcement + matched.STATE_HEADING + "\n" + matched.LOCAL_OWN + own
    if others:
        board += others_heading + "\n" + others
    if env == "rooms":
        intro = rooms.LOCAL_ROLE + "\n" + matched.LOCAL_GOAL + "\n\n"
        question = rooms.LOCAL_QUESTION
    elif env == "rooms-doors":
        intro = rooms_doors.LOCAL_ROLE + "\n" + matched.LOCAL_GOAL + "\n" + rooms_doors.collision_rule(capacity) + "\n\n"
        question = rooms_doors.LOCAL_QUESTION
    else:
        intro = matched.LOCAL_ROLE + "\n" + matched.LOCAL_GOAL + "\n" + boxnet2.COLLISION_RULE + "\n\n"
        question = matched.LOCAL_QUESTION
    layout = [board, history] if state_position == "before" else [history, board]
    output = [matched.LOCAL_PLAN.format(horizon=horizon, plan=plan), matched.LOCAL_ASSUME, question]
    prompt = AfterHistoryPrompt(intro + "\n".join(layout) + "\n" + "\n".join(output))
    prompt.state_offset = len(intro) + (len(history) + 1 if state_position == "after" else 0) + len(announcement)
    return prompt


def build_local_check_prompt_obs(rows, cols, state, responses, states, robot, plan, **kwargs):
    original = _ORIGINAL["build_check"]
    if _MODE == "full":
        return original(rows, cols, state, responses, states, robot, plan, **kwargs)
    shown = visible_cells(rows, cols, (robot,), _MODE)
    if shown == set(boxnet2.cells(rows, cols)):
        return original(rows, cols, state, responses, states, robot, plan, **kwargs)
    heading = LOCAL_NEIGHBORS if _MODE == "neighbor" else None
    return _check_prompt(rows, cols, state, responses, states, robot, plan, shown, heading, **kwargs)


def install(mode):
    """Patch the three prompt functions in this process. Call once, before the pool forks."""
    global _MODE
    if mode not in MODES:
        raise ValueError(f"--observation must be one of {', '.join(MODES)}")
    if matched.build_prompt is not _ORIGINAL["build_prompt"]:
        raise RuntimeError("matched_protocol is already patched")
    _MODE = mode
    if mode == "full":
        return
    boxnet2.board_text = _scoped_board_text
    matched.state_update_func = _scoped_state_update
    rooms_doors.board_text = _scoped_door_board
    matched.state_action_history = _scoped_history
    matched.build_prompt = build_prompt_obs
    matched.build_local_check_prompt = build_local_check_prompt_obs
