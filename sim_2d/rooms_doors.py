"""Door-spot handoff for the rooms environment (--env rooms --handoff-capacity N). Hashed source (storage.ROOMS_SOURCES).

Without --handoff-capacity the rooms rules are BoxNet1's and nothing here runs. With it, a box moved from room A to the edge-adjacent
room B no longer lands in B: it lands on the door spot A|B, which holds at most N boxes (N = 1 in the experiments). Rules, exactly:

Geometry. Rooms are the grid squares (rows x cols), each owned by one robot. For every pair of edge-adjacent rooms there is one door
spot at the midpoint of their centres, e.g. door[0.5, 1.0] between square[0.5, 0.5] and square[0.5, 1.5]. The state is the BoxNet1
state dict plus one list per door spot (key "0.5_1.0", always present, [] when empty). Rooms hold any number of boxes and targets.

Door state. A box on a door is stored as ``box_colour@r_c``: the coordinate suffix names the only adjacent receiving robot that may
collect it into that square or forward it onto another door. Room boxes and action grammar remain the bare ``box_colour``. A bare
legacy box on a door is visible and occupies capacity, but has no known recipient and neither robot may move it.

Doable actions are computed at the START of the step. A robot may put an own-room box only onto a vacant adjacent door, deliver it
to a matching own-room target, or move a door box only when that door's recipient is the robot. The recipient can collect the box
into its room or forward it to another vacant door. Both adjacent robots see every door box, but only the recipient gets these
actions. Duplicate action strings are listed once.

Execution binds physical source boxes in joint-plan order. At capacity one an empty door accepts the first valid bound arrival and
skips later arrivals; a door occupied at the start blocks every arrival even if its resident is collected during this step. More
generally, only capacity minus the start occupancy arrivals are accepted in plan order. A skipped arrival stays at source and records
a structured ``door_collision`` event. The executed plan contains surviving actions only.
"""
from dataclasses import dataclass
import re

from env1_create import surround_index_func
from map_events import agent_at, cell_key, coordinates
from plan_parse import DOOR_MOVES, PLAN_AGENT

ENV = "rooms-doors"  # label of this world at the prompt layer (matched_protocol, observation); run.json keeps env "rooms"


def cells(rows, cols):
    return tuple((i + .5, j + .5) for i in range(rows) for j in range(cols))


def neighbours(rows, cols, cell):
    """Edge-adjacent squares in the order of env1_create.surround_index_func (up, down, left, right)."""
    return [tuple(p) for p in surround_index_func(rows, cols, int(cell[0]), int(cell[1]))]


def door_spot(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def doors_of(rows, cols, cell):
    return [door_spot(cell, n) for n in neighbours(rows, cols, cell)]


def door_spots(rows, cols):
    """Every door spot once: for each square in board order its right door, then its lower door."""
    spots = []
    for cell in cells(rows, cols):
        for n in ((cell[0], cell[1] + 1), (cell[0] + 1, cell[1])):
            if n[0] < rows and n[1] < cols:
                spots.append(door_spot(cell, n))
    return spots


def door_rooms(spot):
    """The two squares joined by `spot`, in stable geometric order."""
    x, y = spot
    if abs(x - round(x)) < 1e-9:
        return (x - .5, y), (x + .5, y)
    return (x, y - .5), (x, y + .5)


_DOOR_BOX = re.compile(r"^(box_\w+)@(-?\d+(?:\.\d+)?_-?\d+(?:\.\d+)?)$")


def door_box(name, recipient):
    """Encode a box resident on a door and the adjacent square allowed to receive it."""
    if not isinstance(name, str) or not re.fullmatch(r"box_\w+", name):
        raise ValueError(f"Door boxes must use a bare box name, got {name!r}")
    return f"{name}@{cell_key(tuple(recipient))}"


def door_box_name(item):
    """The bare action-grammar name for a room or encoded door box, or None."""
    if not isinstance(item, str):
        return None
    encoded = _DOOR_BOX.fullmatch(item)
    if encoded:
        return encoded.group(1)
    return item if re.fullmatch(r"box_\w+", item) else None


def door_recipient(item):
    """The receiving square encoded in a door item, or None for bare legacy occupancy."""
    encoded = _DOOR_BOX.fullmatch(item) if isinstance(item, str) else None
    return tuple(map(float, encoded.group(2).split("_"))) if encoded else None


def is_door_box_for(item, cell):
    """Whether `cell` is the only robot that may collect or forward this door item."""
    return door_recipient(item) == tuple(cell)


def add_doors(state, rows, cols):
    """The board's state with one empty list per door spot (existing door entries are kept)."""
    out = {key: list(items) for key, items in state.items()}
    for spot in door_spots(rows, cols):
        out.setdefault(cell_key(spot), [])
    return out


def door_text(spot):
    return f"door{list(spot)}"


def square_text(cell):
    return f"square{list(cell)}"


def is_box(item):
    return door_box_name(item) is not None


def _door_count(state, spot):
    return sum(is_box(item) for item in state[cell_key(spot)])


def square_actions(rows, cols, state, cell, capacity=1, include_occupied=False):
    items = state[cell_key(cell)]
    doors = doors_of(rows, cols, cell)
    actions = []

    def add(text):
        if text not in actions:
            actions.append(text)

    for box in items:
        if (name := door_box_name(box)):
            for spot in doors:
                if include_occupied or _door_count(state, spot) < capacity:
                    add(f"move({name}, {door_text(spot)})")
            if "target_" + name[4:] in items:
                add(f"move({name}, target_{name[4:]})")
    for spot in doors:
        for item in state[cell_key(spot)]:
            name = door_box_name(item)
            if name and is_door_box_for(item, cell):
                add(f"move({name}, {square_text(cell)})")
                for other in doors:
                    if other != spot and (include_occupied or _door_count(state, other) < capacity):
                        add(f"move({name}, {door_text(other)})")
    return actions


def available_actions(rows, cols, state, capacity=1, include_occupied=False):
    return {agent_at(cell): square_actions(rows, cols, state, cell, capacity, include_occupied) for cell in cells(rows, cols)}


def board_text(rows, cols, state, capacity=1):
    """One line per robot in board order: the BoxNet1 line with the contents of the robot's door spots added."""
    lines = []
    for cell in cells(rows, cols):
        doors = {door_text(spot): state[cell_key(spot)] for spot in doors_of(rows, cols, cell)}
        lines.append(f"{agent_at(cell)}: I am in square{list(cell)}, I can observe {state[cell_key(cell)]}, "
                     f"my doors contain {doors}, I can do {square_actions(rows, cols, state, cell, capacity)}\n")
    return "".join(lines)


def decode_move(name, action):
    """(robot cell, box, (kind, value)) with kind target / square / door, or None."""
    agent = PLAN_AGENT.fullmatch(name) if isinstance(name, str) else None
    move = DOOR_MOVES.strict.fullmatch(action) if isinstance(action, str) else None
    if not (agent and move):
        return None
    box, target, place, row, col = move.groups()
    dest = ("target", target) if target else (place, (float(row), float(col)))
    return tuple(map(float, agent.groups())), box, dest


def move_text(box, dest):
    kind, value = dest
    site = value if kind == "target" else (square_text(value) if kind == "square" else door_text(value))
    return f"move({box}, {site})"


def check_plan(plan, available):
    """The matched protocol's single-proposal check: every action is in its robot's doable list, one action per robot."""
    bad, seen = {}, set()
    for robot, action in plan.items():
        decoded = decode_move(robot, action)
        if decoded:
            cell, box, dest = decoded
            name = agent_at(cell)
            if name not in seen and move_text(box, dest) in available.get(name, ()):
                seen.add(name)
                continue
        bad[robot] = action
    return ("Actions outside the current doable lists: " + str(bad) if bad else ""), bad


@dataclass
class Step:
    state: dict
    applied: list
    robots: list
    feedback: str
    events: list


def _bind(rows, cols, state, plan):
    """Step 1 of the module docstring. Returns (bound moves, feedback, events)."""
    claimed, bound, feedback, events = set(), [], "", []
    for robot, action in plan.items():
        decoded = decode_move(robot, action)
        if not decoded:
            continue
        cell, box, (kind, value) = decoded
        own, doors = cell_key(cell), doors_of(rows, cols, cell)
        if kind == "target":
            places = [own] if "target_" + box[4:] in state[own] and value == "target_" + box[4:] else []
            dest_key = None
        elif kind == "square":
            places = [cell_key(d) for d in doors] if value == cell else []
            dest_key = own
        else:
            places = [own, *(cell_key(d) for d in doors if d != value)] if value in doors else []
            dest_key = cell_key(value)
        def matches(key, item):
            if key == own:
                return item == box
            return door_box_name(item) == box and is_door_box_for(item, cell)

        token = next(((key, i) for key in places for i, item in enumerate(state[key])
                      if matches(key, item) and (key, i) not in claimed), None)
        if token is None:
            feedback += f"Your assigned task for {own} is not in the doable action list; "
            events.append(dict(event="box_taken", robot=robot, box=box, action=action))
            continue
        claimed.add(token)
        recipient = None
        if kind == "door":
            sides = door_rooms(value)
            recipient = next((side for side in sides if side != cell), None) if cell in sides else None
            if recipient is None:
                feedback += f"Your assigned task for {own} is not in the doable action list; "
                events.append(dict(event="box_taken", robot=robot, box=box, action=action))
                claimed.remove(token)
                continue
        bound.append(dict(robot=robot, cell=cell, box=box, kind=kind, dest=value, source=token, dest_key=dest_key,
                          recipient=recipient, action=action))
    return bound, feedback, events


def _apply(state, moves):
    board = {key: list(items) for key, items in state.items()}
    removals = {}
    for move in moves:
        removals.setdefault(move["source"][0], []).append(move["source"][1])
    for key, indices in removals.items():
        for i in sorted(indices, reverse=True):
            del board[key][i]
    for move in moves:
        if move["kind"] == "target":
            board[cell_key(move["cell"])].remove(move["dest"])
        elif move["kind"] == "door":
            board[move["dest_key"]].append(door_box(move["box"], move["recipient"]))
        else:
            board[move["dest_key"]].append(move["box"])
    return board


def execute(rows, cols, state, plan, capacity, step=1):
    """Run one joint step under the rules in the module docstring. The returned Step.state keeps the key order of `state`."""
    bound, feedback, events = _bind(rows, cols, state, plan)
    spots = {cell_key(s) for s in door_spots(rows, cols)}
    slots = {key: max(0, capacity - _door_count(state, coordinates(key))) for key in spots}
    live, cancelled = [], []
    for move in bound:
        door = move["dest_key"]
        if door not in spots:
            live.append(move)
        elif slots[door]:
            slots[door] -= 1
            live.append(move)
        else:
            cancelled.append(move)
    board = _apply(state, live)
    for move in cancelled:
        door = move["dest_key"]
        winners = [m["robot"] for m in live if m["dest_key"] == door]
        events.append(dict(event="door_collision", step=step, robot=move["robot"], box=move["box"], door=door,
                           action=move["action"], reason="occupied_at_start" if _door_count(state, coordinates(door)) >= capacity else "later_arrival",
                           accepted_arrivals=winners, initial_occupants=list(state[door]), final_occupants=list(board[door])))
    # (robot square, box, destination): a target name for a delivery, the coordinates of a square or door spot for a move.
    applied = [(move["cell"], move["box"], move["dest"]) for move in live]
    return Step(board, applied, [move["robot"] for move in live], feedback, events)


# ---------------------------------------------------------------------------------------------------------------------------
# Wording (matched protocol). The BoxNet1 sentences of matched_protocol.TASK / ACTION_EXAMPLES, with the door spots added, and the
# BoxNet2 collision sentence (boxnet2.COLLISION_RULE) with "corner" -> "door spot".
TASK = ("Each robot occupies a 1x1 square identified by its center coordinates. A door spot is the midpoint of the shared edge "
        "between two edge-adjacent squares. A robot can move one box in its square to a vacant adjacent door spot or to a matching "
        "target in its square. A door entry box_colour@r_c is visible to both robots beside that door, but only the receiving robot "
        "at square[r, c] can move it into its square or to another vacant door; write its bare name box_colour in the action. Each "
        "square can contain multiple boxes and targets.")
EXAMPLES = ("Example actions are move(box_blue, door[0.5, 1.0]), move(box_blue, square[0.5, 1.5]) and "
            "move(box_blue, target_blue).")


def collision_rule(capacity):
    if capacity == 1:
        return ("[Do remember that each door spot can only contain at most one box! A door occupied at the start of a step "
                "blocks every arrival for that step, even if its recipient collects the resident box. For an empty door, only "
                "the first listed valid arrival is executed; later arrivals are skipped.]")
    return (f"[Do remember that each door spot can only contain at most {capacity} boxes! Capacity is measured at the start "
            f"of each step, and only the first available arrivals in listed order are executed.]")


# prompt_env1.py:543 (the authors' BoxNet1 HMAS-2 local prompt), first paragraph, with door spots added.
LOCAL_ROLE = ("You're a box-moving agent in a multi-agent system, stationed on a 1x1 square in a grid playground. "
              "You can only interact with objects in your square and on the door spots of your square. Squares are denoted by "
              "their center coordinates (e.g., square[0.5, 0.5]), door spots by the center of the edge they sit on (e.g., "
              "door[0.5, 1.0]), and actions involve moving boxes to targets, door spots or your square, represented by "
              "colors (e.g., move(box_red, target_red)). On a door, box_red@r_c means only square[r, c] may receive or forward "
              "that box, although both adjacent robots can observe it; use bare box_red in the action. Each square can contain many "
              "targets and boxes.")
# prompt_env2.py:477 adds the collision sentence to prompt_env1's "Please evaluate the given plan."
LOCAL_QUESTION = ("Please evaluate the given plan. Check especially whether the box you are moving would collide with "
                  "other boxes on a door spot, and whether two boxes would move to the same door spot at the same step. "
                  "If you agree with it, respond 'I Agree', without any extra words. If not, briefly explain your "
                  "objections to the central planner. Your response:")
REVISION_TAIL = ("\nThis is the feedback from local agents. If you find some errors in your previous plan, try to "
                 "modify it. Otherwise, output the same plan as before. The output should have the same json format "
                 "as above: a JSON list of at most {horizon} joint entries, one for each of the next {horizon} steps "
                 "in execution order, each like {{Agent[0.5, 0.5]:move(box_blue, door[0.5, 1.0]), "
                 "Agent[0.5, 1.5]:move...}}. Do not explain, just directly output the json list. Your response:")
