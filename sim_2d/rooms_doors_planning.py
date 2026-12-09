"""Model-free reference for rooms with door spots: a centralized parallel planner, action counts and makespan bounds.

Hashed source (storage.ROOMS_SOURCES), used by the fake model, the tests and the difficulty tables, never by a real model run.

Action chain of one box (door rules of rooms_doors.py). Starting in room s, with its target in room t at grid distance d:
  d == 0: deliver (1 action, by robot s).
  d >= 1: put it on the door s|r1 (robot s), pass it on to the next door at every intermediate room (d - 1 actions, one by each
          intermediate robot), take it into room t (robot t), deliver it (robot t): d + 2 actions in all.
A box lying on a door spot has already done the first one or more of these; its remaining count is the same formula for the room
it is heading to (the neighbour of the door that is closer to its target): remaining = dist(heading room, target) + 2, or 2 when
that room is the target room.

  min_actions         action-count lower bound, minimised over colour-preserving matchings. It intentionally does not charge
                      a same-colour binding detour when a recipient's room already has that colour; parallel_plan supplies
                      the separately certified achievable action count.
  makespan_lower_bound  on a 1 x n line (routes are unique): max over robots of (first step it can act + its actions + the fewest
                      actions any of its boxes still needs afterwards), minimised over matchings; valid for any plan
  parallel_plan       an achievable plan (an upper bound on the best makespan), validated step by step with the real executor
"""
from collections import defaultdict
from itertools import permutations, product

from map_events import agent_at, cell_key, coordinates
import rooms_doors as doors

MAX_MATCHINGS = 200000


def distance(a, b):
    return int(round(abs(a[0] - b[0]) + abs(a[1] - b[1])))


def parse(rows, cols, state):
    """Boxes as (colour, kind, where, recipient): kind is room or door; a door box carries its allowed recipient robot."""
    boxes, targets = [], defaultdict(list)
    spots = {cell_key(s) for s in doors.door_spots(rows, cols)}
    for key, items in state.items():
        where = coordinates(key)
        for item in items:
            if item.startswith("box_"):
                kind = "door" if key in spots else "room"
                name = doors.door_box_name(item) if kind == "door" else item
                boxes.append((name[4:], kind, where, doors.door_recipient(item) if kind == "door" else None))
            elif item.startswith("target_"):
                targets[item[7:]].append(where)
    boxes.sort(key=lambda box: (box[0], box[1], box[2]))
    for squares in targets.values():
        squares.sort()
    return boxes, dict(targets)


def door_rooms(spot):
    """The two squares a door spot joins."""
    x, y = spot
    if abs(x - round(x)) < 1e-9:
        return (x - .5, y), (x + .5, y)
    return (x, y - .5), (x, y + .5)


def heading(rows, cols, spot, target):
    """The room a box on `spot` moves towards: of the two rooms the door joins, the one closer to the target."""
    return min(door_rooms(spot), key=lambda room: (distance(room, target), room))


def recipient(rows, cols, box, target):
    """The only robot allowed to handle a door box; its recipient is durable state, never inferred from target geometry."""
    _, kind, where, owner = box
    if kind == "door" and owner is None:
        raise ValueError(f"Door box at {where} lacks a recipient")
    return owner


def remaining(rows, cols, box, target):
    _, kind, where, _ = box
    room = where if kind == "room" else recipient(rows, cols, box, target)
    d = distance(room, target)
    if kind == "room":
        return 1 if d == 0 else d + 2
    if d == 0:
        return 2  # recipient takes it into its room, then delivers it
    # A forward hop must use a different door. Otherwise the recipient first has to take the box into its room and send it back.
    forward = any(doors.door_spot(room, neighbour) != where and distance(neighbour, target) < d
                  for neighbour in doors.neighbours(rows, cols, room))
    return d + 2 if forward else d + 3


def matchings(boxes, targets):
    colours = sorted({box[0] for box in boxes})
    for colour in colours:
        if sum(1 for c, *_ in boxes if c == colour) != len(targets.get(colour, ())):
            raise ValueError("Expected as many targets as boxes of each colour")
    index = {colour: [i for i, box in enumerate(boxes) if box[0] == colour] for colour in colours}
    count = 1
    for colour in colours:
        for k in range(2, len(index[colour]) + 1):
            count *= k
    if count > MAX_MATCHINGS:
        raise ValueError(f"{count} matchings exceed the enumeration limit")
    for choice in product(*(permutations(targets[colour]) for colour in colours)):
        assigned = [None] * len(boxes)
        for colour, perm in zip(colours, choice):
            for i, target in zip(index[colour], perm):
                assigned[i] = target
        yield assigned


def best_matching(rows, cols, boxes, targets):
    """The matching with the fewest remaining actions, ties to the first in the deterministic enumeration."""
    best = None
    for assigned in matchings(boxes, targets):
        total = sum(remaining(rows, cols, box, t) for box, t in zip(boxes, assigned))
        if best is None or total < best[0]:
            best = total, assigned
    return best[1] if best else []


def min_actions(rows, cols, state):
    """A lower bound on physical box moves; see the module note about same-colour door binding."""
    boxes, targets = parse(rows, cols, state)
    return sum(remaining(rows, cols, box, t) for box, t in zip(boxes, best_matching(rows, cols, boxes, targets)))


def plan_step(rows, cols, state, capacity=1, rng=None):
    """One joint step from `state`: tasks by most remaining actions first, each robot at most one action, a door move is planned
    only onto a door that will have room for it (empty, or its box is taken this step). If a robot is idle while a door box it
    must take is blocked by a full next door, it takes that box into its room instead (always possible), which breaks any cycle."""
    boxes, targets = parse(rows, cols, state)
    if not boxes:
        return {}
    assigned = best_matching(rows, cols, boxes, targets)
    load = defaultdict(int)  # boxes per room, to break ties between equally close next rooms
    for _, kind, where, _ in boxes:
        if kind == "room":
            load[where] += 1
    tasks = []
    for order, (box, target) in enumerate(zip(boxes, assigned)):
        colour, kind, where, _ = box
        name = "box_" + colour
        rem = remaining(rows, cols, box, target)
        if kind == "room":
            if where == target:
                tasks.append(dict(rem=rem, order=order, robot=where, action=f"move({name}, target_{colour})", takes=None, puts=None))
                continue
            options = [n for n in doors.neighbours(rows, cols, where) if distance(n, target) < distance(where, target)]
            hop = min(options, key=lambda n: (load.get(n, 0), n))
            spot = doors.door_spot(where, hop)
            tasks.append(dict(rem=rem, order=order, robot=where, action=f"move({name}, {doors.door_text(spot)})",
                              takes=None, puts=cell_key(spot)))
        else:
            room = recipient(rows, cols, box, target)
            take = cell_key(where)
            # A pass-through names a box by colour and binds the room's own box of that colour first (rooms_doors.py, step 1), so
            # with a same-colour box in the room the door box is taken into the room instead.
            ambiguous = name in state[cell_key(room)]
            if room == target:
                tasks.append(dict(rem=rem, order=order, robot=room, action=f"move({name}, {doors.square_text(room)})",
                                  takes=take, puts=None))
                continue
            options = [n for n in doors.neighbours(rows, cols, room)
                       if doors.door_spot(room, n) != where and distance(n, target) < distance(room, target)]
            if ambiguous:
                tasks.append(dict(rem=rem + 1, order=order, robot=room, action=f"move({name}, {doors.square_text(room)})",
                                  takes=take, puts=None))
                continue
            if not options:  # target lies back through the occupied door: receive it first, then reverse direction next step.
                tasks.append(dict(rem=rem, order=order, robot=room, action=f"move({name}, {doors.square_text(room)})",
                                  takes=take, puts=None))
                continue
            hop = min(options, key=lambda n: (load.get(n, 0), n))
            spot = doors.door_spot(room, hop)
            tasks.append(dict(rem=rem, order=order, robot=room, action=f"move({name}, {doors.door_text(spot)})",
                              takes=take, puts=cell_key(spot),
                              enter=f"move({name}, {doors.square_text(room)})"))
    if rng is None:
        tasks.sort(key=lambda t: (-t["rem"], t["order"]))
    else:  # randomised priorities (offline search for a shorter plan; the deterministic call above is what the fake model uses)
        for task in tasks:
            task["noise"] = rng.random() * 3
        tasks.sort(key=lambda t: (-(t["rem"] + t["noise"]), t["order"]))
    plan, taken, arrivals = {}, defaultdict(int), defaultdict(int)

    def room_left(key):
        # Arrival eligibility is determined against the start-of-step occupancy.  A simultaneous departure cannot refill a door.
        return capacity - (len(state[key]) + arrivals[key])

    pending = list(tasks)
    progressed = True
    while progressed:
        progressed = False
        for task in list(pending):
            name = agent_at(task["robot"])
            if name in plan:
                continue
            if task["puts"] is not None and room_left(task["puts"]) < 1:
                continue
            plan[name] = task["action"]
            if task["takes"]:
                taken[task["takes"]] += 1
            if task["puts"]:
                arrivals[task["puts"]] += 1
            pending.remove(task)
            progressed = True
    for task in pending:  # a door box that cannot move on: an idle robot takes it into its room (always possible), which breaks cycles
        name = agent_at(task["robot"])
        if name not in plan and task.get("enter"):
            plan[name] = task["enter"]
    # Same-colour boxes on several door spots of one robot can make the executor bind another box than the one planned. Drop
    # every action the executor would cancel or skip (a robot then idles this step); removing arrivals never crowds a door.
    while True:
        result = doors.execute(rows, cols, state, plan, capacity)
        refused = {event["robot"] for event in result.events}
        if not refused:
            return plan
        plan = {robot: action for robot, action in plan.items() if robot not in refused}


def parallel_plan(rows, cols, state, capacity=1, limit=200, rng=None):
    """Joint steps (at most `limit`) from `state` and the state after them. Raises if the executor does not apply every action."""
    plans, real = [], state
    while not solved(real) and len(plans) < limit:
        joint = plan_step(rows, cols, real, capacity, rng)
        if not joint:
            raise ValueError("The planner found no action for a board that still has boxes")
        result = doors.execute(rows, cols, real, joint, capacity, step=len(plans) + 1)
        if result.feedback or result.events or len(result.applied) != len(joint):
            raise ValueError(f"The executor disagrees with the reference plan: {result.feedback!r} {result.events!r}")
        real = result.state
        plans.append(joint)
    return plans, real


def solved(state):
    return not any(state.values())


def best_of(rows, cols, state, capacity=1, trials=200, seed=0, limit=200):
    """Shortest plan found by the deterministic planner and `trials` randomised-priority runs (an upper bound on the optimum)."""
    import random
    best = parallel_plan(rows, cols, state, capacity, limit)
    rng = random.Random(seed)
    for _ in range(trials):
        try:
            candidate = parallel_plan(rows, cols, state, capacity, min(limit, len(best[0]) - 1), rng)
        except ValueError:
            continue
        if solved(candidate[1]) and len(candidate[0]) < len(best[0]):
            best = candidate
    return best


def plan_next(rows, cols, state, horizon, capacity=1):
    """The first `horizon` joint steps of parallel_plan from `state`, padded with empty steps (an oracle for tests)."""
    plans, _ = parallel_plan(rows, cols, state, capacity, limit=horizon)
    return plans + [{} for _ in range(horizon - len(plans))]


def line_lower_bound(rows, cols, state):
    """1 x n boards only. See the module docstring. Returns (bound, per-robot action loads of the best matching)."""
    if rows != 1:
        raise ValueError("line_lower_bound is for 1 x n boards")
    boxes, targets = parse(rows, cols, state)
    best = None
    for assigned in matchings(boxes, targets):
        load, head, tail = defaultdict(int), {}, {}
        longest = 0
        for (colour, kind, where, owner), target in zip(boxes, assigned):
            chain = _chain(cols, kind, where, owner, target)
            longest = max(longest, len(chain))
            for k, col in enumerate(chain):
                load[col] += 1
                head[col] = min(head.get(col, k), k)
                tail[col] = min(tail.get(col, len(chain) - 1 - k), len(chain) - 1 - k)
        value = max(longest, max(head[c] + load[c] + tail[c] for c in load))
        if best is None or value < best[0]:
            best = value, [load[c] for c in range(cols)]
    return best


def _chain(cols, kind, where, owner, target):
    """Robots (column indices) that must act on one box, in order, still to come."""
    t = int(target[1] - .5)
    if kind == "room":
        s = int(where[1] - .5)
        if s == t:
            return [t]
        step = 1 if t > s else -1
        return [*range(s, t, step), t, t]
    left, right = int(round(where[1])) - 1, int(round(where[1]))  # the door's two rooms (column indices)
    if owner is None:
        raise ValueError(f"Door box at {where} lacks a recipient")
    room = int(owner[1] - .5)
    step = 1 if t > room else -1
    if room == t:
        return [t, t]
    forward = (step > 0 and room == left) or (step < 0 and room == right)
    chain = [*range(room, t, step), t, t]
    return chain if forward else [room, *chain]
