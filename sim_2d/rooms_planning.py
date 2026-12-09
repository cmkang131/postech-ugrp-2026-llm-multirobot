"""Model-free reference for the rooms boards: a centralized parallel planner, move counts and makespan bounds.

The rules have no collisions and no occupancy limit, so every balanced board is solvable: a box needs d actions to walk d squares
to a same-colour target square and one more action to be delivered, by the robot that holds it at that moment. "Solved" here
always means "the authors' executor (env1_create.action_from_response) applied every planned action and the board is empty".

  min_box_moves       the fewest actions for the whole team (sum of d + 1 per box), minimised over colour-preserving
                      box-to-target matchings (exact, by enumeration)
  makespan_lower_bound  min over matchings of max(longest single box route d + 1, most boxes that start in one square);
                      each box needs d + 1 actions one after another, and a robot acts once per step
  parallel_plan       an achievable plan (an upper bound on the best makespan): fixed best matching, each step every square
                      acts on its box with the most actions left, moving it to the neighbour that is closest and least loaded
"""
from collections import defaultdict
from itertools import permutations, product

from map_events import agent_at, coordinates
import rooms

MAX_MATCHINGS = 200000


def distance(a, b):
    return int(round(abs(a[0] - b[0]) + abs(a[1] - b[1])))


def parse(state):
    """Boxes as sorted (colour, square) and targets as {colour: [squares]}, both in a deterministic order."""
    boxes, targets = [], defaultdict(list)
    for key, items in state.items():
        square = coordinates(key)
        for item in items:
            if item.startswith("box_"):
                boxes.append((item[4:], square))
            elif item.startswith("target_"):
                targets[item[7:]].append(square)
    boxes.sort()
    for squares in targets.values():
        squares.sort()
    return boxes, dict(targets)


def matchings(boxes, targets):
    """Every colour-preserving assignment of boxes to target squares, as a list aligned with `boxes`."""
    colours = sorted({colour for colour, _ in boxes})
    for colour in colours:
        if sum(1 for c, _ in boxes if c == colour) != len(targets.get(colour, ())):
            raise ValueError("Expected as many targets as boxes of each colour")
    index = {colour: [i for i, (c, _) in enumerate(boxes) if c == colour] for colour in colours}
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


def route_lengths(boxes, assigned):
    return [distance(square, target) + 1 for (_, square), target in zip(boxes, assigned)]


def best_matching(boxes, targets):
    """The matching with the fewest total actions, then the smallest makespan lower bound, then the first in order."""
    best = None
    for assigned in matchings(boxes, targets):
        costs = route_lengths(boxes, assigned)
        key = (sum(costs), lower_bound(boxes, costs))
        if best is None or key < best[0]:
            best = key, assigned
    return best[1] if best else []


def lower_bound(boxes, costs):
    if not boxes:
        return 0
    per_square = defaultdict(int)
    for _, square in boxes:
        per_square[square] += 1
    return max(max(costs), max(per_square.values()))


def difficulty(state):
    """min_box_moves, makespan_lower_bound (both minimised over matchings), and the plain distance sum of the best matching."""
    boxes, targets = parse(state)
    best_moves = best_bound = None
    for assigned in matchings(boxes, targets):
        costs = route_lengths(boxes, assigned)
        moves, bound = sum(costs), lower_bound(boxes, costs)
        best_moves = moves if best_moves is None else min(best_moves, moves)
        best_bound = bound if best_bound is None else min(best_bound, bound)
    return dict(boxes=len(boxes), min_box_moves=best_moves or 0, min_handovers=(best_moves or 0) - len(boxes),
                makespan_lower_bound=best_bound or 0)


def neighbours(rows, cols, square):
    x, y = square
    return [p for p in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if 0 < p[0] < rows and 0 < p[1] < cols]


def parallel_plan(rows, cols, state, limit=200):
    """Joint steps (at most `limit`) from `state`, and the state after them. Raises if the executor disagrees with the plan."""
    boxes, targets = parse(state)
    assigned = best_matching(boxes, targets)
    live = [dict(colour=c, square=s, target=t) for (c, s), t in zip(boxes, assigned)]
    plans, real = [], state
    while live and len(plans) < limit:
        at = defaultdict(list)
        for i, box in enumerate(live):
            at[box["square"]].append(i)
        load = {square: len(ids) for square, ids in at.items()}
        joint, moved = {}, []
        for square in sorted(at):
            i = max(at[square], key=lambda k: (distance(live[k]["square"], live[k]["target"]) + 1, -k))
            box = live[i]
            if box["square"] == box["target"]:
                joint[agent_at(square)] = f"move(box_{box['colour']}, target_{box['colour']})"
                moved.append((i, None))
                continue
            options = [p for p in neighbours(rows, cols, square)
                       if distance(p, box["target"]) < distance(square, box["target"])]
            hop = min(options, key=lambda p: (load.get(p, 0), p))
            joint[agent_at(square)] = f"move(box_{box['colour']}, square{list(hop)})"
            moved.append((i, hop))
        feedback, after, applied = rooms.execute(real, joint)
        if feedback or len(applied) != len(joint):
            raise ValueError(f"The executor disagrees with the reference plan: {feedback!r}")
        for i, hop in moved:
            if hop is None:
                live[i] = None
            else:
                live[i]["square"] = hop
        live = [box for box in live if box is not None]
        real = after
        plans.append(joint)
    return plans, real


def solved(state):
    return not any(state.values())


def plan_next(rows, cols, state, horizon):
    """The first `horizon` joint steps of parallel_plan from `state`, padded with empty steps (an oracle for tests)."""
    plans, _ = parallel_plan(rows, cols, state, limit=horizon)
    return plans + [{} for _ in range(horizon - len(plans))]
