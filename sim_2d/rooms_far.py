"""ROOMS-HARD step B: "far" rooms boards, selected by --map-set scaled:far<R> (R boxes per robot, every box starts far from its target).

NOT a hashed source (storage.ROOMS_SOURCES): code_version does not change and a plain run_chen2d.py is untouched. The map set is
installed in memory by far_launch.py (runs, composes with obs_launch.py / mix_launch.py) and far_run.py (summarize.py and other
analysis scripts); both print the sha256 of this file, and far_launch.py writes it to <out>/far_maps.json. What fixes a run's boards
is their sha256 in the manifest of envs-rooms/far<R>/<rows>x<cols>/, which run.json records.

Board rule (far_env_create): colour counts as in scaled:R (map_sets.colour_counts). For every box, in colour order, draw its start square
uniformly among the squares that still have a far target, then the target uniformly among the far targets. "Far" is judged against the
whole colour, because a box may deliver onto ANY target of its colour: the new start must be >= 2 (Manhattan, between square centres)
from every target of the colour so far and the new target >= 2 from every start of the colour. On 1x3 a box therefore starts in an end
room and its colour's targets are all in the other end room, so every box needs a hand-over through the middle room, whichever target
it takes (a colour with two boxes has both boxes in one end room). If no pair is that far apart ("where possible"), the pairs with the
largest smallest distance are used.
The generator is seeded with random.Random(seed). The registry has its own directory (envs-rooms/far<R>/...), manifest and event files,
laid out exactly like envs-rooms/r<R>; nothing under envs-rooms/r<R>, envs-scaled or envs-boxnet2 is read or written.
"""
import hashlib
import random
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = re.compile(r"scaled:far([1-9]\d*)\Z")


def sha_of_this_file():
    return hashlib.sha256((ROOT / "rooms_far.py").read_bytes()).hexdigest()


def squares(rows, cols):
    return [(i + .5, j + .5) for i in range(rows) for j in range(cols)]


def distance(a, b):
    return int(round(abs(a[0] - b[0]) + abs(a[1] - b[1])))


def far_pairs(rows, cols, starts=(), targets=()):
    """{start: [targets]} for the next box of a colour whose earlier boxes start in `starts` and whose targets are `targets`.

    A pair (s, t) is far when every box of the colour, whichever same-colour target it takes, is at distance >= 2 from it: the smallest
    distance between a start in starts+[s] and a target in targets+[t] is >= 2. (Boxes match any target of their colour, so a colour with
    two boxes whose routes run in opposite directions would let each box deliver in place.) If no pair reaches 2 ("where possible"),
    the pairs with the largest such smallest distance are used.
    """
    cells = squares(rows, cols)
    score = {(s, t): min(distance(a, b) for a in (*starts, s) for b in (*targets, t)) for s in cells for t in cells}
    need = min(2, max(score.values()))
    best = need if any(v >= need for v in score.values()) else max(score.values())
    pairs = {}
    for (s, t), value in score.items():
        if value >= best:
            pairs.setdefault(s, []).append(t)
    return pairs


def far_env_create(rows, cols, boxes_per_robot, *, rng):
    from map_sets import boxes_for_team, colour_counts, COLOURS
    board = {f"{i + .5}_{j + .5}": [] for i in range(rows) for j in range(cols)}
    counts = colour_counts(boxes_for_team(rows, cols, boxes_per_robot))
    for colour in COLOURS:
        starts, targets = [], []
        for _ in range(counts[colour]):
            pairs = far_pairs(rows, cols, starts, targets)
            start = rng.choice(sorted(pairs))
            target = rng.choice(pairs[start])
            starts.append(start)
            targets.append(target)
            board[f"{start[0]}_{start[1]}"].append("box_" + colour)
            board[f"{target[0]}_{target[1]}"].append("target_" + colour)
    return board


def saved_far_env(rows, cols, seed, selected, original):
    """Generate a missing far board once, or verify an enrolled one. Same registry code as rooms_maps.saved_rooms_env."""
    match = NAME.fullmatch(selected.map_set)
    if not match:
        return original(rows, cols, seed, selected)
    from map_events import EVENT_FILE_VERSION, agent_at, event_path
    from map_sets import boxes_for_team, colour_counts
    from storage import digest, json_text, local_path, locked, read_json, write_json
    total = boxes_for_team(rows, cols, selected.boxes_per_robot)
    board = far_env_create(rows, cols, selected.boxes_per_robot, rng=random.Random(seed))
    sha = digest(json_text(board).encode())
    fields = dict(selected.metadata, box_count=total)
    assignment = dict(env="rooms", event_file_version=EVENT_FILE_VERSION, seed=seed, env_sha256=sha,
                      colour_counts=colour_counts(total), L=agent_at((.5, .5)), M=None, L2=None, A=None, A2=None,
                      D=None, D2=None, S=None, event_step=None, stratum=None, member_position=None, wording=1, **fields)
    directory = local_path(ROOT / "envs-rooms" / f"far{match.group(1)}" / f"{rows}x{cols}")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"env{seed}.json"
    manifest_path = directory / "manifest.json"
    with locked(directory / ".env.lock"):
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        entries = ((path, board), (event_path(path), assignment))
        additions = {}
        for file, value in entries:
            expected = digest(json_text(value).encode())
            if file.name in manifest and (manifest[file.name] != expected or not file.is_file()):
                raise ValueError(f"Changed far registration: {file.name}")
            if file.exists() and digest(file.read_bytes()) != expected:
                raise ValueError(f"Modified far input: {file.name}")
            additions[file.name] = expected
        for file, value in entries:
            if not file.exists():
                write_json(file, value)
        if additions.items() - manifest.items():
            write_json(manifest_path, {**manifest, **additions})
    return path, sha, fields


def install():
    """Patch map_sets.parse_map_set (accepts scaled:far<R>) and rooms_maps.saved_rooms_env. Call before run_chen2d/summarize import."""
    import map_sets
    import rooms_maps
    if getattr(map_sets.parse_map_set, "far_patched", False):
        return
    original_parse, original_saved = map_sets.parse_map_set, rooms_maps.saved_rooms_env

    def parse_map_set(value=None):
        match = NAME.fullmatch(value) if isinstance(value, str) else None
        if match:
            return map_sets.MapSet(value, Decimal(match.group(1)))
        return original_parse(value)

    def saved_rooms_env(rows, cols, seed, selected):
        return saved_far_env(rows, cols, seed, selected, original_saved)

    parse_map_set.far_patched = True
    map_sets.parse_map_set = parse_map_set
    rooms_maps.saved_rooms_env = saved_rooms_env
