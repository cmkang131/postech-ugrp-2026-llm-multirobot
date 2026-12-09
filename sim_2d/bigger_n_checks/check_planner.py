"""Verify the registered boards and replay capacity-one plans. Emit one CSV row per seed."""
import csv
import random
import sys
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rooms_doors as doors
import rooms_doors_planning as planner
from map_events import cell_key
from map_sets import parse_map_set, scaled_env_create
from rooms_doors_planning import best_matching as stock_matching
from storage import ROOT, code_version, digest, json_text, read_json


def matching_by_colour(rows, cols, boxes, targets):
    # parse() sorts boxes by colour. Cost is additive and targets cannot cross colours.
    # Each group's first optimum gives the first optimum in the original Cartesian product.
    assigned = []
    for colour, group in groupby(boxes, key=itemgetter(0)):
        assigned.extend(stock_matching(rows, cols, list(group), {colour: targets[colour]}))
    return assigned


def registered_board(rows, cols, seed, directory, manifest):
    board_path = directory / f"env{seed}.json"
    event_path = directory / f"env{seed}.event.json"
    board_bytes = board_path.read_bytes()
    board_hash = digest(board_bytes)
    selected = parse_map_set("scaled:1")
    expected = scaled_env_create(rows, cols, selected.boxes_per_robot, rng=random.Random(seed))
    assert board_bytes == json_text(expected).encode() and board_hash == manifest[board_path.name]
    assert digest(event_path.read_bytes()) == manifest[event_path.name]
    event = read_json(event_path)
    assert (event['env'], event['map_set'], event['seed'], event['env_sha256']) == (
        'rooms', selected.map_set, seed, board_hash)
    boxes = sum(item.startswith('box_') for items in expected.values() for item in items)
    targets = sum(item.startswith('target_') for items in expected.values() for item in items)
    assert event['boxes_per_robot'] == 1 and event['box_count'] == boxes == targets == rows * cols
    return doors.add_doors(read_json(board_path), rows, cols), board_hash, boxes


def verify_seed(rows, cols, seed, directory, manifest, ceilings):
    initial, board_hash, boxes = registered_board(rows, cols, seed, directory, manifest)
    step_limit, round_limit, call_limit = ceilings
    with patch.object(planner, 'best_matching', matching_by_colour):
        plans, final = planner.parallel_plan(rows, cols, initial, capacity=1, limit=step_limit)
    if rows == 5:
        native, native_final = planner.parallel_plan(rows, cols, initial, capacity=1, limit=step_limit)
        # Door execution can depend on joint action order. Compare the ordered actions too.
        assert [list(step.items()) for step in native] == [list(step.items()) for step in plans]
        assert native_final == final

    state = initial
    door_keys = [cell_key(spot) for spot in doors.door_spots(rows, cols)]
    for number, joint in enumerate(plans, 1):
        result = doors.execute(rows, cols, state, joint, capacity=1, step=number)
        assert not result.feedback and not result.events and result.robots == list(joint)
        assert all(len(result.state[key]) <= 1 for key in door_keys)
        state = result.state
    assert state == final and planner.solved(state)
    makespan = len(plans)
    group_writers = rows * cols // 3
    assert 2 * makespan <= min(step_limit, round_limit)
    assert 2 * makespan * group_writers <= call_limit  # one clean call per writer per single-step round
    return dict(size=f'{rows}x{cols}', seed=seed, boxes=boxes, solved=True, makespan=makespan,
                actions=sum(map(len, plans)), board_sha256=board_hash, plan_sha256=digest(json_text(plans).encode()))


def main():
    assert code_version('rooms') == 'a445aebb191f'
    records = []
    for rows, ceilings in [(5, (100, 75, 1500)), (6, (120, 90, 1800))]:
        directory = ROOT / 'envs-rooms' / 'r1' / f'{rows}x3'
        manifest = read_json(directory / 'manifest.json')
        for seed in range(30):
            records.append(verify_seed(rows, 3, seed, directory, manifest, ceilings))
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)


if __name__ == '__main__':
    main()
