"""Registry of the BoxNet1-rules "rooms" boards, laid out like envs-boxnet2 (own directory, own manifest, never touches envs-scaled).

A rooms board is the BoxNet1 board of Chen's generator for the scaled map set: map_sets.scaled_env_create (env1_create.env_create
with a balanced colour inventory of round(R * robots) boxes, each box and each target in an independently drawn square) seeded
with random.Random(seed). For sizes and seeds that the BoxNet2 control registry envs-scaled/r1 already holds (1x3, 2x3, 3x3,
seeds 0-16) the board is byte-identical to that BoxNet1 control. envs-scaled itself is never read or written here.

Files, per size, in envs-rooms/r<R>/<rows>x<cols>/: env<seed>.json (the board), env<seed>.event.json (the static assignment with
a named central speaker; changed-order fields unused), manifest.json (sha256 of every file), .env.lock.
"""
import random

from map_events import EVENT_FILE_VERSION, agent_at, event_path
from map_sets import boxes_for_team, colour_counts, scaled_env_create
from storage import ROOT, digest, json_text, local_path, locked, read_json, write_json


def saved_rooms_env(rows, cols, seed, selected):
    """Generate a missing board once, or verify an enrolled one. Returns (path, sha256, per-map metadata)."""
    if selected.boxes_per_robot is None:
        raise ValueError("rooms requires --map-set scaled:R")
    total = boxes_for_team(rows, cols, selected.boxes_per_robot)
    board = scaled_env_create(rows, cols, selected.boxes_per_robot, rng=random.Random(seed))
    sha = digest(json_text(board).encode())
    fields = dict(selected.metadata, box_count=total)
    assignment = dict(env="rooms", event_file_version=EVENT_FILE_VERSION, seed=seed, env_sha256=sha,
                      colour_counts=colour_counts(total), L=agent_at((.5, .5)), M=None, L2=None, A=None, A2=None,
                      D=None, D2=None, S=None, event_step=None, stratum=None, member_position=None, wording=1, **fields)
    rate = selected.map_set.removeprefix("scaled:")
    directory = local_path(ROOT / "envs-rooms" / f"r{rate}" / f"{rows}x{cols}")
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
                raise ValueError(f"Changed rooms registration: {file.name}")
            if file.exists() and digest(file.read_bytes()) != expected:
                raise ValueError(f"Modified rooms input: {file.name}")
            additions[file.name] = expected
        for file, value in entries:
            if not file.exists():
                write_json(file, value)
        if additions.items() - manifest.items():
            write_json(manifest_path, {**manifest, **additions})
    return path, sha, fields
