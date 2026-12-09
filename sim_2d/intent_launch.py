"""Matched rooms INTENT. Each round starts with a routing brief and continues with the OWN writers.

From the benchmark directory:
    source runs/lanes48/lib.sh
    LAUNCH=intent_launch.py run1 fake fake 1x3 INTENT scaled:far2 0 intent-check

Large boards use big_boards_launch. Sensitivity flags and environment settings use
sensitivity_launch. For a reasoning budget, wrap with think_launch and set
UGRP_INNER_LAUNCHER=intent_launch.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch


NAME = "INTENT"
INTENT_HEADING = "Leader routing intent for this round (advisory; do not treat it as an action list):"
CONTROL_MARKER = "intent_controls.json"
POOL_FORMAT = "ugrp-intent-shuffle-pool-v1"
VISIBLE_TOKEN_COUNTER = "utf8-bytes-upper-bound-for-byte-bpe"


class VisibleCounter:
    """A local, declared visible-text counter; it never counts hidden reasoning."""
    def __init__(self, tokenizer_path: str | None):
        self._tokenizer = None
        if tokenizer_path is None:
            self.record = dict(kind=VISIBLE_TOKEN_COUNTER)
            return
        source = Path(tokenizer_path)
        try:
            from tokenizers import Tokenizer
            raw = source.read_bytes()
            self._tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
            # A user JSON may serialize defaults. The control always counts
            # the complete literal advisory, never padded/truncated output.
            self._tokenizer.no_truncation()
            self._tokenizer.no_padding()
        except (ImportError, OSError, ValueError) as exc:
            raise SystemExit("--intent-tokenizer needs a readable local Hugging Face tokenizer.json and tokenizers installed") from exc
        self.record = dict(kind="local-tokenizer-json", path_sha256=hashlib.sha256(raw).hexdigest())

    def count(self, text: str) -> int:
        # UTF-8 bytes upper-bound byte-level BPE tokens: every BPE token uses
        # at least one input byte. It is deliberately conservative, not a
        # claim that it equals the deployed model's native token count.
        return len(text.encode("utf-8")) if self._tokenizer is None else len(
            self._tokenizer.encode(text, add_special_tokens=False).ids)

    def truncate(self, text: str, maximum: int | None) -> str:
        if maximum is None or self.count(text) <= maximum:
            return text
        if self._tokenizer is not None:
            # Offsets select a literal prefix of the original model text;
            # decoding token ids can normalize text or split a codepoint.
            encoding = self._tokenizer.encode(text, add_special_tokens=False)
            for index in range(maximum - 1, -1, -1):
                result = text[:encoding.offsets[index][1]]
                if self.count(result) <= maximum:
                    return result
            return ""
        # Only the final codepoint can be incomplete after slicing valid UTF-8.
        return text.encode("utf-8")[:maximum].decode("utf-8", errors="ignore")


def fit_foreign_text(text: str, counter: VisibleCounter, count: int) -> tuple[str, int, bool, int]:
    """Clip or repeat only one foreign intent until its visible count matches exactly."""
    original = counter.count(text)
    if counter._tokenizer is None:
        copies = max(1, (count + original - 1) // original)
        expanded = text * copies
    else:
        # A separator prevents a WordLevel/UNK tokenizer from treating a
        # repeated unseparated donor as one token forever. The hard bound
        # makes a pathological local tokenizer a loud configuration error.
        pieces, copies, expanded = [text], 1, text
        for _ in range(count + 1):
            if counter.count(expanded) >= count:
                break
            pieces.append(text)
            copies += 1
            expanded = " ".join(pieces)
        else:
            raise ValueError("local tokenizer made no bounded progress while repeating a shuffled donor")
    result = counter.truncate(expanded, count)
    # A byte cap can stop before a multi-byte character. Explicit ASCII spaces
    # fill only that small gap and are recorded in the episode provenance.
    padding = 0
    while counter.count(result) < count and padding < count:
        candidate = result + " "
        if counter.count(candidate) > count:
            break
        result, padding = candidate, padding + 1
    if counter.count(result) != count or not result.strip():
        raise ValueError("shuffle donor cannot form a nonblank advisory of the requested length")
    return result, original, copies > 1, padding


def map_identity(spec) -> dict:
    """The frozen map identity used to reject self-map shuffled advice."""
    return dict(env_sha256=spec.env_hash, size=f"{spec.rows}x{spec.cols}", seed=spec.seed)


def _pool_map(value):
    if not isinstance(value, dict):
        raise ValueError("entry map must be an object")
    required = ("env_sha256", "size", "seed")
    if (any(key not in value for key in required) or not isinstance(value["env_sha256"], str)
            or not isinstance(value["size"], str) or type(value["seed"]) is not int):
        raise ValueError("entry map needs env_sha256, size, and integer seed")
    return {key: value[key] for key in required}


def load_shuffle_pool(path: str, counter: VisibleCounter):
    """Load a provenance-bearing, already-built pool; never inspect runs here."""
    try:
        raw = Path(path).read_bytes()
        document = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read --intent-shuffled-pool {path}: {exc}") from exc
    source = document.get("source") if isinstance(document, dict) else None
    if not isinstance(document, dict) or document.get("format") != POOL_FORMAT:
        raise SystemExit(f"--intent-shuffled-pool must use format {POOL_FORMAT}")
    if document.get("visible_token_counter") != counter.record:
        raise SystemExit("shuffle pool visible_token_counter differs from this launcher setting")
    if (not isinstance(source, dict) or not isinstance(source.get("runs"), list) or not source["runs"]
            or not isinstance(source.get("selection"), str) or not source["selection"].strip()
            or not isinstance(source.get("failure_policy"), str)):
        raise SystemExit("shuffle pool needs source.runs, source.selection, and source.failure_policy")
    rows = document.get("entries")
    if not isinstance(rows, list) or not rows:
        raise SystemExit("--intent-shuffled-pool has no eligible entries")
    entries = []
    try:
        for index, row in enumerate(rows):
            text, count, number = row.get("intent"), row.get("visible_token_count"), row.get("planning_round")
            model = row.get("model")
            if (not isinstance(row, dict) or not isinstance(text, str) or not text.strip() or type(count) is not int
                    or count < 1 or type(number) is not int or number < 1 or not isinstance(model, str) or not model):
                raise ValueError(f"entry {index} has invalid intent/count/round")
            if counter.count(text) != count:
                raise ValueError(f"entry {index} visible-token count disagrees with text")
            identity = _pool_map(row.get("map"))
            fingerprint = hashlib.sha256(json.dumps(
                dict(map=identity, planning_round=number, intent=text), sort_keys=True,
                separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            entries.append(dict(map=identity, model=model, planning_round=number, intent=text,
                                visible_token_count=count, fingerprint=fingerprint))
    except (AttributeError, ValueError) as exc:
        raise SystemExit(f"Invalid --intent-shuffled-pool: {exc}") from exc
    return tuple(sorted(entries, key=lambda entry: (entry["visible_token_count"], entry["fingerprint"]))), \
        hashlib.sha256(raw).hexdigest()


def select_shuffled_intent(entries, spec, model: str, planning_round: int):
    """Choose a fixed foreign map per target seed, then a stable donor round."""
    current = map_identity(spec)
    current_size = f"{spec.rows}x{spec.cols}"
    candidates = [entry for entry in entries if entry["map"]["env_sha256"] != current["env_sha256"]
                  and entry["map"]["seed"] != spec.seed and entry["map"]["size"] == current_size
                  and entry["model"] == model]
    if not candidates:
        return None
    maps = sorted({json.dumps(entry["map"], sort_keys=True, separators=(",", ":")) for entry in candidates})
    map_index = int.from_bytes(hashlib.sha256(f"{spec.seed}:map".encode()).digest()[:8], "big") % len(maps)
    selected_map = maps[map_index]
    donors = sorted((entry for entry in candidates
                     if json.dumps(entry["map"], sort_keys=True, separators=(",", ":")) == selected_map),
                    key=lambda entry: (entry["planning_round"], entry["fingerprint"]))
    index = int.from_bytes(hashlib.sha256(f"{spec.seed}:{planning_round}:round".encode()).digest()[:8], "big") % len(donors)
    return donors[index]


def split_intent_args(argv):
    """Consume control arguments before the standard launcher sees them."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    env_mode = os.environ.get("UGRP_INTENT_MODE") or "advised"
    env_cap = os.environ.get("UGRP_INTENT_MAX_TOKENS")
    if env_mode not in ("advised", "withheld", "shuffled"):
        raise SystemExit("UGRP_INTENT_MODE must be advised, withheld, or shuffled")
    try:
        default_cap = None if env_cap is None else int(env_cap)
    except ValueError as exc:
        raise SystemExit("UGRP_INTENT_MAX_TOKENS must be a positive integer") from exc
    parser.add_argument("--intent-mode", choices=("advised", "withheld", "shuffled"), default=env_mode)
    parser.add_argument("--intent-max-tokens", type=int, default=default_cap, metavar="N")
    parser.add_argument("--intent-tokenizer", default=os.environ.get("UGRP_INTENT_TOKENIZER"), metavar="TOKENIZER_JSON")
    parser.add_argument("--intent-shuffled-pool", default=os.environ.get("UGRP_INTENT_SHUFFLED_POOL"), metavar="PATH")
    settings, rest = parser.parse_known_args(argv)
    if settings.intent_max_tokens is not None and settings.intent_max_tokens < 1:
        raise SystemExit("--intent-max-tokens must be a positive integer")
    settings.visible_counter = VisibleCounter(settings.intent_tokenizer)
    settings.shuffle_entries, settings.shuffle_pool_sha256 = (), None
    if settings.intent_mode == "shuffled":
        if not settings.intent_shuffled_pool:
            raise SystemExit("--intent-mode shuffled requires --intent-shuffled-pool")
        settings.shuffle_entries, settings.shuffle_pool_sha256 = load_shuffle_pool(settings.intent_shuffled_pool,
                                                                                    settings.visible_counter)
    elif settings.intent_shuffled_pool:
        raise SystemExit("--intent-shuffled-pool requires --intent-mode shuffled")
    return settings, rest


def control_record(settings, launcher_sha: str):
    return dict(intent_mode=settings.intent_mode, intent_max_visible_tokens=settings.intent_max_tokens,
                visible_token_counter=settings.visible_counter.record, shuffle_pool_sha256=settings.shuffle_pool_sha256,
                intent_launch_py_sha256=launcher_sha)


def install_control_marker(storage, out: Path, settings, launcher_sha: str):
    if settings.intent_mode == "advised" and settings.intent_max_tokens is None:
        if (out / CONTROL_MARKER).exists():
            raise ValueError("This output has INTENT control settings. Resume with the same controls.")
        return
    marker, identity = out / CONTROL_MARKER, control_record(settings, launcher_sha)
    if marker.exists():
        if storage.read_json(marker) != identity:
            raise ValueError("INTENT control settings changed. Use a new output directory.")
    elif (out / "run.json").exists() or (out / "episodes").exists():
        raise ValueError("Existing results have no INTENT control marker. Use a new output directory.")
    storage.write_json(marker, identity)


def leader_intent_prompt(cmas_prompt: str) -> str:
    """Replace the matched CMAS writer instructions after its public board and history."""
    import matched_protocol as matched

    head, found, _ = cmas_prompt.rpartition(matched.JOINT_WRITER)
    if not found:
        raise ValueError("Matched CMAS prompt has no joint writer instruction")
    text = head + (
        "You are the mission leader. Give a SHORT routing intent, not actions and not JSON. "
        "For each box, state its rooms/doors route in order, the ordering or priority for each door, "
        "and any robot-specific note. Use at most 2 short lines per box. Do not propose move(...) actions."
    )
    return text


def intent_robot_prompt(base_prompt: str, intent: str | None) -> str:
    """Add usable leader advice, or return the exact OWN prompt on fallback."""
    if not isinstance(intent, str) or not intent.strip():
        return base_prompt
    from prompt_env1 import OWN_DIALOGUE

    # Keep the original peer-list and OWN output contract as the tail.  This
    # matters because the fake model, parser, and repair prompt all read it.
    head, marker, tail = base_prompt.rpartition(OWN_DIALOGUE)
    if not marker:
        raise ValueError("matched OWN prompt has no peer-list slot")
    return head + "\n" + INTENT_HEADING + "\n" + intent + (
        "\nTreat this only as routing advice. Keep your assigned OWN JSON action-list format exactly.\n"
        + marker + tail
    )


def leader_record(call):
    """Summarize the metered call, including partial output and charged hard stops."""
    from limits import OUTPUT_LIMIT, UNUSABLE_REPLY

    failure = call["failure"]
    answer = call["response"]
    if call["status"] == "interrupted" or (failure and failure not in (OUTPUT_LIMIT, UNUSABLE_REPLY)):
        status = failure or "interrupted"
    elif failure == OUTPUT_LIMIT or any(a.get("cut_off") or a["kind"] == "truncated" for a in call["attempts"]):
        status = "cut"
    elif failure:
        status = "unusable"
    elif not isinstance(answer, str) or not answer.strip():
        status = "empty"
    else:
        status = "ok"
    prompt, completion = call["prompt_tokens"], call["completion_tokens"]
    return dict(record=call["number"], speaker=call["speaker"], status=status, forwarded=status == "ok",
                intent=answer if status == "ok" else None, api_calls=call["api_calls"],
                prompt_tokens=prompt, completion_tokens=completion, reasoning_tokens=call["reasoning_tokens"],
                tokens=prompt + completion if prompt is not None and completion is not None else None)


def fake_reply(original, messages, script):
    """Return a deterministic leader intent from the visible leader prompt only.

    ``cut:...`` retains the stock scripted cut so dry runs exercise the OWN
    fallback.  Every other script gets a short, non-action leader response;
    the subsequent OWN calls still use the original fake-model behaviour.
    """
    if script.startswith("cut:"):
        return original(messages, script)
    prompt = messages[1]["content"]
    if "You are the mission leader." not in prompt:
        return original(messages, script)
    import ast
    import re
    from collections import defaultdict

    from fake_model import observed_state
    from map_events import cell_key
    import rooms_doors as doors
    import rooms_doors_planning as planning

    observed = observed_state(prompt)
    state = {cell_key(square): items for square, items in observed.items()}
    # A door appears in both adjacent visible room reports.  Reassigning the
    # same parsed contents makes one complete visible board without hidden
    # environment data.
    for raw in re.findall(r"my doors contain (\{[^\n]*\})", prompt):
        for label, items in ast.literal_eval(raw).items():
            spot = re.fullmatch(r"door\[([\d.]+), ([\d.]+)\]", label)
            if spot:
                state[cell_key(tuple(map(float, spot.groups())))] = items
    rows, cols = tuple(int(max(square[index] for square in observed)) + 1 for index in (0, 1))
    boxes, targets = planning.parse(rows, cols, state)
    assigned = planning.best_matching(rows, cols, boxes, targets)
    routes, queues = [], defaultdict(list)
    has_doors = "my doors contain " in prompt
    for order, (box, target) in enumerate(zip(boxes, assigned, strict=True), 1):
        colour, kind, where, _ = box
        room = planning.recipient(rows, cols, box, target) if kind == "door" else where
        occupied = doors.door_text(where) if kind == "door" else None
        chain = ([occupied] if occupied else []) + [doors.square_text(room)]
        while room != target:
            next_room = min(doors.neighbours(rows, cols, room),
                            key=lambda n: (planning.distance(n, target), n))
            if has_doors:
                chain.append(doors.door_text(doors.door_spot(room, next_room)))
            chain.append(doors.square_text(next_room))
            room = next_room
        chain.append("target_" + colour)
        shared = list(dict.fromkeys(stop for stop in chain if stop.startswith("door[")))
        for door in shared:
            queues[door].append((door != occupied, order))
        routes.append((order, colour, chain, shared))
    # The box already on a door has first use. Remaining contenders follow stable box order.
    ranks = {door: {order: i for i, (_, order) in enumerate(sorted(queue), 1)} for door, queue in queues.items()}
    lines = []
    for order, colour, chain, shared in routes:
        lines.append(f"box_{colour} #{order}: " + " -> ".join(chain))
        if shared:
            lines.append("Priority: " + ", ".join(f"{door} #{ranks[door][order]}" for door in shared))
    return "\n".join(lines) or "No visible box route; robots should use their listed local actions."


def intent_round_dispatch(base_round, settings):
    import LLM
    import fake_model
    from limits import OUTPUT_LIMIT, UNUSABLE_REPLY, StopEpisode
    from prompt_env1 import message_construct_func

    class IntentRound(base_round):
        def controlled_intent(self, record, raw_answer):
            """Transform only a usable leader answer; failed leaders retain OWN fallback."""
            generated = record["intent"]
            if settings.intent_mode == "advised" and settings.intent_max_tokens is None:
                return generated
            if not isinstance(generated, str) or not generated.strip():
                count = settings.visible_counter.count(raw_answer) if isinstance(raw_answer, str) else 0
                record.update(control_mode=settings.intent_mode, visible_token_counter=settings.visible_counter.record,
                              generated_visible_tokens=count, forwarded_visible_tokens=0, forwarded=False)
                return generated
            counter = settings.visible_counter
            generated_count = counter.count(generated)
            forwarded = counter.truncate(generated, settings.intent_max_tokens)
            forwarded_count = counter.count(forwarded)
            record.update(control_mode=settings.intent_mode, visible_token_counter=counter.record,
                          generated_visible_tokens=generated_count,
                          forwarded_visible_tokens=forwarded_count,
                          visible_forwarding_truncated=forwarded_count != generated_count)
            if not forwarded.strip():
                record.update(forwarded=False, intent=None, cap_yielded_no_visible_text=True,
                              forwarded_visible_tokens=0)
                return None
            if settings.intent_mode == "withheld":
                record.update(forwarded=False, intent=None, withheld=True, forwarded_visible_tokens=0)
                return None
            if settings.intent_mode == "shuffled":
                donor = select_shuffled_intent(settings.shuffle_entries, self.spec, self.rt.session.model,
                                                self.log["planning_round"])
                if donor is None:
                    # A usable leader plus a malformed/incompatible pool is a
                    # design error, never an unlabelled OWN-control episode.
                    raise ValueError("shuffle pool has no different-map donor for this map")
                foreign, donor_count, repeated, padding = fit_foreign_text(donor["intent"], counter, forwarded_count)
                if counter.count(foreign) != forwarded_count:
                    raise ValueError("shuffle donor could not be matched to the leader visible-token count")
                record.update(intent=foreign, forwarded=True, shuffled_from=dict(
                    map=donor["map"], planning_round=donor["planning_round"],
                    fingerprint=donor["fingerprint"], source_visible_tokens=donor_count,
                    repeated_to_match=repeated, ascii_padding_to_match=padding))
                return foreign
            record["intent"] = forwarded
            return forwarded

        def read_leader_intent(self):
            session = self.rt.session
            # The stock central turn supplies the matched board, executed history, addressing and relay.
            prompt = leader_intent_prompt(self.matched_turn().users[0])
            messages = message_construct_func([prompt], [], "_w_all_dialogue_history")
            before = session.cursor
            self.log["leader_intent"] = None
            try:
                with ExitStack() as stack:
                    # A cut/empty advisory goes straight to OWN. Transport retries retain their own budget.
                    stack.enter_context(patch.object(session, "max_attempts", 1))
                    stack.enter_context(patch.object(LLM, "MAX_REPLY_ATTEMPTS", 1))  # call_usage ledger
                    if session.model == "fake":
                        stack.enter_context(patch.object(fake_model, "reply", partial(fake_reply, fake_model.reply)))
                    session.call(messages, scope={"phase": "leader_intent"})
            except StopEpisode as stop:
                if stop.interrupted or stop.label not in (OUTPUT_LIMIT, UNUSABLE_REPLY):
                    raise
            finally:
                if session.cursor > before:
                    self.log["leader_intent"] = leader_record(session.records[before])
            raw_answer = session.records[before]["response"] if session.cursor > before else None
            return self.controlled_intent(self.log["leader_intent"], raw_answer)

        def initial_turns(self):
            intent = self.read_leader_intent()
            for turn in super().initial_turns():
                turn.users[0] = intent_robot_prompt(turn.users[0], intent)
                yield turn

    def planning_round(runtime, *args, **kwargs):
        cls = IntentRound if runtime.spec.framework == NAME else base_round
        return cls(runtime, *args, **kwargs)

    return planning_round


def _run_with_intent(original, sensitivity_enabled, settings, args, out):
    import board_sizes
    import big_boards_launch
    import horizon
    import matched_protocol as matched
    import run_chen2d as driver
    import storage
    import summarize

    if NAME not in board_sizes.selection(args.frameworks):
        return original(args, out)
    if args.env != "rooms" or args.protocol != "matched" or args.horizon != 5:
        raise ValueError("INTENT requires --env rooms --protocol matched --horizon 5")
    if multiprocessing.get_start_method() != "fork":
        raise ValueError("INTENT needs the fork start method so episode workers inherit the launcher")
    if (out / "sensitivity.json").is_file() and not sensitivity_enabled:
        raise ValueError("This output has a sensitivity setting. Resume with the same setting.")
    if (out / "think_budget.json").is_file() and not hasattr(storage, "_ugrp_think_budget_original_locked"):
        raise ValueError("This output has a reasoning budget. Resume through think_launch.py.")

    # The driver already holds .runner.lock. Check the overlay identity before reusing any episodes.
    source = Path(__file__).resolve()
    marker = out / "intent.json"
    sha = storage.digest(source.read_bytes())
    identity = dict(framework=NAME, writer_framework="OWN", code_version=storage.code_version("rooms"),
                    intent_launch_py_sha256=sha)
    if marker.exists():
        if storage.read_json(marker) != identity:
            raise ValueError("INTENT launcher changed. Use a new output directory.")
    elif (out / "run.json").exists() or (out / "episodes").exists():
        raise ValueError("Existing results have no INTENT marker. Use a new output directory.")
    storage.snapshot(source, out / "source" / source.name, sha)
    storage.write_json(marker, identity)
    install_control_marker(storage, out, settings, sha)
    print(f"intent_launch.py sha256 {sha} (un-hashed overlay)", file=sys.stderr, flush=True)

    # The matched allowlist is inline in the two published validators. Extend it only while
    # selecting and validating specs (including dataclasses.replace during map freezing).
    allowed = (*driver.HMAS2_FRAMEWORKS, NAME)

    def during_admission(function):
        return patch.object(matched, "HMAS2_FRAMEWORKS", allowed)(function)

    stock_writer = driver.Spec.writer_framework.fget

    def writer_framework(spec):
        return "OWN" if spec.framework == NAME else stock_writer(spec)

    def execute():
        # The driver imported its catalog before big_boards_launch registered the extra sizes.
        with (patch.object(driver, "MATCHED_SIZES", board_sizes.MATCHED_SIZES),
              patch.object(driver, "SCALED_ONLY_SIZES", board_sizes.SCALED_ONLY_SIZES),
              patch.object(driver, "HMAS2_FRAMEWORKS", allowed),
              patch.object(driver, "select_specs", during_admission(driver.select_specs)),
              patch.object(driver.Spec, "__post_init__", during_admission(driver.Spec.__post_init__)),
              patch.object(summarize, "validate_horizon", during_admission(summarize.validate_horizon)),
              patch.object(driver.Spec, "writer_framework", property(writer_framework)),
              patch.object(horizon, "PlanningRound", intent_round_dispatch(horizon.PlanningRound, settings))):
            if settings.intent_mode == "shuffled":
                for spec in driver.select_specs(args):
                    if spec.framework == NAME and select_shuffled_intent(settings.shuffle_entries, spec, args.model, 1) is None:
                        raise ValueError("shuffle pool has no foreign same-model/same-size/different-seed donor for an INTENT map")
            return original(args, out)

    sizes = set(board_sizes.selection(args.sizes))
    extended_sizes = set(big_boards_launch.NEW_SIZES) - set(board_sizes.ROOMS_SIZES)
    if extended_sizes & sizes:
        # Run the real board launcher. Its continuation enters the already parsed, locked runner.
        with patch.object(driver, "main", execute):
            if "6x3" in sizes and args.model == "fake":
                # An 18-box board exceeds the scripted door planner's Cartesian-product bound.
                # Matching costs and the first-minimum tie order factor exactly by colour.
                import rooms_doors_planning as planner
                from bigger_n_checks import check_planner
                helper = Path(check_planner.__file__)
                helper_sha = storage.digest(helper.read_bytes())
                storage.snapshot(helper, out / "source" / "bigger_n_checks" / helper.name, helper_sha)
                print(f"6x3 fake matching by colour: {helper.name} sha256 {helper_sha}", file=sys.stderr, flush=True)
                with patch.object(planner, "best_matching", check_planner.matching_by_colour):
                    return big_boards_launch.main()
            return big_boards_launch.main()
    return execute()


def main():
    import far_launch
    import mix_launch
    import sensitivity_launch
    import storage

    settings, rest = split_intent_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *rest]
    flags, rest, _ = sensitivity_launch.split_args(rest)
    sensitivity_enabled = bool(flags.door_priority or flags.receiver_pause or len(rest) != len(sys.argv[1:]))
    stock_mix = mix_launch.main
    with ExitStack() as stack:
        def with_intent(after_install=None):
            def install():
                if after_install is not None:
                    after_install()
                # far_launch has installed its map parser, and mix/obs have set role and board visibility.
                import run_chen2d as driver
                stack.enter_context(patch.object(driver, "SUPPORTED_FRAMEWORKS", (*driver.SUPPORTED_FRAMEWORKS, NAME)))
                stack.enter_context(patch.object(driver, "run", partial(_run_with_intent, driver.run, sensitivity_enabled,
                                                                          settings)))
            return stock_mix(after_install=install)

        stack.enter_context(patch.object(mix_launch, "main", with_intent))
        if sensitivity_enabled:
            # think_launch also guards .runner.lock. On a fresh directory let sensitivity write its
            # marker under the original lock first. The ordinary runner then applies the think guard.
            original_lock = getattr(storage, "_ugrp_think_budget_original_locked", None)
            if original_lock is not None:
                mark = patch.object(storage, "locked", original_lock)(sensitivity_launch._marker)
                stack.enter_context(patch.object(sensitivity_launch, "_marker", mark))
            return sensitivity_launch.main()
        return far_launch.main()


if __name__ == "__main__":
    main()
