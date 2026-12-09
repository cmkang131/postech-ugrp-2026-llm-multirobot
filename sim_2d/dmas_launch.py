"""Matched room DMAS, composed with far_launch. All runner changes are process-local."""
import json
import multiprocessing
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from unittest.mock import patch

import fake_model
import horizon
import matched_protocol as matched
from limits import StopEpisode
from plan_parse import cut_reply_prefix
from prompt_env1 import OWN_DIALOGUE
from storage import digest, read_json, snapshot, write_json


# env1-box-arrange.py starts at zero, tests count_round <= 3, then increments.
MAX_PASSES = 4
AGREE = "EXECUTE"
CONTINUE = "PROCEED"
LATEST = "Latest proposed joint plan: "
DIALOGUE = "Dialogue so far in this planning round:"
TERMINAL = re.compile(r"(?<!\S)(EXECUTE|PROCEED)\Z")
# An attempted JSON replacement must parse before its marker can approve it.
# A reference to Agent[row, col] in an ordinary spoken assent is fine.
CONTAINER = re.compile(r"\{|(?<!\w)\[|```")
INSTRUCTION = (
    "Assume the earlier entries have been executed. Propose or amend the complete joint list for all robots. "
    "End with PROCEED to continue discussion. To approve the latest joint list, end with EXECUTE on its own "
    "line. You may send EXECUTE alone if a plan is already on the table. Every robot must approve the same "
    "plan in one pass. After four passes the latest proposal is used. If asked to repair, give the revised list."
)


def split_reply(reply):
    text = reply.strip()
    marker = TERMINAL.search(text)
    return (text[:marker.start()].rstrip(), marker[0]) if marker else (text, None)


def plan_key(entries):
    # Dict equality ignores order. Door contention is resolved in issued action order.
    return json.dumps(entries, separators=(",", ":"))


class Agreement:
    def __init__(self, robots):
        self.robots = frozenset(robots)
        self.plan = None
        self._key = None
        self.votes = set()

    def start_pass(self):
        self.votes.clear()

    def submit(self, speaker, entries, agrees):
        if entries is not None:
            key = plan_key(entries)
            if key != self._key:
                self.votes.clear()
            self.plan, self._key = entries, key
        if agrees and self.plan is not None:
            self.votes.add(speaker)
        else:
            self.votes.discard(speaker)

    @property
    def unanimous(self):
        return self.plan is not None and self.votes == self.robots


@dataclass
class DialogueTurn(horizon.Turn):
    marker: str | None = None
    agrees: bool = False
    check: dict | None = None
    disposition: str | None = None


def dialogue_prefix(reply, *args, **kwargs):
    # A provider length stop can follow a complete proposal and its marker.
    # Only completed list entries survive a length stop, never an approval.
    return cut_reply_prefix(split_reply(reply)[0], *args, **kwargs)


class DialogueRound(horizon.PlanningRound):
    def dialogue_turn(self, speaker):
        spec, rt = self.spec, self.rt
        notice = rt.address(speaker, "dialogue")
        prompt = matched.build_prompt(
            spec.rows, spec.cols, rt.state, self.history[0], self.history[1],
            horizon=spec.horizon, history_method=self.method, history_window=spec.history_window,
            state_position=spec.state_position, announcement=notice, returned_only=self.returned_only,
            dropoff_rule=spec.dropoff_rule, plan_note=spec.plan_note, failed_writer=spec.failed_writer,
            env=spec.prompt_env, capacity=spec.handoff_capacity or 1,
        )
        prompt = rt.relay.insert(prompt, speaker, "dialogue")
        # Edit only the matched writer's two output slots. Board, executed history,
        # relative position, horizon instruction and joint action shape stay shared.
        prompt = prompt.replace(matched.FORMAT, INSTRUCTION, 1)
        discussion = (f"You are {speaker}.\n{DIALOGUE}\n{self.dialogue}"
                      f"{LATEST}{json.dumps(self.agreement.plan)}")
        prompt = prompt.replace(OWN_DIALOGUE + "{}", discussion, 1)
        return DialogueTurn(speaker, [prompt], members=tuple(rt.robots), initial_peers="{}")

    def ask(self, turn, *, repair=False):
        with patch.object(horizon, "cut_reply_prefix", dialogue_prefix):
            return super().ask(turn, repair=repair)

    def check_first(self, turn, *, repair=False):
        raw = turn.replies[-1]
        body, turn.marker = split_reply(raw)
        vote = turn.marker == AGREE and turn.salvaged_steps is None
        if not repair and self.agreement.plan is not None and not CONTAINER.search(body):
            turn.agrees = vote
            return
        # Attribute shape/feasibility and lenient rescues to the actual proposal
        # while its call is current. Preserve the wire reply in repair conversations.
        turn.replies[-1] = body
        try:
            entries = super().check_first(turn, repair=repair)
        finally:
            turn.replies[-1] = raw
        turn.agrees = vote and entries is not None
        return entries

    def block_writer(self, turn):
        if self.negotiating:
            turn.disposition = "block"
        else:
            super().block_writer(turn)

    def drop_writer(self, turn):
        if self.negotiating:
            turn.disposition = "drop"
        else:
            super().drop_writer(turn)

    def speak(self, speaker, sweep):
        turn = self.dialogue_turn(speaker)
        session = self.rt.session
        previous = session.cursor
        try:
            self.read_writer(turn)
        except StopEpisode as stop:
            self.log["dialogue_stop"] = stop.label
            raise
        finally:
            if session.cursor > previous:
                call = session.records[previous]
                turn.call = call["number"]
                # Only the selected proposal and its repairs belong to the joint
                # writer's checks. Keep each earlier assessment with its dialogue turn.
                turn.check = self.log["checks"].pop() if self.log["checks"] else None
                row = {"call": turn.call, "speaker": speaker, "pass": sweep, "marker": turn.marker,
                       "proposed": turn.entries is not None, "agrees": turn.agrees}
                if turn.check:
                    row["check"] = turn.check
                if call["failure"]:
                    row["failure"] = call["failure"]
                self.log["dialogue_trace"].append(row)
                self.log["dialogue_turns"] += 1
                spoken = call["response"] if call["response"] is not None else "[No usable reply]"
                self.dialogue += f"[{speaker}: {spoken}]\n\n"
                self.rt.finish_dialogue_turn()
        return turn

    def discuss(self):
        self.agreement = Agreement(self.rt.robots)
        self.negotiating = True
        self.log.update(dialogue_turns=0, dialogue_trace=[], dialogue_stop="pass limit")
        selected = None
        for sweep in range(1, MAX_PASSES + 1):
            self.rt.set_round(sweep)
            self.agreement.start_pass()
            for speaker in self.rt.robots:  # Episode.robots is row-major, including idle robots.
                last = self.speak(speaker, sweep)
                self.agreement.submit(speaker, last.entries, last.agrees)
                if last.entries is not None:
                    selected = last
                elif selected and last.check and last.check["status"] == "parse failure":
                    self.log["dmas_unparsable_overwrites_prevented"] += 1
                self.log["dialogue_trace"][-1]["latest_proposal_call"] = selected.call if selected else None
            if self.agreement.unanimous:
                self.log["dialogue_stop"] = "unanimous"
                break

        self.negotiating = False
        writer = selected or last
        self.turns = {writer.speaker: writer}
        self.log.update(final_call=writer.call, final_speaker=writer.speaker,
                        final_submission_call=selected.call if selected else None)
        if writer.check:
            self.log["checks"].append(writer.check)
        # Without a proposal, apply CMAS's failure policy to the last joint writer.
        # A failed speaking turn cannot withdraw another robot's existing proposal.
        if writer.disposition == "block":
            self.block_writer(writer)
        elif writer.disposition == "drop":
            self.drop_writer(writer)
        # PlanningRound.propose now runs the shared two-repair loop exactly once.


def fake_reply(original, messages, script):
    reply = original(messages, script)
    prompt = messages[1]["content"]
    if len(messages) != 2 or DIALOGUE not in prompt or script not in ("correct", "wrong", "endless", "repair"):
        return reply
    # The offline speaker independently computes a CMAS list from the public
    # prompt and approves only an identical proposal displayed to it.
    visible = json.loads(prompt.rsplit("\n" + LATEST, 1)[1].splitlines()[0])
    if script != "endless" and plan_key(json.loads(reply)) == plan_key(visible):
        return AGREE
    return reply + "\n" + CONTINUE


def is_matched_dmas(spec):
    return spec.framework == "DMAS" and spec.protocol == "matched" and spec.env == "rooms"


def run_with_dialogue(original, args, out):
    import run_chen2d as driver
    if args.env != "rooms" or args.protocol != "matched" or "DMAS" not in driver.selection(args.frameworks):
        return original(args, out)

    # Both validators use the same tuple to extend the hard-coded matched
    # allowlist. Widen it only for admission. DMAS is never dispatched as HMAS-2.
    allowed = (*matched.HMAS2_FRAMEWORKS, "DMAS")
    validate = driver.Spec.__post_init__

    def validate_spec(spec):
        if is_matched_dmas(spec):
            with patch.object(matched, "HMAS2_FRAMEWORKS", allowed):
                return validate(spec)
        return validate(spec)

    base_round = horizon.PlanningRound

    def planning_round(runtime, *round_args):
        cls = DialogueRound if is_matched_dmas(runtime.spec) else base_round
        return cls(runtime, *round_args)

    source = Path(__file__).resolve()
    sha = digest(source.read_bytes())
    marker = out / "dmas_matched.json"
    config = dict(framework="DMAS", protocol="matched", agreement_marker=AGREE, max_dialogue_passes=MAX_PASSES,
                  dmas_launch_py_sha256=sha)
    if marker.exists() and read_json(marker) != config:
        raise ValueError("Matched DMAS launcher changed. Use a new output directory.")
    snapshot(source, out / "source" / source.name, sha)
    write_json(marker, config)
    # Forked episode workers inherit the local admission, negotiation and fake-model hooks.
    pool = partial(driver.ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    with (patch.object(driver, "HMAS2_FRAMEWORKS", allowed), patch.object(driver.Spec, "__post_init__", validate_spec),
          patch.object(horizon, "PlanningRound", planning_round), patch.object(driver, "ProcessPoolExecutor", pool),
          patch.object(fake_model, "reply", partial(fake_reply, fake_model.reply))):
        return original(args, out)


def main():
    import far_launch
    import mix_launch

    def install():
        # far_launch installs the map selector before run_chen2d binds its imports.
        import run_chen2d
        run_chen2d.run = partial(run_with_dialogue, run_chen2d.run)

    with patch.object(mix_launch, "main", partial(mix_launch.main, after_install=install)):
        far_launch.main()


if __name__ == "__main__":
    main()
