"""BoxNet1 rules as an environment of the matched protocol ("rooms").

Rules (Chen's BoxNet1, env1_create.py, unchanged): each robot owns one 1x1 square (a room). Boxes and targets lie inside
squares, any number per square. One action per robot per step: move a box that is in the robot's own square either to an
edge-adjacent square (a door handoff to the neighbour room) or onto a target of the same colour in the robot's own
square (the box and that target are both removed). There is no collision rule and no occupancy limit: several boxes and
targets may share a square, and every action that is in the robot's doable list is executed. A robot can only act on
what is in its own square, so a box starts moving when its holder acts and a neighbour can use it only in the next step.

This module adds nothing to the rules. It names the pieces of the BoxNet1 path that the "rooms" environment shares with
the matched protocol, and holds the wording of the HMAS-2 local check for that path (the authors' BoxNet1 local prompt,
prompt_env1.input_prompt_local_agent_HMAS2_dialogue_func, in the matched H-step list form).
"""
from env1_create import action_from_response, state_update_func, surround_index_func, square_actions
from map_events import agent_at, cell_key

ENV = "rooms"


def cells(rows, cols):
    return tuple((i + .5, j + .5) for i in range(rows) for j in range(cols))


def board_text(rows, cols, state):
    """One line per robot, in board order: the authors' BoxNet1 state_update_func lines."""
    return state_update_func(rows, cols, state, False)


def available_actions(rows, cols, state):
    return {agent_at(cell): square_actions(state[cell_key(cell)], surround_index_func(rows, cols, int(cell[0]), int(cell[1])), False)
            for cell in cells(rows, cols)}


def execute(state, plan):
    """The authors' executor. Returns (feedback, new state, applied actions)."""
    applied = []
    feedback, after = action_from_response(state, plan, applied)
    return feedback, after, applied


# prompt_env1.py:543 (the authors' BoxNet1 HMAS-2 local prompt), first paragraph and the evaluation sentence.
LOCAL_ROLE = ("You're a box-moving agent in a multi-agent system, stationed on a 1x1 square in a grid playground. "
              "You can only interact with objects in your square. Squares are denoted by their center coordinates "
              "(e.g., square[0.5, 0.5]), and actions involve moving boxes to targets or nearby squares, represented by "
              "colors (e.g., move(box_red, target_red)). Each square can contain many targets and boxes.")
LOCAL_QUESTION = ("Please evaluate the given plan. If you agree with it, respond 'I Agree', without any extra words. "
                  "If not, briefly explain your objections to the central planner. Your response:")
# env1-box-arrange.py:155, with the H-step JSON list in place of the single joint object.
REVISION_TAIL = ("\nThis is the feedback from local agents. If you find some errors in your previous plan, try to "
                 "modify it. Otherwise, output the same plan as before. The output should have the same json format "
                 "as above: a JSON list of at most {horizon} joint entries, one for each of the next {horizon} steps "
                 "in execution order, each like {{Agent[0.5, 0.5]:move(box_blue, square[0.5, 1.5]), "
                 "Agent[1.5, 0.5]:move...}}. Do not explain, just directly output the json list. Your response:")
