#!/usr/bin/env python3
"""Real-robot communication-architecture experiment: CMAS (one central call writes the joint plan) vs OWN
(each robot calls the model in turn and writes only its own list, seeing the earlier robots' lists).

Prompt framing is copied verbatim from the rooms benchmark used in the paper
(claude-work/20261127-colab/run/ugrp-b1h/matched_protocol.py sha256 8b915109cd8572c6..., JOINT_WRITER / OWN_WRITER /
OWN_DIALOGUE / JOINT_FORMAT / OWN_FORMAT / FORMAT / BREVITY), with the grid board replaced by a 1xN room line.

Task: one red cube starts in room 1. Robot i works only in room i. Signs (AprilTag 36h11 or ArUco DICT_4X4_50) mark places:
  default 2 robots (--sign-ids 11,12): sign11 = handover room1|room2, sign12 = final destination (room 2 far end)
  default 3 robots (--sign-ids 11,12,13): sign11 = handover 1|2, sign12 = handover 2|3, sign13 = final destination
  custom AprilTag 36h11 example: --sign-ids 0,1 --marker-dict apriltag36h11 (or default --marker-dict auto)
A robot can act on the cube when it lies in its room start, or at the sign on its left/right room boundary.
One action = one physical skill:  carry(box_red, signNN)  ->
  - green_room backend (default): green_room_skill.py pick-and-sign-place (or pick-and-door-place with --skill-mode door)
  - act backend (legacy fallback): scripts/real_skill_test.py place --after-pick
No overhead camera is used anywhere.

Faults (--fault):
  none
  drop_r2      : planning round 1, the link to robot 2 is down. CMAS: the leader's command for r2 is lost, r2 idles.
                 OWN: r2 still plans and acts on its own list, but its list is not delivered to the later robots.
  order_change : after the first executed action the order changes: the cube's destination becomes the previous
                 boundary sign (3 robots: sign3 -> sign2, 2 robots: sign2 -> sign1). The rest of the current plan
                 is discarded and a new planning round announces the change (as the rooms benchmark's order change).

  python3 run_real_comm_exp.py --check-nim
  python3 run_real_comm_exp.py --mode cmas --robots ras1,ras2 --planner replay --dry-run
  python3 run_real_comm_exp.py --mode cmas --robots ras1,ras2 --sign-ids 0,1 --marker-dict apriltag36h11 --dry-run
  python3 run_real_comm_exp.py --mode own  --robots ras1,ras2,ugrp1 --planner nemotron --fault order_change --dry-run
  python3 run_real_comm_exp.py --mode cmas --robots ras1,ras2 --planner nemotron --skill-backend green_room --skill-mode sign
  python3 run_real_comm_exp.py --aggregate runs/comm_exp        # rebuild comparison_table.md over all trials

The API key (~/.config/nvidia/api_key) is read per request and never printed, logged or stored.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

KIT = Path(__file__).resolve().parent
def _find_repo_root() -> str:
    for cand in (KIT, *KIT.parents):
        if (cand / 'real_robot').is_dir():
            return str(cand)
    return str(KIT.parents[1] if len(KIT.parents) > 1 else Path.cwd())


REPO_DEFAULT = Path(os.environ.get('UGRP_REPO_ROOT', _find_repo_root()))
EXPECTED_SHA = 'b46421034'
EXPECTED_SHAS = ('b46421034', 'fedb4c244')
MODEL_DEFAULT = os.environ.get('UGRP_ACT_MODEL', str(Path.home() / 'models/solo-act-model-wide1-histmask-seg-step8000/actor'))
ACTOR_PY_DEFAULT = os.environ.get('UGRP_ACTOR_PYTHON', sys.executable)
SSH_CFG = Path(os.environ.get('UGRP_SSH_CONFIG', str(Path.home() / '.ssh/ugrp_robots.conf')))
NIM_URL = 'https://integrate.api.nvidia.com/v1/chat/completions'
NIM_MODEL_DEFAULT = 'nvidia/nemotron-3.5-super-vl-120b-a12b'   # fastest live NIM model (~0.31s vs ~0.44s nano on Dec 30)
KEY_FILE = Path.home() / '.config/nvidia/api_key'
BATTERY_MIN_MV = 6850            # Dec 23 green-room cutoff: below 6.85 V stop to prevent Li-ion sag / SD corruption
GREEN_ROOM_SKILL = KIT / 'green_room_skill.py'
GREEN_ROOM_CONFIGS = {
    'ras1': 'ras1_green_20261223.json',
    'ras2': 'ras2_green_oof_v2.json',
    'ugrp1': 'ugrp1_exp.json',
}
HORIZON = 3                      # steps per planning round; a 2-room chain needs 2 actions, 3-room 3
MAX_ROUNDS = 6
MAX_CALLS = 30
# Proven settings of the ras1 survey pick (guide 2026-12-08) + opt-in align speed knobs of 4b7f622c9 (settle 2, batch 2)
SKILL_ENV = {'UGRP_SURVEY_LOOK_DOWN': '1', 'UGRP_SURVEY_FAR_HANDOVER': '1', 'UGRP_FACE_ALIGN_TARGET_M': '0.198',
             'UGRP_FACE_ALIGN_CX_TARGET': '305.0', 'UGRP_FACE_ALIGN_CX_TOL_PX': '14.0', 'UGRP_SEG5_SIM_RIM': '1',
             'UGRP_FACE_ALIGN_SETTLE_TICKS': '2', 'UGRP_FACE_ALIGN_BATCH_FRAMES': '2'}

# ---- verbatim from matched_protocol.py (paper framing) ------------------------------------------------------------
STATE_HEADING = "Current board and doable actions:"
HISTORY_HEADING = "Earlier executed state and action pairs:"
BREVITY = "Respond concisely."
JOINT_WRITER = "Write a joint entry for every step, choosing the actions of all robots."
OWN_WRITER = "Write an individual entry for every step, choosing only the action of {speaker}."
FORMAT = "Assume the earlier entries have been executed. Return only the list."
JOINT_FORMAT = "Each list entry is a joint object mapping acting Agent[row, col] names to action strings. Use {} for an idle step."
OWN_FORMAT = "Each list entry is your own action string or the JSON literal null for a wait."
OWN_DIALOGUE = "Earlier robots' lists in this planning round: "
# ---- room-line adaptation (only the board/task words change) ---------------------------------------------------------
GOAL = "Deliver the box to its destination sign."
TASK = ("Robots stand in a line of rooms; each robot works only inside its own room. A robot can carry a box that lies in "
        "its room (its start area or a sign on its room boundary) to a sign on its own room boundary or inside its room. "
        "Signs between two rooms are handover places where the next robot can pick the box up.")
ACTION_EXAMPLES = "Example actions are carry(box_red, sign11) and carry(box_red, sign12)."


def agent(i):
    """Agent[row, col] name of robot i (0-based) in the 1xN room line, as the paper's grid names."""
    return f"Agent[0.5, {i + 0.5}]"


class World:
    """Abstract state of the room line; the physical truth is what the robots/operator report after each skill."""

    def __init__(self, robots, sign_ids=None):
        self.robots = list(robots)
        n = len(robots)
        self.n = n
        self.sign_ids = list(sign_ids) if sign_ids is not None else [11 + k for k in range(n)]
        if len(self.sign_ids) != n or len(set(self.sign_ids)) != n or any(s < 0 for s in self.sign_ids):
            raise ValueError(f'sign_ids must be {n} distinct non-negative ints, got {self.sign_ids}')
        self.signs = [f'sign{sid}' for sid in self.sign_ids]
        self.box = 'room1_start'
        self.target = self.signs[-1]
        self.delivered = False
        self.wrong = 0

    def sign_index(self, place):
        """0 for room1_start, 1..n for boundary/destination signs[0..n-1]."""
        if place == 'room1_start':
            return 0
        return self.signs.index(place) + 1

    def places(self, i):
        """Places robot i (0-based) can reach: its start area (robot 0 only), left and right boundary signs."""
        p = []
        if i == 0:
            p.append('room1_start')
        if i > 0:
            p.append(self.signs[i - 1])           # left boundary sign
        p.append(self.signs[i])                   # right boundary (or final for the last robot)
        return p

    def doable(self, i):
        if self.delivered or self.box not in self.places(i):
            return []
        return [f'carry(box_red, {s})' for s in self.places(i) if s.startswith('sign') and s != self.box]

    def board(self):
        lines = [f"Box box_red is at {self.box}. Its destination is {self.target}."]
        for i, r in enumerate(self.robots):
            lines.append(f"{agent(i)} ({r}) is in room{i + 1}; it reaches {self.places(i)}; doable: {self.doable(i)}")
        return "\n".join(lines)

    def apply(self, action):
        m = re.fullmatch(r'carry\(box_red, (sign\d+)\)', action.strip())
        self.box = m.group(1)
        if self.box == self.target:
            self.delivered = True


def build_prompt(world, history, mode, speaker=None, earlier=None, announcement=''):
    """Same layout as matched_protocol.prompt_text: goal+task+example, board, history, writer, peer lists, shape."""
    examples = (f"Example actions are carry(box_red, {world.signs[0]}) and carry(box_red, {world.signs[1]})."
                if len(world.signs) >= 2 else ACTION_EXAMPLES)
    intro = "\n".join([GOAL, TASK, examples]) + "\n\n"
    board = (announcement + "\n" if announcement else "") + STATE_HEADING + "\n" + world.board()
    hist = HISTORY_HEADING + "\n" + (json.dumps(history) if history else "[]")
    writer = JOINT_WRITER if mode == 'cmas' else OWN_WRITER.format(speaker=speaker)
    writer += "\n" + OWN_DIALOGUE + json.dumps(earlier or {})
    shape = OWN_FORMAT if mode == 'own' else JOINT_FORMAT
    out = [writer, f"Return a JSON list for the next {HORIZON} steps in execution order.", shape, FORMAT, BREVITY]
    return intro + board + "\n" + hist + "\n" + "\n".join(out)


def parse_list(text):
    """First JSON list in the reply (reasoning text before it is ignored); None if unreadable."""
    text = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)
    starts = [m.start() for m in re.finditer(r'\[', text)]
    for s in starts:
        depth = 0
        for j in range(s, len(text)):
            depth += text[j] == '['
            depth -= text[j] == ']'
            if depth == 0:
                try:
                    v = json.loads(text[s:j + 1])
                    if isinstance(v, list):
                        return v
                except json.JSONDecodeError:
                    pass
                break
    return None


# ---- planners ------------------------------------------------------------------------------------------------------
class ReplayPlanner:
    """Deterministic exact plan: move the box one room towards the destination per step (what a correct model writes)."""
    name = 'replay'

    def _chain(self, world):
        box, steps = world.box, []
        pos = world.sign_index(box)                                     # boundary index the box sits on (0..n)
        tgt = world.sign_index(world.target)
        sim = box
        while sim != world.target and len(steps) < HORIZON:
            i = pos if sim == 'room1_start' or pos < tgt else pos - 1   # robot whose room holds the box, moving right/left
            nxt = pos + 1 if pos < tgt else pos - 1
            if sim == 'room1_start':
                nxt, i = 1, 0
            dest = world.signs[nxt - 1]
            steps.append((i, f'carry(box_red, {dest})'))
            pos, sim = nxt, dest
        return steps

    def call(self, prompt, mode, world, speaker_idx=None):
        steps = self._chain(world)
        if mode == 'cmas':
            plan = [{agent(i): a} for i, a in steps]
        else:
            plan = [a if i == speaker_idx else None for i, a in steps]
        text = json.dumps(plan)
        return {'text': text, 'prompt_tokens': len(prompt) // 4, 'completion_tokens': len(text) // 4,
                'tokens_estimated': True, 'latency_s': 0.0, 'http_status': None}


class NemotronPlanner:
    name = 'nemotron'

    def __init__(self, model, thinking, max_tokens):
        self.model, self.thinking, self.max_tokens = model, thinking, max_tokens
        if not KEY_FILE.exists() or not KEY_FILE.read_text().strip():
            raise SystemExit(f'--planner nemotron needs a non-empty {KEY_FILE}')

    def call(self, prompt, mode, world, speaker_idx=None):
        body = {'model': self.model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.0,
                'max_tokens': self.max_tokens, 'chat_template_kwargs': {'enable_thinking': self.thinking}}
        data = json.dumps(body).encode()
        t0, last = time.monotonic(), None
        for attempt in range(6):
            req = urllib.request.Request(NIM_URL, data=data, method='POST', headers={
                'Content-Type': 'application/json', 'Accept': 'application/json',
                'Authorization': 'Bearer ' + KEY_FILE.read_text().strip()})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    j = json.loads(r.read())
                msg = j['choices'][0]['message']
                u = j.get('usage') or {}
                return {'text': msg.get('content') or '', 'prompt_tokens': u.get('prompt_tokens'),
                        'completion_tokens': u.get('completion_tokens'), 'tokens_estimated': False,
                        'latency_s': round(time.monotonic() - t0, 2), 'http_status': 200, 'attempts': attempt + 1,
                        'finish_reason': j['choices'][0].get('finish_reason')}
            except urllib.error.HTTPError as e:
                last = e.code
                if e.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError) as e:
                last = type(e).__name__
            time.sleep(min(30, 2 ** attempt))
        return {'text': '', 'prompt_tokens': 0, 'completion_tokens': 0, 'tokens_estimated': False,
                'latency_s': round(time.monotonic() - t0, 2), 'http_status': last, 'error': 'transport'}


def resolve_calibration(config_dir, robot, skill_backend, config_variant=''):
    """Select robot calibration JSON: Dec 23 green-room configs for green_room backend, legacy *_exp.json for act."""
    if skill_backend == 'green_room' and robot in GREEN_ROOM_CONFIGS:
        return config_dir / GREEN_ROOM_CONFIGS[robot]
    return config_dir / f'{robot}_exp{config_variant}.json'


def check_nim(model):
    """Quick live NVIDIA NIM healthcheck (1 tiny JSON prompt). Never prints or logs the API key."""
    if not KEY_FILE.exists() or not KEY_FILE.read_text().strip():
        print(json.dumps({
            'ok': False, 'model': model, 'http_status': None, 'latency_s': 0.0,
            'prompt_tokens': 0, 'completion_tokens': 0, 'error': 'missing_api_key',
        }))
        return 1
    body = {
        'model': model,
        'messages': [{'role': 'user', 'content': 'Return only JSON: {"ok": true}'}],
        'temperature': 0.0,
        'max_tokens': 32,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    data = json.dumps(body).encode()
    t0 = time.monotonic()
    req = urllib.request.Request(NIM_URL, data=data, method='POST', headers={
        'Content-Type': 'application/json', 'Accept': 'application/json',
        'Authorization': 'Bearer ' + KEY_FILE.read_text().strip(),
    })
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            status = getattr(r, 'status', 200)
            j = json.loads(r.read())
        u = j.get('usage') or {}
        out = {
            'ok': status == 200,
            'model': model,
            'http_status': status,
            'latency_s': round(time.monotonic() - t0, 3),
            'prompt_tokens': u.get('prompt_tokens') or 0,
            'completion_tokens': u.get('completion_tokens') or 0,
        }
        print(json.dumps(out))
        return 0 if status == 200 else 1
    except urllib.error.HTTPError as e:
        print(json.dumps({
            'ok': False, 'model': model, 'http_status': e.code,
            'latency_s': round(time.monotonic() - t0, 3),
            'prompt_tokens': 0, 'completion_tokens': 0,
        }))
        return 1
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
        print(json.dumps({
            'ok': False, 'model': model, 'http_status': None,
            'latency_s': round(time.monotonic() - t0, 3),
            'prompt_tokens': 0, 'completion_tokens': 0, 'error': type(e).__name__,
        }))
        return 1


# ---- robot side -----------------------------------------------------------------------------------------------------
def ssh(host, cmd, timeout=25, stdin=None):
    return subprocess.run(['ssh', '-F', str(SSH_CFG), '-o', 'ConnectTimeout=4', '-o', 'BatchMode=yes', host, cmd],
                          input=stdin, capture_output=True, text=True, timeout=timeout)


class RealExecutor:
    def __init__(self, a, log):
        self.a, self.log = a, log
        self.hosts = dict(kv.split('=', 1) for kv in a.hosts.split(',')) if a.hosts else {}

    def preflight(self, robot):
        """Battery gate (read-only I2C, pi_check.py) + server running. Returns (ok, info)."""
        p = ssh(robot, 'python3 -', stdin=(self.a.repo / 'real_robot/pi_check.py').read_text(), timeout=40)
        try:
            d = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:
            return False, {'error': 'pi_check failed', 'stderr': p.stderr[-200:]}
        mv = (d.get('battery') or {}).get('mv')
        srv = ssh(robot, 'pgrep -af scripts/masterpi_robot_server.py | grep -v pgrep || true').stdout.strip()
        info = {'battery_mv': mv, 'server': srv[:300], 'video': (d.get('camera') or {}).get('devices', [])[:2]}
        if mv is None or mv < BATTERY_MIN_MV:
            return False, dict(info, error=f'battery {mv} mV < {BATTERY_MIN_MV}')
        if not srv:
            return False, dict(info, error='masterpi_robot_server.py not running (start it, see playbook)')
        return True, info

    def restart_server(self, robot):
        """Stop-first restart: SIGINT the running server, start it again with its own argv. No motion."""
        cmd = ('pid=$(pgrep -f scripts/masterpi_robot_server.py | head -1); [ -z "$pid" ] && exit 3; '
               'argv=$(tr "\\0" " " < /proc/$pid/cmdline); cwd=$(readlink /proc/$pid/cwd); kill -INT $pid; '
               'for i in 1 2 3 4 5 6; do kill -0 $pid 2>/dev/null || break; sleep 0.5; done; kill -0 $pid 2>/dev/null && kill $pid; '
               'cd "$cwd" && (nohup $argv >/dev/null 2>&1 &) ; sleep 2; pgrep -af scripts/masterpi_robot_server.py | grep -v pgrep')
        p = ssh(robot, cmd, timeout=30)
        return p.returncode == 0, p.stdout.strip()[:300]

    def host_of(self, robot):
        if robot in self.hosts:
            return self.hosts[robot]
        for block in SSH_CFG.read_text().split('Host ')[1:]:
            lines = block.split('\n')
            if lines[0].strip() == robot:
                for l in lines:
                    if l.strip().startswith('HostName'):
                        return l.split()[1]
        raise SystemExit(f'no host for {robot}; pass --hosts {robot}=<ip>')

    def command(self, robot, sign, out_dir):
        a = self.a
        cfg = resolve_calibration(a.config_dir, robot, a.skill_backend, a.config_variant)
        host = self.host_of(robot) if not a.dry_run else f'<{robot}-host>'
        if a.skill_backend == 'green_room':
            subcmd = 'pick-and-sign-place' if a.skill_mode == 'sign' else 'pick-and-door-place'
            argv = [
                sys.executable, str(GREEN_ROOM_SKILL), subcmd,
                '--rig', robot,
                '--host', host,
                '--ssh-target', robot,
                '--ssh-config', str(SSH_CFG),
                '--calibration', str(cfg),
                '--repo-root', str(a.repo),
                '--sign', str(sign),
                '--marker-dict', a.marker_dict,
                '--out-dir', str(out_dir),
                '--min-battery-mv', str(BATTERY_MIN_MV),
                '--cap-s', str(a.cap_s),
            ]
            if a.dry_run:
                argv.append('--dry-run')
            return argv
        argv = [sys.executable, str(a.repo / 'scripts/real_skill_test.py'), 'place', '--side', 'real',
                '--host', host, '--calibration', str(cfg),
                '--sign', str(sign), '--kind', 'red', '--after-pick', '--model', a.model, '--actor-python', a.actor_python,
                '--actor-threads', '2', '--cap-s', str(a.cap_s), '--out', str(out_dir)]
        return argv

    def run(self, robot, action, out_dir):
        sign = int(re.search(r'sign(\d+)', action).group(1))
        argv = self.command(robot, sign, out_dir)
        if self.a.skill_backend == 'act':
            env_txt = ' '.join(f'{k}={v}' for k, v in SKILL_ENV.items())
            cmd_str = env_txt + ' ' + shlex.join(argv)
        else:
            cmd_str = shlex.join(argv)
        self.log('skill_command', robot=robot, action=action, backend=self.a.skill_backend,
                 skill_mode=self.a.skill_mode, cmd=cmd_str)
        if self.a.dry_run:
            return {'ok': True, 'dry_run': True, 'frames': 0}
        ok, info = self.preflight(robot)
        self.log('preflight', robot=robot, ok=ok, **info)
        if not ok:
            return {'ok': False, 'error': info.get('error'), 'abort': True}
        if self.a.restart_server:
            rok, txt = self.restart_server(robot)
            self.log('server_restart', robot=robot, ok=rok, server=txt)
        t0 = time.monotonic()
        if self.a.skill_backend == 'act':
            p = subprocess.run(argv, cwd=self.a.repo, env=dict(os.environ, **SKILL_ENV))
        else:
            p = subprocess.run(argv, cwd=KIT)
        summ = {}
        if (out_dir / 'summary.json').exists():
            summ = json.loads((out_dir / 'summary.json').read_text())
        frames = sorted(glob.glob(str(out_dir / 'rgb' / '*.jpg'))) or sorted(glob.glob(str(out_dir / '*.jpg')))
        if frames:
            shutil.copy(frames[-1], out_dir.parent / f'{out_dir.name}_last_frame.jpg')
        res = {'rc': p.returncode, 'wall_s': round(time.monotonic() - t0, 1), 'finished': summ.get('finished'),
               'abort_reason': summ.get('abort_reason'), 'frames': len(frames),
               'last_frame': str(out_dir.parent / f'{out_dir.name}_last_frame.jpg') if frames else None}
        # ground truth = the operator (no overhead camera); per real_robot/SKILL_TESTS.md
        if self.a.operator_auto:
            res['ok'] = bool(summ.get('finished')) and not summ.get('abort_reason') and p.returncode == 0
            res['judged_by'] = 'summary_auto'
        else:
            ans = input(f'[{robot}] {action}: is the red box now resting at sign{sign} zone? [y/n/q] ').strip().lower()
            if ans == 'q':
                res.update(ok=False, abort=True, judged_by='operator')
            else:
                res.update(ok=ans == 'y', judged_by='operator')
        return res


# ---- trial loop -----------------------------------------------------------------------------------------------------
def run_trial(a):
    robots = a.robots.split(',')
    stamp = time.strftime('%Y%m%dT%H%M%S')
    tid = f"{stamp}_{a.mode}_{len(robots)}r_{a.fault}_{a.planner}{'_dry' if a.dry_run else ''}"
    tdir = a.out / tid
    tdir.mkdir(parents=True, exist_ok=True)
    ev = open(tdir / 'events.jsonl', 'w')
    t_start = time.monotonic()

    def log(kind, **kw):
        row = {'t': round(time.monotonic() - t_start, 3), 'event': kind, **kw}
        ev.write(json.dumps(row, default=str) + '\n')
        ev.flush()

    sha = subprocess.run(['git', '-C', str(a.repo), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(a.repo), 'status', '--porcelain'], capture_output=True, text=True).stdout.strip()
    if not any(sha.startswith(s) for s in EXPECTED_SHAS) and not a.dry_run:
        raise SystemExit(f'repo at {sha}, expected one of {EXPECTED_SHAS} (pass --allow-sha to override)') if not a.allow_sha else None
    log('trial_start', trial=tid, mode=a.mode, robots=robots, fault=a.fault, planner=a.planner, dry_run=a.dry_run,
        skill_backend=a.skill_backend, skill_mode=a.skill_mode, marker_dict=a.marker_dict, sign_ids=a.parsed_sign_ids,
        battery_min_mv=BATTERY_MIN_MV,
        repo_sha=sha, repo_dirty=bool(dirty), horizon=HORIZON,
        skill_env=SKILL_ENV if a.skill_backend == 'act' else {},
        config_variant=a.config_variant or 'unified', model=a.nim_model if a.planner == 'nemotron' else None)

    world = World(robots, sign_ids=a.parsed_sign_ids)
    planner = ReplayPlanner() if a.planner == 'replay' else NemotronPlanner(a.nim_model, a.thinking, a.max_tokens)
    execu = RealExecutor(a, log)
    history, m = [], {'llm_calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'tokens_estimated': a.planner == 'replay',
                      'handovers': 0, 'actions_executed': 0, 'actions_failed': 0, 'invalid_entries': 0, 'unreadable': 0,
                      'rounds': 0, 'fault_events': 0, 'llm_latency_s': 0.0, 'skill_wall_s': 0.0}
    announcement, order_changed, aborted = '', False, None
    for rnd in range(1, MAX_ROUNDS + 1):
        if world.delivered or m['llm_calls'] >= MAX_CALLS:
            break
        m['rounds'] = rnd
        link_down = a.fault == 'drop_r2' and rnd == 1 and len(robots) >= 2
        # ---- planning ----
        joint = []      # list of {robot_idx: action}
        if a.mode == 'cmas':
            prompt = build_prompt(world, history, 'cmas', announcement=announcement)
            r = planner.call(prompt, 'cmas', world)
            _meter(m, r)
            plan = parse_list(r['text'])
            log('llm_call', round=rnd, role='leader', prompt=prompt, reply=r['text'],
                **{k: v for k, v in r.items() if k != 'text'})
            if plan is None:
                m['unreadable'] += 1
                plan = []
            for entry in plan:
                step = {}
                if isinstance(entry, dict):
                    for name, act in entry.items():
                        idx = next((i for i in range(len(robots)) if agent(i) == name or robots[i] == name), None)
                        if idx is not None and isinstance(act, str):
                            step[idx] = act
                joint.append(step)
            if link_down:
                for step in joint:
                    if 1 in step:
                        log('fault', round=rnd, fault_kind='drop_r2', lost_command=step.pop(1), robot=robots[1])
                        m['fault_events'] += 1
        else:
            earlier, lists = {}, {}
            for i, rb in enumerate(robots):
                prompt = build_prompt(world, history, 'own', speaker=agent(i), earlier=earlier, announcement=announcement)
                r = planner.call(prompt, 'own', world, speaker_idx=i)
                _meter(m, r)
                own = parse_list(r['text'])
                log('llm_call', round=rnd, role=rb, prompt=prompt, reply=r['text'],
                    **{k: v for k, v in r.items() if k != 'text'})
                if own is None:
                    m['unreadable'] += 1
                    own = []
                lists[i] = own
                if link_down and i == 1:
                    log('fault', round=rnd, fault_kind='drop_r2', lost_broadcast=own, robot=rb)
                    m['fault_events'] += 1
                else:
                    earlier[agent(i)] = own
            for s in range(max([len(v) for v in lists.values()] + [0])):
                joint.append({i: v[s] for i, v in lists.items() if s < len(v) and isinstance(v[s], str)})
        announcement = ''
        log('joint_plan', round=rnd, plan={str(k): v for k, v in enumerate([{robots[i]: x for i, x in st.items()} for st in joint])})
        # ---- execution: each step's actions in robot order, checked against the doable list at that moment ----
        progressed = False
        for s, step in enumerate(joint):
            if world.delivered or aborted:
                break
            if not step:
                continue
            for i in sorted(step):
                act = step[i].strip()
                if act not in world.doable(i):
                    m['invalid_entries'] += 1
                    log('invalid', round=rnd, step=s, robot=robots[i], action=act, doable=world.doable(i))
                    continue
                before = world.box
                res = execu.run(robots[i], act, tdir / f'r{rnd}_s{s}_{robots[i]}')
                m['skill_wall_s'] += res.get('wall_s', 0) or 0
                log('skill_result', round=rnd, step=s, robot=robots[i], action=act, **res)
                if res.get('abort'):
                    aborted = res.get('error') or 'operator_abort'
                    break
                if not res.get('ok'):
                    m['actions_failed'] += 1
                    continue
                world.apply(act)
                m['actions_executed'] += 1
                progressed = True
                history.append({'state': f'box_red at {before}', 'action': {agent(i): act}})
                if world.box != world.target or (world.n > 1 and world.sign_index(world.box) < world.n):
                    if world.box != world.target:
                        m['handovers'] += 1
                log('state', box=world.box, target=world.target, delivered=world.delivered)
                if a.fault == 'order_change' and not order_changed:
                    order_changed = True
                    old = world.target
                    world.target = world.signs[world.n - 2]
                    world.delivered = world.box == world.target
                    announcement = f"Order change: the destination of box_red is now {world.target} (was {old})."
                    m['fault_events'] += 1
                    log('fault', round=rnd, fault_kind='order_change', old=old, new=world.target, plan_discarded=True)
                    break
            if announcement or aborted:
                break
        if aborted:
            log('abort', reason=aborted)
            break
        if not progressed and not announcement and not world.delivered:
            log('stall', round=rnd)
    wall = time.monotonic() - t_start
    metrics = {'trial': tid, 'mode': a.mode, 'robots': robots, 'n_robots': len(robots), 'fault': a.fault,
               'planner': a.planner, 'skill_backend': a.skill_backend, 'skill_mode': a.skill_mode,
               'marker_dict': a.marker_dict, 'sign_ids': a.parsed_sign_ids,
               'dry_run': a.dry_run, 'delivered': world.delivered,
               'R0_delivery_rate': 1.0 if world.delivered else 0.0, 'final_box': world.box, 'target': world.target,
               'wall_s': round(wall, 1), 'aborted': aborted,
               'fault_recovered': (world.delivered if a.fault != 'none' else None), **m,
               'llm_latency_s': round(m['llm_latency_s'], 2), 'skill_wall_s': round(m['skill_wall_s'], 1),
               'repo_sha': sha, 'judged_by': 'dry_run' if a.dry_run else ('summary_auto' if a.operator_auto else 'operator')}
    (tdir / 'trial_metrics.json').write_text(json.dumps(metrics, indent=1) + '\n')
    log('trial_end', **{k: metrics[k] for k in ('delivered', 'wall_s', 'llm_calls', 'aborted')})
    ev.close()
    aggregate(a.out)
    return metrics


def _meter(m, r):
    m['llm_calls'] += 1
    m['prompt_tokens'] += r.get('prompt_tokens') or 0
    m['completion_tokens'] += r.get('completion_tokens') or 0
    m['llm_latency_s'] += r.get('latency_s') or 0


def aggregate(root):
    rows = [json.loads(p.read_text()) for p in sorted(Path(root).rglob('trial_metrics.json'))]
    groups = {}
    for r in rows:
        groups.setdefault((r['mode'], r['n_robots'], r['fault'], r['planner'], r['dry_run']), []).append(r)
    out = ['# CMAS vs OWN — real-robot trials', '',
           f'{len(rows)} trials in {root}. R0 = delivered/trials. Tokens: replay = len/4 estimate, nemotron = API usage.',
           'Dry-run rows did not move robots and are not results.', '',
           '| mode | robots | fault | planner | dry | R0 (n/N) | wall s (median) | LLM calls (mean) | prompt tok (mean) '
           '| completion tok (mean) | handovers (mean) | invalid | fault recovered | aborted |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k in sorted(groups, key=str):
        g = groups[k]
        n, d = len(g), sum(r['delivered'] for r in g)
        med = sorted(r['wall_s'] for r in g)[n // 2]
        mean = lambda f: round(sum(r[f] or 0 for r in g) / n, 1)
        fr = [r for r in g if r['fault'] != 'none']
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {'yes' if k[4] else 'no'} | {d}/{n} = {d / n:.2f} | {med} | "
                   f"{mean('llm_calls')} | {mean('prompt_tokens')} | {mean('completion_tokens')} | {mean('handovers')} | "
                   f"{sum(r['invalid_entries'] for r in g)} | "
                   f"{(str(sum(bool(r['fault_recovered']) for r in fr)) + '/' + str(len(fr))) if fr else '-'} | "
                   f"{sum(bool(r['aborted']) for r in g)} |")
    (Path(root) / 'comparison_table.md').write_text('\n'.join(out) + '\n')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=('cmas', 'own'))
    p.add_argument('--robots', default='ras1,ras2')
    p.add_argument('--fault', choices=('none', 'drop_r2', 'order_change'), default='none')
    p.add_argument('--planner', choices=('nemotron', 'replay'), default='replay')
    p.add_argument('--nim-model', default=NIM_MODEL_DEFAULT)
    p.add_argument('--thinking', action='store_true', help='enable_thinking for the reasoning model (slower)')
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--skill-backend', choices=('green_room', 'act'), default='green_room',
                   help='physical skill executor: green_room (default, deterministic Dec 23) or act (legacy fallback)')
    p.add_argument('--skill-mode', choices=('sign', 'door'), default='sign',
                   help='green_room handover mode: sign (pick-and-sign-place) or door (pick-and-door-place)')
    p.add_argument('--marker-dict', choices=('auto', 'apriltag36h11', '4x4_50'), default='auto',
                   help='fiducial marker dictionary passed to green_room_skill.py (default: auto = 36h11 + 4x4_50)')
    p.add_argument('--sign-ids', default='',
                   help='comma-separated non-negative sign IDs per room (e.g. 0,1 or 11,12,13); default 11,12[,13]')
    p.add_argument('--check-nim', action='store_true',
                   help='send 1 tiny JSON prompt to NVIDIA NIM, print health JSON, exit 0 on HTTP 200')
    p.add_argument('--dry-run', action='store_true', help='plan + build skill commands + metrics, no robot contact')
    p.add_argument('--hosts', default='', help='robot=ip,... (LAN IPs the robot servers listen on); default: ssh HostName')
    p.add_argument('--restart-server', action='store_true', help='stop-first restart of each Pi server before its skill')
    p.add_argument('--operator-auto', action='store_true', help='judge a skill by summary.json instead of asking the operator')
    p.add_argument('--config-variant', choices=('', '_ownscale'), default='', help="'' unified vision, _ownscale keeps own area_scale")
    p.add_argument('--config-dir', type=Path, default=KIT / 'configs')
    p.add_argument('--repo', type=Path, default=REPO_DEFAULT)
    p.add_argument('--allow-sha', action='store_true')
    p.add_argument('--model', default=MODEL_DEFAULT)
    p.add_argument('--actor-python', default=ACTOR_PY_DEFAULT)
    p.add_argument('--cap-s', type=float, default=240.)
    p.add_argument('--out', type=Path, default=KIT / 'runs')
    p.add_argument('--aggregate', type=Path, help='only rebuild comparison_table.md under this directory')
    a = p.parse_args(argv)
    if a.check_nim:
        return check_nim(a.nim_model)
    if a.aggregate:
        print('\n'.join(aggregate(a.aggregate)))
        return 0
    if not a.mode:
        p.error('--mode is required')
    robots = a.robots.split(',')
    if len(robots) not in (2, 3) or len(set(robots)) != len(robots):
        p.error('--robots: 2 or 3 distinct robots')
    if a.sign_ids:
        try:
            sign_ids = [int(x.strip()) for x in a.sign_ids.split(',') if x.strip() != '']
        except ValueError:
            p.error('--sign-ids must be comma-separated non-negative integers (e.g. 0,1 or 11,12,13)')
        if len(sign_ids) != len(robots) or len(set(sign_ids)) != len(sign_ids) or any(s < 0 for s in sign_ids):
            p.error(f'--sign-ids must have {len(robots)} distinct non-negative ints (got {a.sign_ids!r})')
    else:
        sign_ids = [11 + k for k in range(len(robots))]
    a.parsed_sign_ids = sign_ids
    for r in robots:
        cfg = resolve_calibration(a.config_dir, r, a.skill_backend, a.config_variant)
        if not cfg.exists():
            p.error(f'missing config {cfg.name}')
    m = run_trial(a)
    print(json.dumps({k: m[k] for k in ('trial', 'delivered', 'R0_delivery_rate', 'wall_s', 'llm_calls', 'prompt_tokens',
                                        'completion_tokens', 'handovers', 'invalid_entries', 'fault_events',
                                        'fault_recovered', 'aborted')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
