"""Unified deterministic red-cube grasp for ras1 and ras2 (CLI-parameterized).

No hardcoded hosts, SSH configs, or user home paths. Runs against a live
`scripts/masterpi_robot_server.py` instance.

Critical servo offset note:
- ras1: `servos.4.offset_pwm = -100` (logical s4=2500 -> raw 2400; touch s4=2030 -> raw 1930).
- ras2: `servos.4.offset_pwm = 0`    (logical == raw; hard cap s4 <= 2400; touch s4=1930).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RIG_PRESETS: dict[str, dict] = {
    'ras1': {
        'far': {'1': 2000, '3': 740, '4': 2420, '5': 1320, '6': 1500},
        'near': {'1': 2000, '3': 500, '4': 2500, '5': 1320, '6': 1500},
        'pre': {'1': 2000, '3': 740, '4': 1820, '5': 2260, '6': 1500},
        'touch_s4': 2030,
        'mid_lift_s4': 2050,
        'verify_closed': {'1': 1480, '3': 650, '4': 2100, '5': 1950, '6': 1500},
        's4_cap': 2500,
        'pan_order': [1500, 1750, 2000, 2250, 1250, 1000, 750],
    },
    'ras2': {
        'far': {'1': 2000, '3': 740, '4': 2320, '5': 1320, '6': 1500},
        'near': {'1': 2000, '3': 500, '4': 2400, '5': 1320, '6': 1500},
        'pre': {'1': 2000, '3': 740, '4': 1720, '5': 2260, '6': 1500},
        'touch_s4': 1930,
        'mid_lift_s4': 1950,
        'verify_closed': {'1': 1480, '3': 650, '4': 2000, '5': 1950, '6': 1500},
        's4_cap': 2400,
        'pan_order': [1500, 1250, 1000, 750, 1750, 2000, 2250],
    },
}


def detect_warped(adapter, jpeg_bytes: bytes):
    """Detect red cube in warped frame using glare-immune bounding-box center."""
    warped = adapter.transform_frame(jpeg_bytes)
    im = cv2.imdecode(np.frombuffer(warped, np.uint8), cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hue = (h <= 7) | (h >= 165)
    m = (hue & (((s > 100) & (v > 100)) | ((v >= 235) & (s >= 35)))).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area >= 200 and (best is None or area > best[0]):
            x = int(st[i, cv2.CC_STAT_LEFT])
            y = int(st[i, cv2.CC_STAT_TOP])
            w = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            best = (area, float(x + w / 2.0), float(y + bh / 2.0))
    return best, warped


def _ssh_cmd(ssh_target: str, ssh_config: str | None, remote_cmd: str) -> list[str]:
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8']
    if ssh_config:
        cmd.extend(['-F', ssh_config])
    cmd.extend([ssh_target, remote_cmd])
    return cmd


def check_battery_ssh(ssh_target: str, ssh_config: str | None, min_mv: int) -> int:
    remote = (
        'python3 -c "import os,sys,time; sys.path.insert(0, os.path.expanduser(\\"~/ugrp_sim2real/scripts\\")); '
        'import masterpi_control as mc; vals=[]\n'
        'for _ in range(6):\n'
        '    try:\n'
        '        v = mc.probe_hardware().get(\\"battery_mv\\")\n'
        '        if isinstance(v, (int, float)) and 5000 <= v <= 9000: vals.append(int(v))\n'
        '    except Exception:\n'
        '        pass\n'
        '    time.sleep(0.1)\n'
        'print(vals)"'
    )
    out = subprocess.run(_ssh_cmd(ssh_target, ssh_config, remote), capture_output=True, text=True, timeout=25)
    line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ''
    raw = json.loads(line) if line.startswith('[') else []
    vals = [int(v) for v in raw if isinstance(v, (int, float)) and 5000 <= v <= 9000]
    if not vals:
        raise RuntimeError(f'battery read failed: stdout={out.stdout!r} stderr={out.stderr!r}')
    mv = min(vals)
    print(f'[BATTERY] {mv} mV (min {min_mv} mV)', flush=True)
    if mv < min_mv:
        raise RuntimeError(f'battery {mv} mV < {min_mv} mV cutoff!')
    return mv


def set_wb_ssh(ssh_target: str, ssh_config: str | None, mode: str | int) -> None:
    if mode == 'auto':
        remote = 'v4l2-ctl -d /dev/video0 -c white_balance_automatic=1 -c auto_exposure=3'
    else:
        remote = (
            f'v4l2-ctl -d /dev/video0 -c white_balance_automatic=0 '
            f'-c white_balance_temperature={int(mode)} -c auto_exposure=3'
        )
    subprocess.run(_ssh_cmd(ssh_target, ssh_config, remote), capture_output=True, text=True, timeout=10)
    status = subprocess.run(
        _ssh_cmd(
            ssh_target,
            ssh_config,
            'v4l2-ctl -d /dev/video0 -C white_balance_automatic,white_balance_temperature,auto_exposure',
        ),
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip().replace('\n', ' | ')
    print(f'[WB {mode}] {status}', flush=True)


class RobotSession:
    def __init__(
        self,
        host: str,
        cmd_port: int,
        cam_port: int,
        init_pwm: dict[str, int],
        s4_cap: int,
        do_init: bool,
        out_dir: Path,
    ):
        from real_robot.camera import CameraLink
        from real_robot.server import RobotLink

        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.s4_cap = int(s4_cap)
        self.link = RobotLink(host, cmd_port)
        self.link.seq = int(time.time() * 100) % 1_000_000_000
        self.cam = CameraLink(host, cam_port)
        self.pwm = {str(k): int(v) for k, v in init_pwm.items()}
        if self.pwm['4'] > self.s4_cap:
            raise ValueError(f'servo 4 cap {self.s4_cap} exceeded at init: {self.pwm["4"]}')
        if do_init:
            res = self.link.init_servos(self.pwm, 2.0)
            print('init', res, flush=True)
            time.sleep(2.3)

    def _row(self, wheels=(0.0, 0.0, 0.0, 0.0), dur=0.0):
        return {
            't': time.monotonic(),
            'wheels': list(wheels),
            'duration_s': [dur if w else 0.0 for w in wheels],
            'pwm': dict(self.pwm),
        }

    def smooth_to(self, target: dict, max_step=150, pause=0.25):
        target = {str(k): int(v) for k, v in target.items()}
        if '4' in target and target['4'] > self.s4_cap:
            raise ValueError(f'servo 4 cap {self.s4_cap} exceeded: {target["4"]}')
        while True:
            done = True
            for k, v in target.items():
                d = v - self.pwm[k]
                if d:
                    done = False
                    self.pwm[k] += max(-max_step, min(max_step, d))
            if done:
                break
            res = self.link.send(self._row())
            assert res['status'] == 'applied', res
            time.sleep(pause)
        time.sleep(0.35)

    def pulse(self, kind: str, n=1, speed=0.35, dur=0.09, gap=0.22):
        s = speed
        w = {
            'fwd': (s, s, s, s),
            'back': (-s, -s, -s, -s),
            'rot_r': (s, -s, s, -s),
            'rot_l': (-s, s, -s, s),
            'str_r': (s, -s, -s, s),
            'str_l': (-s, s, s, -s),
        }[kind]
        assert dur <= 0.10 and 0.33 <= speed <= 0.40
        for _ in range(n):
            res = self.link.send(self._row(w, dur))
            assert res['status'] == 'applied', res
            time.sleep(dur + gap)
        self.link.stop('pulse end')

    def frame(self, name: str | None = None, wait=0.50) -> bytes:
        time.sleep(wait)
        t0 = time.monotonic()
        while True:
            f = self.cam.newest()
            if f and f[0]['t_arrival_laptop'] > t0:
                break
            time.sleep(0.05)
        if name:
            (self.out_dir / name).write_bytes(f[1])
        return f[1]

    def close(self):
        try:
            print('stop', self.link.stop('script end'), flush=True)
        finally:
            self.link.close()
            self.cam.close()


def main():
    ap = argparse.ArgumentParser(description='Unified Stage 1 deterministic red-cube grasp (ras1/ras2).')
    ap.add_argument('--rig', choices=sorted(RIG_PRESETS), required=True)
    ap.add_argument('--host', required=True, help='Robot server IP/hostname')
    ap.add_argument('--cmd-port', type=int, default=8765)
    ap.add_argument('--cam-port', type=int, default=8766)
    ap.add_argument('--calibration', required=True, help='Calibration JSON path')
    ap.add_argument('--repo-root', default='.', help='Repo root containing real_robot/')
    ap.add_argument('--out-dir', default='./stage1_out')
    ap.add_argument('--ssh-target', default=None, help='Optional SSH alias to check battery & set WB=3800K')
    ap.add_argument('--ssh-config', default=None, help='Optional SSH config file path')
    ap.add_argument('--min-battery-mv', type=int, default=6850)
    ap.add_argument('--wb-temp', type=int, default=3800)
    ap.add_argument('--cx', type=float, default=304.0)
    ap.add_argument('--cy', type=float, default=386.0)
    ap.add_argument('--s3-touch', type=int, default=1235)
    ap.add_argument('--s4-touch', type=int, default=None, help='Defaults to rig preset (ras1=2030, ras2=1930)')
    ap.add_argument('--s5-touch', type=int, default=2500)
    ap.add_argument('--s1-close', type=int, default=1480)
    ap.add_argument('--skip-far', action='store_true')
    ap.add_argument('--no-init', action='store_true')
    ap.add_argument('--max-miss-back', type=int, default=6)
    args = ap.parse_args()

    preset = RIG_PRESETS[args.rig]
    s4_touch = preset['touch_s4'] if args.s4_touch is None else int(args.s4_touch)
    if s4_touch > preset['s4_cap']:
        raise ValueError(f'{args.rig} s4_touch={s4_touch} exceeds cap {preset["s4_cap"]}')

    sys.path.insert(0, str(Path(args.repo_root).resolve()))
    from real_robot.adapter import Sim2RealAdapter

    if args.ssh_target:
        check_battery_ssh(args.ssh_target, args.ssh_config, args.min_battery_mv)

    adapter = Sim2RealAdapter.from_file(args.calibration)
    out_dir = Path(args.out_dir).resolve()
    far = dict(preset['far'])
    near = dict(preset['near'])
    init_pose = near if args.skip_far else far

    r = RobotSession(
        args.host,
        args.cmd_port,
        args.cam_port,
        init_pose,
        preset['s4_cap'],
        not args.no_init,
        out_dir,
    )
    try:
        if args.ssh_target:
            set_wb_ssh(args.ssh_target, args.ssh_config, args.wb_temp)
            time.sleep(0.5)

        if not args.skip_far:
            found_pan = None
            for pan in preset['pan_order']:
                r.smooth_to({'6': pan}, max_step=200, pause=0.25)
                b, _ = detect_warped(adapter, r.frame(wait=0.50))
                print(f'[FAR_SEARCH] pan={pan} blob={b}', flush=True)
                if b is not None:
                    found_pan = pan
                    break
            r.smooth_to({'6': 1500}, max_step=200, pause=0.25)
            if found_pan is None:
                r.frame('far_not_found.jpg', wait=0.4)
                raise RuntimeError(f'cube not found in {args.rig} FAR pan scan')

            if found_pan != 1500:
                rot_kind = 'rot_r' if found_pan < 1500 else 'rot_l'
                for i in range(18):
                    b, _ = detect_warped(adapter, r.frame(wait=0.45))
                    print(f'[FAR_ROT] i={i} kind={rot_kind} blob={b}', flush=True)
                    if b is not None and 240 <= b[1] <= 400:
                        break
                    r.pulse(rot_kind, n=1 if b is not None else 2, speed=0.35, dur=0.08, gap=0.20)

            for i in range(32):
                b, _ = detect_warped(adapter, r.frame(wait=0.45))
                print(f'[FAR_FWD] i={i} blob={b}', flush=True)
                if b is None:
                    print('[FAR_FWD] lost at bottom (close!), switching to NEAR', flush=True)
                    break
                area, cx, _ = b
                if area >= 5000:
                    print('[FAR_FWD] close enough for NEAR!', flush=True)
                    break
                if cx < 245:
                    r.pulse('rot_l', n=1, speed=0.35, dur=0.06, gap=0.20)
                elif cx > 375:
                    r.pulse('rot_r', n=1, speed=0.35, dur=0.06, gap=0.20)
                else:
                    r.pulse('fwd', n=1, speed=0.35, dur=0.10, gap=0.20)

            r.frame('after_far.jpg', wait=0.45)
            r.smooth_to(near, max_step=150, pause=0.25)

        miss_streak = 0
        locked = False
        for step in range(35):
            b, _ = detect_warped(adapter, r.frame(wait=0.50))
            print(f'[NEAR_ALIGN] step={step} blob={b}', flush=True)
            if b is None:
                miss_streak += 1
                if miss_streak > args.max_miss_back:
                    r.frame('near_not_found.jpg', wait=0.4)
                    raise RuntimeError(f'cube not visible in NEAR after {args.max_miss_back} back pulses')
                r.pulse('back', n=1, speed=0.35, dur=0.08, gap=0.22)
                continue
            miss_streak = 0
            _, cx, cy = b
            dx, dy = cx - args.cx, cy - args.cy
            if abs(dx) <= 5.0 and abs(dy) <= 6.0:
                print('[NEAR_ALIGN] LOCKED!', flush=True)
                locked = True
                break
            if abs(dx) > 120.0:
                r.pulse('rot_l' if dx < 0 else 'rot_r', n=1, speed=0.35, dur=0.07, gap=0.22)
            elif abs(dy) > 6.0:
                kind = 'back' if dy > 0 else 'fwd'
                dur = 0.08 if abs(dy) > 28 else (0.05 if abs(dy) > 14 else 0.04)
                r.pulse(kind, n=1, speed=0.35, dur=dur, gap=0.22)
            elif abs(dx) > 5.0:
                kind = 'str_r' if dx > 0 else 'str_l'
                dur = 0.08 if abs(dx) > 24 else (0.05 if abs(dx) > 12 else 0.04)
                r.pulse(kind, n=1, speed=0.35, dur=dur, gap=0.22)

        b, warped = detect_warped(adapter, r.frame(wait=0.55))
        (out_dir / f'golden_{args.rig}.jpg').write_bytes(warped)
        print(f'[GOLDEN_{args.rig.upper()}] blob={b} locked={locked}', flush=True)
        if not locked:
            raise RuntimeError('NEAR_ALIGN did not lock')

        pre = dict(preset['pre'])
        touch = {'1': 2000, '3': args.s3_touch, '4': s4_touch, '5': args.s5_touch, '6': 1500}
        pinch = {'1': args.s1_close, '3': args.s3_touch, '4': s4_touch, '5': args.s5_touch, '6': 1500}
        mid_lift = {'1': args.s1_close, '3': 850, '4': preset['mid_lift_s4'], '5': 2180, '6': 1500}
        verify_closed = dict(preset['verify_closed'])
        verify_closed['1'] = args.s1_close

        r.smooth_to(pre, max_step=140, pause=0.25)
        r.smooth_to(touch, max_step=140, pause=0.25)
        time.sleep(0.45)
        r.frame('fb_straddle.jpg', wait=0.4)
        r.smooth_to(pinch, max_step=140, pause=0.25)
        time.sleep(0.50)
        r.frame('fb_pinch.jpg', wait=0.4)
        r.smooth_to(mid_lift, max_step=140, pause=0.28)
        r.smooth_to(verify_closed, max_step=140, pause=0.28)
        time.sleep(0.60)
        r.frame('verify_pick_closed.jpg', wait=0.5)
        r.smooth_to({'6': 1250}, max_step=150, pause=0.30)
        r.frame('verify_pan_1250.jpg', wait=0.5)
        r.smooth_to({'6': 1500}, max_step=150, pause=0.30)
        r.frame('verify_pan_1500.jpg', wait=0.5)
        print(f'[VERIFY_PWM_LOGICAL] {json.dumps(r.pwm)}', flush=True)
    finally:
        r.close()


if __name__ == '__main__':
    main()
