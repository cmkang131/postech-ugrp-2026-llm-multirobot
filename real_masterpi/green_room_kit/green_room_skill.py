#!/usr/bin/env python3
"""Unified CLI executor for all 4 green-room physical skills (ras1 / ras2 / ugrp1).

Modes:
  pick                : Stage 1 deterministic red-cube grasp (WB=3800 K) + pan-hold verify.
  pick-and-sign-place : Stage 1 pick -> Auto WB=1 -> upright carry search for ArUco DICT_4X4_50
                        sign {11,12,13} -> center & gentle approach -> floor-touch release & verify.
  pick-and-door-place : Stage 1 pick -> verify s1<=1700 -> kill -TERM remote server (STM32 PWM
                        latched closed) -> Auto WB=1 -> remote track_door_segment_v2.py
                        --place-on-door-line (spd=35, back_wall_blocked).
  door-to-pick        : Auto WB=1 doorway/sign check -> WB=3800 K -> deterministic pick
                        (--skip-far NEAR-first with automatic FAR fallback).

Mandatory hardware safety invariants:
  - ras2  (servos.4.offset_pwm = 0)    : hard cap logical/raw s4 <= 2400 in ALL poses & runtime.
  - ras1  (servos.4.offset_pwm = -100) : logical cap s4 <= 2500 (raw s4 <= 2400).
  - ugrp1 (servos.4.offset_pwm = 0)    : hard cap logical/raw s4 <= 2400 in ALL poses & runtime.
  - Battery floor >= 6850 mV (I2C glitch filter 5000..9000 mV).
  - Never call init_servos or open gripper (s1 > 1700) while carrying a cube.
  - Always restore Auto WB=1 and stop wheels in finally, and always write <out-dir>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

MODES = ('pick', 'pick-and-door-place', 'pick-and-sign-place', 'door-to-pick')
COLORS = ('red', 'blue', 'yellow')
MARKER_DICTS = ('auto', 'apriltag36h11', '4x4_50')
ARUCO_DICT_MAP = {
    'apriltag36h11': cv2.aruco.DICT_APRILTAG_36h11,
    '4x4_50': cv2.aruco.DICT_4X4_50,
}
DIRECTIONS = ('left', 'right')

# Empirically calibrated HSV color profiles (OpenCV H in 0..179, S/V in 0..255).
COLOR_PROFILES: dict[str, dict[str, Any]] = {
    'red': {
        'pick_wb': 3800,
        'hue_ranges': ((0, 7), (165, 179)),
        's_min': 101,
        'v_min': 101,
        'glare_v_min': 235,
        'glare_s_min': 35,
    },
    'blue': {
        'pick_wb': 'auto',
        'hue_ranges': ((92, 130),),
        's_min': 95,
        'v_min': 60,
        'glare_v_min': 230,
        'glare_s_min': 25,
    },
    'yellow': {
        'pick_wb': 'auto',
        'hue_ranges': ((18, 36),),
        's_min': 100,
        'v_min': 110,
        'glare_v_min': 235,
        'glare_s_min': 40,
    },
}

def _find_repo_root() -> str:
    here = Path(__file__).resolve().parent
    for cand in (here, *here.parents):
        if (cand / 'real_robot').is_dir():
            return str(cand)
    return str(here.parents[1] if len(here.parents) > 1 else Path.cwd())


REPO_ROOT_DEFAULT = os.environ.get('UGRP_REPO_ROOT', _find_repo_root())
MIN_BATTERY_FLOOR_MV = 6850
BATTERY_VALID_MV = (5000, 9000)

GRIPPER_CLOSED_MAX_PULSE = 1700
GRIPPER_CLOSE_PWM = 1480
GRIPPER_OPEN_PWM = 2000
RAW_S4_HARD_CAP = 2400

DEFAULT_S3_TOUCH = 1235
DEFAULT_S5_TOUCH = 2500
DEFAULT_TARGET_CX = 304.0
DEFAULT_TARGET_CY = 386.0
DEFAULT_MAX_MISS_BACK = 6
DEFAULT_WB_TEMP = 3800
PAN_HOLD_MAX_SHIFT_PX = 45.0
DIAMOND_FLAT_ERR_DEG = 22.0
MAX_DIAMOND_ORBITS = 2
DEFAULT_SIGN_TARGET_HEIGHT_PX = 95.0
EDGE_RECOVER_DX_PX = 80.0
EDGE_RECOVER_MAX_PULSES = 3

REMOTE_DOOR_SCRIPT_DEFAULT = '~/ugrp_door_v2/experiments/2026-11-12-green-wall/track_door_segment_v2.py'
REMOTE_RUNTIME_DEFAULT = '~/ugrp_sim2real/scripts'
REMOTE_RAS2_OPTICS_DEFAULT = '~/MasterPi/tools/red_block_20261112'
REMOTE_LENS_DEFAULTS = {
    'ras1': '~/ugrp_sim2real/configs/real_robot/ras1_lens.json',
    'ugrp1': '~/ugrp_sim2real/configs/real_robot/ugrp1_lens.json',
}

POSE_KEYS = (
    'far',
    'near',
    'pre',
    'touch',
    'mid_lift',
    'verify_closed',
    'carry_search',
    'place_pre',
    'place_touch',
    'place_release',
    'place_retract',
)


def _build_rig_preset(
    *,
    s4_offset_pwm: int,
    s4_cap: int,
    default_direction: str,
    target_cx: float,
    target_cy: float,
    stop_distance_cm: float,
    fwd_step_cm: float,
    far_s4: int,
    near_s4: int,
    pre_s4: int,
    touch_s4: int,
    mid_lift_s4: int,
    verify_s4: int,
    carry_search_s4: int,
    pan_order: list[int],
    touch_s3: int = DEFAULT_S3_TOUCH,
    touch_s5: int = DEFAULT_S5_TOUCH,
) -> dict[str, Any]:
    return {
        's4_offset_pwm': s4_offset_pwm,
        's4_cap': s4_cap,
        'default_direction': default_direction,
        'target_cx': float(target_cx),
        'target_cy': float(target_cy),
        'stop_distance_cm': stop_distance_cm,
        'fwd_step_cm': fwd_step_cm,
        'touch_s3': touch_s3,
        'touch_s4': touch_s4,
        'touch_s5': touch_s5,
        'mid_lift_s4': mid_lift_s4,
        'far': {'1': GRIPPER_OPEN_PWM, '3': 740, '4': far_s4, '5': 1320, '6': 1500},
        'near': {'1': GRIPPER_OPEN_PWM, '3': 500, '4': near_s4, '5': 1320, '6': 1500},
        'pre': {'1': GRIPPER_OPEN_PWM, '3': 740, '4': pre_s4, '5': 2260, '6': 1500},
        'touch': {'1': GRIPPER_OPEN_PWM, '3': touch_s3, '4': touch_s4, '5': touch_s5, '6': 1500},
        'mid_lift': {'1': GRIPPER_CLOSE_PWM, '3': 850, '4': mid_lift_s4, '5': 2180, '6': 1500},
        'verify_closed': {'1': GRIPPER_CLOSE_PWM, '3': 650, '4': verify_s4, '5': 1950, '6': 1500},
        'carry_search': {'1': GRIPPER_CLOSE_PWM, '3': 960, '4': carry_search_s4, '5': 1380, '6': 1500},
        'place_pre': {'1': GRIPPER_CLOSE_PWM, '3': 740, '4': pre_s4, '5': 2260, '6': 1500},
        'place_touch': {'1': GRIPPER_CLOSE_PWM, '3': touch_s3, '4': touch_s4, '5': touch_s5, '6': 1500},
        'place_release': {'1': GRIPPER_OPEN_PWM, '3': touch_s3, '4': touch_s4, '5': touch_s5, '6': 1500},
        'place_retract': {'1': GRIPPER_OPEN_PWM, '3': 740, '4': carry_search_s4, '5': 1500, '6': 1500},
        'pan_order': pan_order,
    }


RIG_PRESETS: dict[str, dict[str, Any]] = {
    'ras1': _build_rig_preset(
        s4_offset_pwm=-100,
        s4_cap=2500,
        default_direction='left',
        target_cx=304.0,
        target_cy=386.0,
        stop_distance_cm=32.0,
        fwd_step_cm=1.15,
        far_s4=2420,
        near_s4=2500,
        pre_s4=1820,
        touch_s4=2030,
        mid_lift_s4=2050,
        verify_s4=2100,
        carry_search_s4=2200,
        pan_order=[1500, 1750, 2000, 2250, 1250, 1000, 750],
    ),
    'ras2': _build_rig_preset(
        s4_offset_pwm=0,
        s4_cap=2400,
        default_direction='right',
        target_cx=270.0,
        target_cy=386.0,
        stop_distance_cm=34.0,
        fwd_step_cm=1.0,
        far_s4=2320,
        near_s4=2400,
        pre_s4=1720,
        touch_s3=1155,
        touch_s4=1930,
        touch_s5=2410,
        mid_lift_s4=1950,
        verify_s4=2000,
        carry_search_s4=2100,
        pan_order=[1500, 1250, 1000, 750, 1750, 2000, 2250],
    ),
    'ugrp1': _build_rig_preset(
        s4_offset_pwm=0,
        s4_cap=2400,
        default_direction='left',
        target_cx=304.0,
        target_cy=386.0,
        stop_distance_cm=34.0,
        fwd_step_cm=1.0,
        far_s4=2320,
        near_s4=2400,
        pre_s4=1720,
        touch_s4=1930,
        mid_lift_s4=1950,
        verify_s4=2000,
        carry_search_s4=2100,
        pan_order=[1500, 1750, 2000, 2250, 1250, 1000, 750],
    ),
}


def validate_rig_preset(rig: str) -> None:
    """Assert all preset poses satisfy logical s4_cap, raw s4 <= 2400, and PWM bounds."""
    preset = RIG_PRESETS[rig]
    cap = int(preset['s4_cap'])
    offset = int(preset['s4_offset_pwm'])
    if cap + offset > RAW_S4_HARD_CAP:
        raise ValueError(f'{rig}: s4_cap={cap} with offset={offset} exceeds raw cap {RAW_S4_HARD_CAP}')
    for key in POSE_KEYS:
        pose = preset[key]
        for joint, val in pose.items():
            iv = int(val)
            if not 500 <= iv <= 2500:
                raise ValueError(f'{rig}.{key} servo {joint}={iv} out of 500..2500')
        s4 = int(pose['4'])
        if s4 > cap:
            raise ValueError(f'{rig}.{key} s4={s4} exceeds s4_cap={cap}')
        if s4 + offset > RAW_S4_HARD_CAP:
            raise ValueError(f'{rig}.{key} raw s4={s4 + offset} exceeds raw cap {RAW_S4_HARD_CAP}')
    for carry_key in ('mid_lift', 'verify_closed', 'carry_search', 'place_pre', 'place_touch'):
        if int(preset[carry_key]['1']) > GRIPPER_CLOSED_MAX_PULSE:
            raise ValueError(f'{rig}.{carry_key} gripper s1={preset[carry_key]["1"]} not closed (<= {GRIPPER_CLOSED_MAX_PULSE})')


def assert_gripper_closed(pwm: dict[str, int] | dict[int, int], context: str = '') -> int:
    """Raise RuntimeError if gripper servo 1 is open (> 1700)."""
    val = pwm.get('1', pwm.get(1))
    if val is None:
        raise RuntimeError(f'missing gripper servo 1 in pose {pwm} ({context})')
    s1 = int(val)
    if s1 > GRIPPER_CLOSED_MAX_PULSE:
        raise RuntimeError(
            f'gripper s1={s1} > {GRIPPER_CLOSED_MAX_PULSE} (not closed) during {context or "carry"}'
        )
    return s1


def logical_to_raw_handoff_pose(rig: str, logical_pwm: dict[str, int]) -> dict[str, int]:
    """Convert Stage-1 logical PWM to physical STM32 PWM latched on the Pi for Stage-2 handoff."""
    preset = RIG_PRESETS[rig]
    offset = int(preset['s4_offset_pwm'])
    raw: dict[str, int] = {}
    for joint in ('1', '3', '4', '5', '6'):
        v = int(logical_pwm[joint])
        if joint == '4':
            v += offset
            if v > RAW_S4_HARD_CAP:
                raise ValueError(f'{rig} raw handoff s4={v} exceeds hard cap {RAW_S4_HARD_CAP}')
        if not 500 <= v <= 2500:
            raise ValueError(f'{rig} raw handoff servo {joint}={v} out of 500..2500')
        raw[joint] = v
    assert_gripper_closed(raw, context='stage1->stage2 handoff')
    return raw


def parse_handoff_pose_json(text: str, rig: str) -> dict[str, int]:
    """Parse and validate a latched logical PWM JSON for --skip-pick handoff."""
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f'--handoff-pose must be a JSON object, got {type(raw).__name__}')
    pose = {str(k): int(v) for k, v in raw.items()}
    required = {'1', '3', '4', '5', '6'}
    if set(pose) != required:
        raise ValueError(f'--handoff-pose must contain exact joints {sorted(required)}, got {sorted(pose)}')
    for joint, val in pose.items():
        if not 500 <= val <= 2500:
            raise ValueError(f'--handoff-pose servo {joint}={val} out of 500..2500')
    preset = RIG_PRESETS[rig]
    s4_cap = int(preset['s4_cap'])
    if pose['4'] > s4_cap:
        raise ValueError(f'--handoff-pose {rig} s4={pose["4"]} exceeds s4_cap={s4_cap}')
    if pose['4'] + int(preset['s4_offset_pwm']) > RAW_S4_HARD_CAP:
        raise ValueError(
            f'--handoff-pose {rig} raw s4={pose["4"] + int(preset["s4_offset_pwm"])} exceeds {RAW_S4_HARD_CAP}'
        )
    assert_gripper_closed(pose, context='skip_pick handoff_pose')
    return pose


def validate_calibration_offset(rig: str, calibration_path: str | Path) -> dict[str, Any]:
    """Verify calibration JSON servo 4 offset matches the rig preset."""
    p = Path(calibration_path)
    cfg = json.loads(p.read_text())
    expected_offset = int(RIG_PRESETS[rig]['s4_offset_pwm'])
    actual_offset = int(cfg.get('servos', {}).get('4', {}).get('offset_pwm', 0))
    if actual_offset != expected_offset:
        raise ValueError(
            f'{rig} calibration {p.name} has servos.4.offset_pwm={actual_offset}, '
            f'expected {expected_offset} for rig {rig}'
        )
    return cfg


# ---- Vision detectors -------------------------------------------------------------------------

def _color_mask_bgr(im: np.ndarray, color: str = 'red') -> np.ndarray:
    if color not in COLOR_PROFILES:
        raise ValueError(f'unsupported color={color!r}, expected one of {COLORS}')
    prof = COLOR_PROFILES[color]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hue = np.zeros(h.shape, dtype=bool)
    for lo, hi in prof['hue_ranges']:
        hue |= (h >= lo) & (h <= hi)
    return (
        hue & (((s >= prof['s_min']) & (v >= prof['v_min'])) | ((v >= prof['glare_v_min']) & (s >= prof['glare_s_min'])))
    ).astype(np.uint8)


def _red_mask_bgr(im: np.ndarray) -> np.ndarray:
    return _color_mask_bgr(im, color='red')


def detect_color_raw(jpeg_bytes: bytes, color: str = 'red') -> tuple[int, float, float] | None:
    """Detect colored cube in raw (unwarped) frame using glare-immune bbox center (x+w/2, y+h/2)."""
    im = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    m = _color_mask_bgr(im, color=color)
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
    return best


def detect_red_raw(jpeg_bytes: bytes) -> tuple[int, float, float] | None:
    """Backwards-compatible alias for detect_color_raw(jpeg_bytes, color='red')."""
    return detect_color_raw(jpeg_bytes, color='red')


def detect_cube_flat_err_deg(jpeg_bytes: bytes, color: str = 'red') -> float | None:
    """Compute minAreaRect flat-face angle error in [0, 45] deg on the largest colored contour.

    0 deg = flat face parallel to gripper jaws (3.0 cm span);
    45 deg = diamond orientation (4.24 cm diagonal, exceeds jaw span).
    """
    im = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    m = _color_mask_bgr(im, color=color)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 200.0:
        return None
    _, _, angle = cv2.minAreaRect(largest)
    a = float(angle) % 90.0
    return round(min(a, 90.0 - a), 2)


def detect_warped(
    adapter: Any,
    jpeg_bytes: bytes,
    color: str = 'red',
) -> tuple[tuple[int, float, float] | None, bytes]:
    """Detect colored cube in warped frame using glare-immune bounding-box center (x+w/2, y+h/2)."""
    warped = adapter.transform_frame(jpeg_bytes)
    return detect_color_raw(warped, color=color), warped


def verify_pan_hold(
    frame_1250: bytes,
    frame_1500: bytes,
    *,
    max_shift_px: float = PAN_HOLD_MAX_SHIFT_PX,
    color: str = 'red',
) -> tuple[bool, dict[str, Any]]:
    """Verify cube is rigidly held in gripper across pan=1250 -> pan=1500.

    Uses raw (unwarped) frames because a held cube sits near the bottom edge of the camera
    (y ~ 450..470), which perspective warp can crop out. A held cube moves with the camera
    (shift < 45 px); a floor cube shifts > 60 px (typically ~200 px) or disappears.
    """
    b1250 = detect_color_raw(frame_1250, color=color)
    b1500 = detect_color_raw(frame_1500, color=color)
    info: dict[str, Any] = {
        'ok': False,
        'color': color,
        'blob_1250': list(b1250) if b1250 is not None else None,
        'blob_1500': list(b1500) if b1500 is not None else None,
        'shift_px': None,
        'max_shift_px': float(max_shift_px),
    }
    if b1250 is None or b1500 is None:
        info['reason'] = 'cube_missing_in_pan_verify'
        return False, info
    shift = math.hypot(b1500[1] - b1250[1], b1500[2] - b1250[2])
    info['shift_px'] = round(shift, 2)
    ok = shift < float(max_shift_px)
    info['ok'] = ok
    if not ok:
        info['reason'] = f'cube_shifted_{shift:.1f}px_on_pan'
    return ok, info


def _decode_image(image_or_bytes: bytes | np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image_or_bytes, np.ndarray):
        return image_or_bytes
    if isinstance(image_or_bytes, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(image_or_bytes, np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError('failed to decode image bytes for ArUco detection')
        return im
    im = cv2.imread(str(image_or_bytes), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f'failed to read image file: {image_or_bytes}')
    return im


def detect_aruco_markers(
    image_or_bytes: bytes | np.ndarray | str | Path,
    marker_dict: str = 'auto',
) -> list[dict[str, Any]]:
    """Detect ArUco/AprilTag markers using apriltag36h11, 4x4_50, or auto (both)."""
    if marker_dict not in MARKER_DICTS:
        raise ValueError(f'unsupported marker_dict={marker_dict!r}, expected one of {MARKER_DICTS}')
    im = _decode_image(image_or_bytes)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    aruco = cv2.aruco
    dict_names = ('apriltag36h11', '4x4_50') if marker_dict == 'auto' else (marker_dict,)
    found: list[dict[str, Any]] = []
    for dict_name in dict_names:
        dictionary = aruco.getPredefinedDictionary(ARUCO_DICT_MAP[dict_name])
        if hasattr(aruco, 'ArucoDetector'):
            params = aruco.DetectorParameters()
            detector = aruco.ArucoDetector(dictionary, params)
            corners_list, ids, _ = detector.detectMarkers(gray)
        else:
            params = aruco.DetectorParameters_create()
            corners_list, ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)
        if ids is None or len(ids) == 0:
            continue
        for corners, mid in zip(corners_list, ids.flatten()):
            pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
            width_px = float(pts[:, 0].max() - pts[:, 0].min())
            height_px = float(pts[:, 1].max() - pts[:, 1].min())
            area_px = float(abs(cv2.contourArea(pts)))
            found.append({
                'id': int(mid),
                'marker_dict': dict_name,
                'cx': cx,
                'cy': cy,
                'width_px': width_px,
                'height_px': height_px,
                'area_px': area_px,
                'img_w': int(gray.shape[1]),
                'img_h': int(gray.shape[0]),
                'corners': pts.tolist(),
            })
    return found


def detect_aruco_sign(
    image_or_bytes: bytes | np.ndarray | str | Path,
    sign_id: int,
    marker_dict: str = 'auto',
) -> dict[str, Any] | None:
    """Detect a specific ArUco/AprilTag sign ID; returns largest matching marker or None."""
    matches = [
        m for m in detect_aruco_markers(image_or_bytes, marker_dict=marker_dict)
        if m['id'] == int(sign_id)
    ]
    if not matches:
        return None
    return max(matches, key=lambda m: (m['area_px'], m['height_px']))


# ---- SSH helpers ------------------------------------------------------------------------------

def _ssh_cmd(ssh_target: str, ssh_config: str | None, remote_cmd: str) -> list[str]:
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8']
    if ssh_config:
        cmd.extend(['-F', str(ssh_config)])
    cmd.extend([ssh_target, remote_cmd])
    return cmd


def check_battery_ssh(ssh_target: str, ssh_config: str | None, min_mv: int) -> int:
    """Read battery voltage via SSH with 5000..9000 mV I2C glitch filter and floor >= 6850 mV."""
    effective_min = max(MIN_BATTERY_FLOOR_MV, int(min_mv))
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
    vals = [
        int(v) for v in raw
        if isinstance(v, (int, float)) and BATTERY_VALID_MV[0] <= v <= BATTERY_VALID_MV[1]
    ]
    if not vals:
        raise RuntimeError(f'battery read failed: stdout={out.stdout!r} stderr={out.stderr!r}')
    mv = min(vals)
    print(f'[BATTERY] {mv} mV (min {effective_min} mV)', flush=True)
    if mv < effective_min:
        raise RuntimeError(f'battery {mv} mV < {effective_min} mV cutoff!')
    return mv


def set_wb_ssh(ssh_target: str, ssh_config: str | None, mode: str | int) -> str:
    """Switch camera white balance via v4l2-ctl over SSH ('auto' or Kelvin int e.g. 3800)."""
    if mode == 'auto':
        remote = 'v4l2-ctl -d /dev/video0 -c white_balance_automatic=1 -c auto_exposure=3'
    else:
        remote = (
            f'v4l2-ctl -d /dev/video0 -c white_balance_automatic=0 '
            f'-c white_balance_temperature={int(mode)} -c auto_exposure=3'
        )
    res = subprocess.run(_ssh_cmd(ssh_target, ssh_config, remote), capture_output=True, text=True, timeout=10)
    if res.returncode != 0:
        raise RuntimeError(f'v4l2-ctl WB={mode} failed (rc={res.returncode}): {res.stderr.strip()}')
    status_proc = subprocess.run(
        _ssh_cmd(
            ssh_target,
            ssh_config,
            'v4l2-ctl -d /dev/video0 -C white_balance_automatic,white_balance_temperature,auto_exposure',
        ),
        capture_output=True,
        text=True,
        timeout=10,
    )
    status = status_proc.stdout.strip().replace('\n', ' | ')
    print(f'[WB {mode}] {status}', flush=True)
    return status


def stop_remote_server_keep_latch_ssh(ssh_target: str, ssh_config: str | None) -> None:
    """Send SIGTERM to remote masterpi_robot_server.py so STM32 keeps closed-gripper PWM latched."""
    remote = 'pkill -TERM -f masterpi_robot_server.py || true; sleep 1'
    subprocess.run(_ssh_cmd(ssh_target, ssh_config, remote), capture_output=True, text=True, timeout=15)


def build_remote_door_place_cmd(
    *,
    rig: str,
    direction: str,
    handoff_pose: dict[str, int],
    min_battery_mv: int,
    remote_door_script: str = REMOTE_DOOR_SCRIPT_DEFAULT,
    remote_runtime: str = REMOTE_RUNTIME_DEFAULT,
    remote_ras2_optics: str = REMOTE_RAS2_OPTICS_DEFAULT,
    remote_lens: str | None = None,
    stop_distance_cm: float | None = None,
    fwd_step_cm: float | None = None,
    remote_out_dir: str | None = None,
) -> str:
    """Build remote shell command for track_door_segment_v2.py --place-on-door-line."""
    assert_gripper_closed(handoff_pose, context='remote door place handoff')
    if int(handoff_pose['4']) > RAW_S4_HARD_CAP:
        raise ValueError(f'raw handoff s4={handoff_pose["4"]} > {RAW_S4_HARD_CAP}')
    preset = RIG_PRESETS[rig]
    stop_cm = float(preset['stop_distance_cm'] if stop_distance_cm is None else stop_distance_cm)
    step_cm = float(preset['fwd_step_cm'] if fwd_step_cm is None else fwd_step_cm)
    out_dir = remote_out_dir or f'~/ugrp_door_v2/run_place_{rig}_{time.strftime("%Y%m%dT%H%M%S")}'
    pose_json = json.dumps(handoff_pose, separators=(',', ':'))

    parts = [
        'python3',
        remote_door_script,
        out_dir,
        '--rig', rig,
        '--runtime', remote_runtime,
    ]
    if rig in ('ras1', 'ras2'):
        parts.extend(['--ras2-optics', remote_ras2_optics])
    if rig in ('ras1', 'ugrp1'):
        lens_path = remote_lens or REMOTE_LENS_DEFAULTS[rig]
        parts.extend(['--lens', lens_path])
    parts.extend([
        '--direction', direction,
        '--stop-distance-cm', f'{stop_cm:.1f}',
        '--fwd-step-cm', f'{step_cm:.2f}',
        '--handoff-pose', shlex.quote(pose_json),
        '--min-battery-mv', str(max(MIN_BATTERY_FLOOR_MV, int(min_battery_mv))),
        '--prepare-camera',
        '--move',
        '--place-on-door-line',
    ])
    return ' '.join(parts)


def run_remote_door_place_ssh(
    ssh_target: str,
    ssh_config: str | None,
    remote_cmd: str,
    timeout_s: float,
) -> tuple[int, str, str]:
    proc = subprocess.run(
        _ssh_cmd(ssh_target, ssh_config, remote_cmd),
        capture_output=True,
        text=True,
        timeout=max(30, int(timeout_s)),
    )
    return proc.returncode, proc.stdout, proc.stderr


# ---- RobotSession with runtime s4 cap + carry gripper guard -----------------------------------

class RobotSession:
    """Safe wrapper over RobotLink + CameraLink enforcing s4 caps, carry lock, and wall-time cap."""

    def __init__(
        self,
        host: str,
        cmd_port: int,
        cam_port: int,
        init_pwm: dict[str, int],
        s4_cap: int,
        do_init: bool,
        out_dir: Path,
        *,
        cap_s: float = 240.0,
        link: Any = None,
        cam: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.s4_cap = int(s4_cap)
        self._sleep = sleep_fn
        self._cap_s = float(cap_s)
        self._deadline = time.monotonic() + self._cap_s
        self.carrying = False
        self._closed = False
        self.init_servos_calls = 0

        if link is None or cam is None:
            from real_robot.camera import CameraLink
            from real_robot.server import RobotLink
            if link is None:
                link = RobotLink(host, cmd_port)
                link.seq = int(time.time() * 100) % 1_000_000_000
            if cam is None:
                cam = CameraLink(host, cam_port)
        self.link = link
        self.cam = cam

        self.pwm = {str(k): int(v) for k, v in init_pwm.items()}
        self._validate_pwm_dict(self.pwm, context='init')

        if do_init:
            self.init_servos_calls += 1
            res = self.link.init_servos(dict(self.pwm), 2.0)
            print('init', res, flush=True)
            self._sleep(2.3)

    def _validate_pwm_dict(self, target: dict[str, int], *, context: str) -> None:
        for k, v in target.items():
            iv = int(v)
            if not 500 <= iv <= 2500:
                raise ValueError(f'servo {k}={iv} out of 500..2500 ({context})')
        if '4' in target and int(target['4']) > self.s4_cap:
            raise ValueError(f'servo 4 cap {self.s4_cap} exceeded in {context}: {target["4"]}')
        if self.carrying and '1' in target and int(target['1']) > GRIPPER_CLOSED_MAX_PULSE:
            raise RuntimeError(
                f'refused gripper open s1={target["1"]} > {GRIPPER_CLOSED_MAX_PULSE} while carrying ({context})'
            )

    def check_deadline(self) -> None:
        if time.monotonic() > self._deadline:
            raise TimeoutError(f'wall-time cap {self._cap_s:.1f}s exceeded')

    def lock_gripper_for_carry(self) -> None:
        assert_gripper_closed(self.pwm, context='lock_gripper_for_carry')
        self.carrying = True

    def arm_release(self) -> None:
        self.carrying = False

    def _row(self, wheels=(0.0, 0.0, 0.0, 0.0), dur: float = 0.0) -> dict[str, Any]:
        self._validate_pwm_dict(self.pwm, context='send_row')
        return {
            't': time.monotonic(),
            'wheels': list(wheels),
            'duration_s': [dur if w else 0.0 for w in wheels],
            'pwm': dict(self.pwm),
        }

    def smooth_to(self, target: dict[str, int], max_step: int = 150, pause: float = 0.25) -> None:
        self.check_deadline()
        norm = {str(k): int(v) for k, v in target.items()}
        self._validate_pwm_dict(norm, context='smooth_to')
        while True:
            self.check_deadline()
            done = True
            for k, v in norm.items():
                d = v - self.pwm[k]
                if d:
                    done = False
                    self.pwm[k] += max(-max_step, min(max_step, d))
            if done:
                break
            res = self.link.send(self._row())
            assert res['status'] == 'applied', res
            self._sleep(pause)
        self._sleep(0.35)

    def pulse(self, kind: str, n: int = 1, speed: float = 0.35, dur: float = 0.09, gap: float = 0.22) -> None:
        self.check_deadline()
        s = float(speed)
        w = {
            'fwd': (s, s, s, s),
            'back': (-s, -s, -s, -s),
            'rot_r': (s, -s, s, -s),
            'rot_l': (-s, s, -s, s),
            'str_r': (s, -s, -s, s),
            'str_l': (-s, s, s, -s),
        }[kind]
        if not (dur <= 0.10 and 0.33 <= s <= 0.40):
            raise ValueError(f'unsafe pulse speed={s} dur={dur}')
        for _ in range(n):
            self.check_deadline()
            res = self.link.send(self._row(w, dur))
            assert res['status'] == 'applied', res
            self._sleep(dur + gap)
        self.link.stop('pulse end')

    def frame(self, name: str | None = None, wait: float = 0.50) -> bytes:
        self.check_deadline()
        self._sleep(wait)
        t0 = time.monotonic()
        while True:
            self.check_deadline()
            f = self.cam.newest()
            if f and f[0]['t_arrival_laptop'] > t0:
                break
            self._sleep(0.05)
        if name:
            (self.out_dir / name).write_bytes(f[1])
        return f[1]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            print('stop', self.link.stop('script end'), flush=True)
        finally:
            self.link.close()
            self.cam.close()


# ---- Skill stages -----------------------------------------------------------------------------

def _run_far_search_and_approach(
    session: RobotSession,
    adapter: Any,
    preset: dict[str, Any],
    rig: str,
    *,
    color: str = 'red',
) -> None:
    """FAR pan scan -> rotate to center -> forward approach -> smooth to NEAR."""
    found_pan = None
    for pan in preset['pan_order']:
        session.smooth_to({'6': pan}, max_step=200, pause=0.25)
        b, _ = detect_warped(adapter, session.frame(wait=0.50), color=color)
        print(f'[FAR_SEARCH] color={color} pan={pan} blob={b}', flush=True)
        if b is not None:
            found_pan = pan
            break
    session.smooth_to({'6': 1500}, max_step=200, pause=0.25)
    if found_pan is None:
        session.frame('far_not_found.jpg', wait=0.4)
        raise RuntimeError(f'{color} cube not found in {rig} FAR pan scan')

    if found_pan != 1500:
        rot_kind = 'rot_r' if found_pan < 1500 else 'rot_l'
        for i in range(18):
            b, _ = detect_warped(adapter, session.frame(wait=0.45), color=color)
            print(f'[FAR_ROT] i={i} kind={rot_kind} blob={b}', flush=True)
            if b is not None and 240 <= b[1] <= 400:
                break
            session.pulse(rot_kind, n=1 if b is not None else 2, speed=0.35, dur=0.08, gap=0.20)

    for i in range(32):
        b, _ = detect_warped(adapter, session.frame(wait=0.45), color=color)
        print(f'[FAR_FWD] i={i} blob={b}', flush=True)
        if b is None:
            print('[FAR_FWD] lost at bottom (close!), switching to NEAR', flush=True)
            break
        area, cx, _ = b
        if area >= 5000:
            print('[FAR_FWD] close enough for NEAR!', flush=True)
            break
        if cx < 245:
            session.pulse('rot_l', n=1, speed=0.35, dur=0.06, gap=0.20)
        elif cx > 375:
            session.pulse('rot_r', n=1, speed=0.35, dur=0.06, gap=0.20)
        else:
            session.pulse('fwd', n=1, speed=0.35, dur=0.10, gap=0.20)

    session.frame('after_far.jpg', wait=0.45)
    session.smooth_to(preset['near'], max_step=150, pause=0.25)


class PickVerifyFailedError(RuntimeError):
    """Raised when automatic pan-hold verification detects a missed or dropped cube."""

    def __init__(self, hold_info: dict[str, Any]):
        super().__init__('pick_verify_failed')
        self.hold_info = hold_info


def run_stage1_pick(
    session: RobotSession,
    adapter: Any,
    rig: str,
    *,
    color: str = 'red',
    skip_far: bool = False,
    far_fallback: bool = False,
    target_cx: float | None = None,
    target_cy: float | None = None,
    max_miss_back: int = DEFAULT_MAX_MISS_BACK,
    s1_close: int = GRIPPER_CLOSE_PWM,
    skip_hold_check: bool = False,
    hold_max_shift_px: float = PAN_HOLD_MAX_SHIFT_PX,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Run Stage 1 deterministic pick + pan-hold verify; leaves gripper locked closed (s1<=1700)."""
    preset = RIG_PRESETS[rig]
    cx_tgt = float(preset['target_cx'] if target_cx is None else target_cx)
    cy_tgt = float(preset['target_cy'] if target_cy is None else target_cy)
    if s1_close > GRIPPER_CLOSED_MAX_PULSE:
        raise ValueError(f's1_close={s1_close} must be <= {GRIPPER_CLOSED_MAX_PULSE}')

    if skip_far and far_fallback:
        # Check NEAR first; if cube not immediately visible at handover boundary, fall back to FAR.
        session.smooth_to(preset['near'], max_step=150, pause=0.25)
        probe_blob, _ = detect_warped(adapter, session.frame(wait=0.45), color=color)
        print(f'[NEAR_PROBE] color={color} blob={probe_blob}', flush=True)
        if probe_blob is None:
            print('[NEAR_PROBE] not visible in NEAR -> falling back to FAR search', flush=True)
            session.smooth_to(preset['far'], max_step=150, pause=0.25)
            _run_far_search_and_approach(session, adapter, preset, rig, color=color)
    elif not skip_far:
        _run_far_search_and_approach(session, adapter, preset, rig, color=color)
    else:
        session.smooth_to(preset['near'], max_step=150, pause=0.25)

    miss_streak = 0
    diamond_orbits = 0
    locked = False
    for step in range(45):
        b, warped_step = detect_warped(adapter, session.frame(wait=0.50), color=color)
        print(f'[NEAR_ALIGN] step={step} color={color} blob={b}', flush=True)
        if b is None:
            miss_streak += 1
            if miss_streak > max_miss_back:
                session.frame('near_not_found.jpg', wait=0.4)
                raise RuntimeError(f'{color} cube not visible in NEAR after {max_miss_back} back pulses')
            session.pulse('back', n=1, speed=0.35, dur=0.08, gap=0.22)
            continue
        miss_streak = 0
        _, cx, cy = b
        dx, dy = cx - cx_tgt, cy - cy_tgt
        if abs(dx) <= 50.0 and abs(dy) <= 50.0 and diamond_orbits < MAX_DIAMOND_ORBITS:
            flat_err = detect_cube_flat_err_deg(warped_step, color=color)
            if flat_err is not None and flat_err > DIAMOND_FLAT_ERR_DEG:
                diamond_orbits += 1
                print(
                    f'[NEAR_ALIGN] diamond detected (flat_err={flat_err:.1f}deg > {DIAMOND_FLAT_ERR_DEG}) '
                    f'-> orbit {diamond_orbits}/{MAX_DIAMOND_ORBITS}',
                    flush=True,
                )
                session.pulse('str_r', n=2, speed=0.35, dur=0.08, gap=0.22)
                session.pulse('rot_l', n=2, speed=0.35, dur=0.08, gap=0.22)
                continue
        if abs(dx) <= 5.0 and abs(dy) <= 6.0:
            print('[NEAR_ALIGN] LOCKED!', flush=True)
            locked = True
            break
        if abs(dx) > 120.0:
            session.pulse('rot_l' if dx < 0 else 'rot_r', n=1, speed=0.35, dur=0.07, gap=0.22)
        elif abs(dy) > 6.0:
            kind = 'back' if dy > 0 else 'fwd'
            dur = 0.08 if abs(dy) > 28 else (0.05 if abs(dy) > 14 else 0.04)
            session.pulse(kind, n=1, speed=0.35, dur=dur, gap=0.22)
        elif abs(dx) > 5.0:
            kind = 'str_r' if dx > 0 else 'str_l'
            dur = 0.08 if abs(dx) > 24 else (0.05 if abs(dx) > 12 else 0.04)
            session.pulse(kind, n=1, speed=0.35, dur=dur, gap=0.22)

    b, warped = detect_warped(adapter, session.frame(wait=0.55), color=color)
    (session.out_dir / f'golden_{rig}.jpg').write_bytes(warped)
    print(f'[GOLDEN_{rig.upper()}] color={color} blob={b} locked={locked}', flush=True)
    if not locked:
        raise RuntimeError('NEAR_ALIGN did not lock before lowering arm')

    pre = dict(preset['pre'])
    touch = dict(preset['touch'])
    pinch = dict(preset['touch'])
    pinch['1'] = s1_close
    mid_lift = dict(preset['mid_lift'])
    mid_lift['1'] = s1_close
    verify_closed = dict(preset['verify_closed'])
    verify_closed['1'] = s1_close

    session.smooth_to(pre, max_step=140, pause=0.25)
    session.smooth_to(touch, max_step=140, pause=0.25)
    session._sleep(0.45)
    session.frame('fb_straddle.jpg', wait=0.4)
    session.smooth_to(pinch, max_step=140, pause=0.25)
    session._sleep(0.50)
    session.frame('fb_pinch.jpg', wait=0.4)

    # Lock carry guard immediately after pinch so gripper cannot open accidentally.
    session.lock_gripper_for_carry()

    session.smooth_to(mid_lift, max_step=140, pause=0.28)
    session.smooth_to(verify_closed, max_step=140, pause=0.28)
    session._sleep(0.60)
    session.frame('verify_pick_closed.jpg', wait=0.5)
    session.smooth_to({'6': 1250}, max_step=150, pause=0.30)
    frame_1250 = session.frame('verify_pan_1250.jpg', wait=0.5)
    session.smooth_to({'6': 1500}, max_step=150, pause=0.30)
    frame_1500 = session.frame('verify_pan_1500.jpg', wait=0.5)
    assert_gripper_closed(session.pwm, context='post-pick verify')
    print(f'[VERIFY_PWM_LOGICAL] {json.dumps(session.pwm)}', flush=True)

    hold_ok, hold_info = verify_pan_hold(frame_1250, frame_1500, max_shift_px=hold_max_shift_px, color=color)
    hold_info['skipped'] = bool(skip_hold_check)
    print(f'[PAN_HOLD_CHECK] {json.dumps(hold_info)}', flush=True)
    if not skip_hold_check and not hold_ok:
        raise PickVerifyFailedError(hold_info)
    return dict(session.pwm), hold_info


def run_stage2_sign_place(
    session: RobotSession,
    rig: str,
    sign: int,
    direction: str,
    *,
    marker_dict: str = 'auto',
    target_height_px: float = DEFAULT_SIGN_TARGET_HEIGHT_PX,
    max_scan_rot_steps: int = 20,
    max_approach_steps: int = 120,
) -> dict[str, Any]:
    """Carry cube (never init_servos or open s1) -> find ArUco/AprilTag sign -> align/approach -> floor-touch release."""
    preset = RIG_PRESETS[rig]
    assert_gripper_closed(session.pwm, context='sign_place_start')
    if not session.carrying:
        session.lock_gripper_for_carry()

    # Smoothly move to upright forward search pose while preserving current closed gripper PWM.
    carry_s1 = int(session.pwm['1'])
    carry_search = {**preset['carry_search'], '1': carry_s1}
    session.smooth_to(carry_search, max_step=150, pause=0.25)

    # Phase A: Pan sweep for sign ID.
    found_pan = None
    found_marker = None
    for pan in preset['pan_order']:
        session.smooth_to({'6': pan}, max_step=200, pause=0.25)
        m = detect_aruco_sign(session.frame(wait=0.45), sign, marker_dict=marker_dict)
        print(f'[SIGN_PAN] sign={sign} pan={pan} marker={m is not None}', flush=True)
        if m is not None:
            found_pan = pan
            found_marker = m
            break
    session.smooth_to({'6': 1500}, max_step=200, pause=0.25)

    # Phase B: If not found via pan, do bounded chassis rotation scan in requested direction.
    if found_marker is None:
        scan_kind = 'rot_l' if direction == 'left' else 'rot_r'
        for step in range(max_scan_rot_steps):
            m = detect_aruco_sign(session.frame(wait=0.40), sign, marker_dict=marker_dict)
            print(f'[SIGN_SCAN] sign={sign} step={step} marker={m is not None}', flush=True)
            if m is not None:
                found_pan = 1500
                found_marker = m
                break
            session.pulse(scan_kind, n=1, speed=0.35, dur=0.09, gap=0.20)
    if found_marker is None:
        session.frame(f'sign{sign}_not_found.jpg', wait=0.4)
        raise RuntimeError(f'ArUco/AprilTag sign {sign} not found (dict={marker_dict})')

    # Phase C: If found off-center pan, rotate chassis to bring sign into front view (pan=1500).
    if found_pan != 1500:
        rot_kind = 'rot_r' if found_pan < 1500 else 'rot_l'
        for step in range(18):
            m = detect_aruco_sign(session.frame(wait=0.40), sign, marker_dict=marker_dict)
            if m is not None:
                img_cx = m['img_w'] / 2.0
                if abs(m['cx'] - img_cx) <= 85.0:
                    break
            session.pulse(rot_kind, n=1, speed=0.35, dur=0.08, gap=0.20)

    # Phase D: Center & gently approach until marker height reaches target standoff.
    aligned_marker = None
    lost_streak = 0
    last_dx: float | None = found_marker['cx'] - (found_marker['img_w'] / 2.0)
    for step in range(max_approach_steps):
        assert_gripper_closed(session.pwm, context=f'sign_approach_step_{step}')
        m = detect_aruco_sign(session.frame(wait=0.40), sign, marker_dict=marker_dict)
        if m is None:
            lost_streak += 1
            if lost_streak > 6:
                print(f'[SIGN_APPROACH] step={step} lost_streak={lost_streak} -> abort', flush=True)
                session.frame(f'sign{sign}_lost.jpg', wait=0.4)
                raise RuntimeError(f'lost sign {sign} during approach')
            if last_dx is not None and abs(last_dx) > EDGE_RECOVER_DX_PX and lost_streak <= EDGE_RECOVER_MAX_PULSES:
                rot_kind = 'rot_r' if last_dx > 0 else 'rot_l'
                print(
                    f'[SIGN_APPROACH] step={step} lost_streak={lost_streak} '
                    f'edge_recover={rot_kind} (last_dx={last_dx:+.1f}px)',
                    flush=True,
                )
                session.pulse(rot_kind, n=1, speed=0.35, dur=0.07, gap=0.20)
            else:
                print(f'[SIGN_APPROACH] step={step} lost_streak={lost_streak} fallback=back', flush=True)
                session.pulse('back', n=1, speed=0.35, dur=0.07, gap=0.20)
            continue
        lost_streak = 0
        img_cx = m['img_w'] / 2.0
        dx = m['cx'] - img_cx
        last_dx = dx
        h_px = m['height_px']
        print(f'[SIGN_APPROACH] step={step} dict={m["marker_dict"]} dx={dx:+.1f}px h={h_px:.1f}px (target {target_height_px:.1f})', flush=True)
        if h_px >= target_height_px and abs(dx) <= 45.0:
            aligned_marker = m
            session.frame(f'sign{sign}_aligned.jpg', wait=0.35)
            break
        if abs(dx) > 45.0:
            rot_kind = 'rot_l' if dx < 0 else 'rot_r'
            dur = 0.08 if abs(dx) > 100.0 else 0.06
            session.pulse(rot_kind, n=1, speed=0.35, dur=dur, gap=0.20)
        else:
            dur = 0.09 if h_px < target_height_px * 0.75 else 0.06
            session.pulse('fwd', n=1, speed=0.35, dur=dur, gap=0.20)
    if aligned_marker is None:
        raise RuntimeError(f'sign {sign} approach step budget ({max_approach_steps}) exceeded')

    # Phase E: Lower smoothly to floor-touch with gripper closed, then arm release and open s1=2000.
    assert_gripper_closed(session.pwm, context='before_place_lower')
    session.smooth_to({**preset['place_pre'], '1': carry_s1}, max_step=140, pause=0.25)
    session.smooth_to({**preset['place_touch'], '1': carry_s1}, max_step=140, pause=0.25)
    session._sleep(0.40)

    session.arm_release()
    session.smooth_to(preset['place_release'], max_step=140, pause=0.25)
    session._sleep(0.50)

    # Lift & retract cleanly, back up slightly, and snap post-place verification frame.
    retract_mid = dict(preset['place_pre'])
    retract_mid['1'] = GRIPPER_OPEN_PWM
    session.smooth_to(retract_mid, max_step=140, pause=0.25)
    session.smooth_to(preset['place_retract'], max_step=140, pause=0.25)
    session.pulse('back', n=2, speed=0.35, dur=0.09, gap=0.22)
    verify_file = f'post_place_verify_sign{sign}.jpg'
    session.frame(verify_file, wait=0.45)
    return {
        'sign': sign,
        'marker_dict': aligned_marker['marker_dict'],
        'aligned_marker': {
            'id': aligned_marker['id'],
            'marker_dict': aligned_marker['marker_dict'],
            'cx': round(aligned_marker['cx'], 1),
            'height_px': round(aligned_marker['height_px'], 1),
        },
        'verify_image': verify_file,
    }


def run_door_check_auto_wb(
    session: RobotSession,
    sign: int | None,
    *,
    marker_dict: str = 'auto',
) -> dict[str, Any]:
    """Auto WB=1 doorway/sign check before switching to WB=3800 K for handover pick."""
    frame_bytes = session.frame('door_check_auto_wb.jpg', wait=0.45)
    info: dict[str, Any] = {'image': 'door_check_auto_wb.jpg', 'sign_detected': False, 'marker_dict': None}
    if sign is None:
        return info

    marker = detect_aruco_sign(frame_bytes, sign, marker_dict=marker_dict)
    found_pan = 1500
    if marker is None:
        for pan in (1250, 1750):
            session.smooth_to({'6': pan}, max_step=200, pause=0.25)
            m = detect_aruco_sign(session.frame(wait=0.40), sign, marker_dict=marker_dict)
            if m is not None:
                marker = m
                found_pan = pan
                break
        session.smooth_to({'6': 1500}, max_step=200, pause=0.25)

    if marker is not None:
        info['sign_detected'] = True
        info['marker_dict'] = marker['marker_dict']
        info['pan'] = found_pan
        info['cx'] = round(marker['cx'], 1)
        info['height_px'] = round(marker['height_px'], 1)
        if found_pan != 1500:
            rot_kind = 'rot_r' if found_pan < 1500 else 'rot_l'
            for _ in range(6):
                m = detect_aruco_sign(session.frame(wait=0.35), sign, marker_dict=marker_dict)
                if m is not None and abs(m['cx'] - m['img_w'] / 2.0) <= 90.0:
                    break
                session.pulse(rot_kind, n=1, speed=0.35, dur=0.07, gap=0.20)
    return info


# ---- Unified orchestrator ---------------------------------------------------------------------

def build_dry_run_plan(
    *,
    mode: str,
    rig: str,
    sign: int | None,
    direction: str,
    min_battery_mv: int,
    skip_far: bool,
    remote_door_script: str = REMOTE_DOOR_SCRIPT_DEFAULT,
    remote_runtime: str = REMOTE_RUNTIME_DEFAULT,
    remote_ras2_optics: str = REMOTE_RAS2_OPTICS_DEFAULT,
    remote_lens: str | None = None,
    stop_distance_cm: float | None = None,
    fwd_step_cm: float | None = None,
) -> dict[str, Any]:
    preset = RIG_PRESETS[rig]
    handoff_pose = logical_to_raw_handoff_pose(rig, preset['verify_closed'])
    plan: dict[str, Any] = {
        'mode': mode,
        'rig': rig,
        'sign': sign,
        'direction': direction,
        's4_cap': preset['s4_cap'],
        's4_offset_pwm': preset['s4_offset_pwm'],
        'min_battery_mv': max(MIN_BATTERY_FLOOR_MV, int(min_battery_mv)),
        'handoff_pose': handoff_pose,
    }
    if mode == 'pick':
        plan['planned_steps'] = [
            'battery_check_ssh',
            'set_wb_3800K',
            'stage1_pick_skip_far' if skip_far else 'stage1_pick_far_and_near',
            'verify_pan_1250_and_1500',
            'restore_auto_wb',
        ]
    elif mode == 'pick-and-sign-place':
        plan['planned_steps'] = [
            'battery_check_ssh',
            'set_wb_3800K',
            'stage1_pick_skip_far' if skip_far else 'stage1_pick_far_and_near',
            'assert_gripper_closed_no_init_servos',
            'set_wb_auto',
            f'carry_search_aruco_sign_{sign}',
            'center_and_gentle_approach',
            'floor_touch_open_s1_2000_retract',
            f'snap_post_place_verify_sign{sign}.jpg',
            'restore_auto_wb',
        ]
    elif mode == 'pick-and-door-place':
        plan['remote_door_cmd'] = build_remote_door_place_cmd(
            rig=rig,
            direction=direction,
            handoff_pose=handoff_pose,
            min_battery_mv=min_battery_mv,
            remote_door_script=remote_door_script,
            remote_runtime=remote_runtime,
            remote_ras2_optics=remote_ras2_optics,
            remote_lens=remote_lens,
            stop_distance_cm=stop_distance_cm,
            fwd_step_cm=fwd_step_cm,
        )
        plan['planned_steps'] = [
            'battery_check_ssh',
            'set_wb_3800K',
            'stage1_pick_skip_far' if skip_far else 'stage1_pick_far_and_near',
            'assert_gripper_closed',
            'kill_term_remote_server_keep_stm32_latch',
            'set_wb_auto',
            'remote_track_door_segment_v2_place_on_door_line',
            'restore_auto_wb',
        ]
    elif mode == 'door-to-pick':
        plan['planned_steps'] = [
            'battery_check_ssh',
            'set_wb_auto',
            'doorway_sign_check_auto_wb',
            'set_wb_3800K',
            'stage1_pick_near_first_with_far_fallback',
            'verify_pan_1250_and_1500',
            'restore_auto_wb',
        ]
    return plan


def execute_skill(
    *,
    mode: str,
    rig: str,
    host: str | None,
    cmd_port: int = 8765,
    cam_port: int = 8766,
    ssh_target: str | None = None,
    ssh_config: str | None = None,
    calibration: str | None = None,
    repo_root: str = REPO_ROOT_DEFAULT,
    sign: int | None = None,
    color: str = 'red',
    marker_dict: str = 'auto',
    direction: str | None = None,
    out_dir: str | Path = './green_room_out',
    min_battery_mv: int = MIN_BATTERY_FLOOR_MV,
    skip_far: bool = False,
    skip_pick: bool = False,
    handoff_pose_json: str | None = None,
    dry_run: bool = False,
    cap_s: float = 240.0,
    wb_temp: int | None = None,
    cx: float | None = None,
    cy: float | None = None,
    skip_hold_check: bool = False,
    target_height_px: float = DEFAULT_SIGN_TARGET_HEIGHT_PX,
    remote_door_script: str = REMOTE_DOOR_SCRIPT_DEFAULT,
    remote_runtime: str = REMOTE_RUNTIME_DEFAULT,
    remote_ras2_optics: str = REMOTE_RAS2_OPTICS_DEFAULT,
    remote_lens: str | None = None,
    stop_distance_cm: float | None = None,
    fwd_step_cm: float | None = None,
    # Dependency-injection hooks for offline testing
    check_battery_fn: Callable[[str, str | None, int], int] = check_battery_ssh,
    set_wb_fn: Callable[[str, str | None, str | int], Any] = set_wb_ssh,
    stop_server_fn: Callable[[str, str | None], None] = stop_remote_server_keep_latch_ssh,
    run_door_fn: Callable[[str, str | None, str, float], tuple[int, str, str]] = run_remote_door_place_ssh,
    adapter_factory: Callable[[str, str], Any] | None = None,
    session_factory: Callable[..., RobotSession] | None = None,
) -> dict[str, Any]:
    """Execute one green-room physical skill and always write <out_dir>/summary.json."""
    t_start = time.monotonic()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_direction = direction or RIG_PRESETS[rig]['default_direction']
    resolved_cx = float(RIG_PRESETS[rig]['target_cx'] if cx is None else cx)
    resolved_cy = float(RIG_PRESETS[rig]['target_cy'] if cy is None else cy)
    resolved_pick_wb: str | int = (
        int(wb_temp)
        if wb_temp is not None
        else (COLOR_PROFILES[color]['pick_wb'] if color in COLOR_PROFILES else DEFAULT_WB_TEMP)
    )
    summary: dict[str, Any] = {
        'finished': False,
        'abort_reason': None,
        'mode': mode,
        'rig': rig,
        'color': color,
        'pick_wb': resolved_pick_wb,
        'sign': sign,
        'marker_dict': marker_dict,
        'marker_dict_requested': marker_dict,
        'direction': resolved_direction,
        'target_cx': resolved_cx,
        'target_cy': resolved_cy,
        'wb_restored': False,
        'dry_run': bool(dry_run),
        'wall_s': 0.0,
        'handoff_pose': None,
    }

    session: RobotSession | None = None
    wb_dirty = False

    def _apply_pick_wb() -> None:
        nonlocal wb_dirty
        if not ssh_target:
            return
        set_wb_fn(ssh_target, ssh_config, resolved_pick_wb)
        if resolved_pick_wb == 'auto':
            wb_dirty = False
            summary['wb_restored'] = True
        else:
            wb_dirty = True
            summary['wb_restored'] = False
        if session is not None:
            session._sleep(0.5)

    try:
        if mode not in MODES:
            raise ValueError(f'unsupported mode: {mode}')
        if rig not in RIG_PRESETS:
            raise ValueError(f'unsupported rig: {rig}')
        if color not in COLORS:
            raise ValueError(f'unsupported color: {color} (expected one of {COLORS})')
        if marker_dict not in MARKER_DICTS:
            raise ValueError(f'unsupported marker_dict: {marker_dict} (expected one of {MARKER_DICTS})')
        if int(min_battery_mv) < MIN_BATTERY_FLOOR_MV:
            raise ValueError(f'min_battery_mv={min_battery_mv} is below hardware floor {MIN_BATTERY_FLOOR_MV} mV')
        if float(cap_s) <= 0:
            raise ValueError(f'cap_s must be positive, got {cap_s}')
        if mode == 'pick-and-sign-place' and (sign is None or int(sign) < 0):
            raise ValueError('mode pick-and-sign-place requires non-negative integer --sign')
        if sign is not None and int(sign) < 0:
            raise ValueError(f'--sign must be a non-negative integer, got {sign}')

        validate_rig_preset(rig)

        skip_pick_pose: dict[str, int] | None = None
        if skip_pick:
            if mode != 'pick-and-sign-place':
                raise ValueError('--skip-pick is only supported with mode pick-and-sign-place')
            if not handoff_pose_json:
                raise ValueError('--skip-pick requires --handoff-pose JSON with s1 <= 1700')
            skip_pick_pose = parse_handoff_pose_json(handoff_pose_json, rig)

        if calibration and Path(calibration).exists():
            validate_calibration_offset(rig, calibration)

        if dry_run:
            plan = build_dry_run_plan(
                mode=mode,
                rig=rig,
                sign=sign,
                direction=resolved_direction,
                min_battery_mv=min_battery_mv,
                skip_far=skip_far,
                remote_door_script=remote_door_script,
                remote_runtime=remote_runtime,
                remote_ras2_optics=remote_ras2_optics,
                remote_lens=remote_lens,
                stop_distance_cm=stop_distance_cm,
                fwd_step_cm=fwd_step_cm,
            )
            if skip_pick and skip_pick_pose is not None:
                summary['handoff_pose'] = logical_to_raw_handoff_pose(rig, skip_pick_pose)
                summary['planned_steps'] = [
                    'battery_check_ssh',
                    'attach_session_no_init_servos_lock_gripper',
                    'set_wb_auto',
                    f'carry_search_aruco_sign_{sign}',
                    'center_and_gentle_approach',
                    'floor_touch_open_s1_2000_retract',
                    f'snap_post_place_verify_sign{sign}.jpg',
                    'restore_auto_wb',
                ]
            else:
                summary['handoff_pose'] = plan['handoff_pose']
                summary['planned_steps'] = plan['planned_steps']
            if 'remote_door_cmd' in plan:
                summary['remote_door_cmd'] = plan['remote_door_cmd']
            summary['wb_restored'] = True
            summary['finished'] = True
            return summary

        # Live validation
        if not host:
            raise ValueError('--host is required for live execution')
        if not skip_pick:
            if not calibration:
                raise ValueError('--calibration is required for live execution')
            if not Path(calibration).exists() and adapter_factory is None:
                raise FileNotFoundError(f'calibration file not found: {calibration}')
        if mode == 'pick-and-door-place' and not ssh_target:
            raise ValueError('pick-and-door-place requires --ssh-target for Stage 2 remote handoff')

        if ssh_target:
            summary['battery_mv'] = check_battery_fn(ssh_target, ssh_config, int(min_battery_mv))

        adapter = None
        if not skip_pick:
            if adapter_factory is not None:
                adapter = adapter_factory(repo_root, calibration)
            else:
                repo_resolved = str(Path(repo_root).resolve())
                if repo_resolved not in sys.path:
                    sys.path.insert(0, repo_resolved)
                from real_robot.adapter import Sim2RealAdapter
                adapter = Sim2RealAdapter.from_file(calibration)

        preset = RIG_PRESETS[rig]
        do_init = not skip_pick
        if skip_pick and skip_pick_pose is not None:
            init_pose = dict(skip_pick_pose)
        elif mode == 'door-to-pick':
            init_pose = dict(preset['far'])
        else:
            init_pose = dict(preset['near'] if skip_far else preset['far'])

        if session_factory is not None:
            session = session_factory(
                host=host,
                cmd_port=cmd_port,
                cam_port=cam_port,
                init_pwm=init_pose,
                s4_cap=preset['s4_cap'],
                do_init=do_init,
                out_dir=out_path,
                cap_s=cap_s,
            )
        else:
            repo_resolved = str(Path(repo_root).resolve())
            if repo_resolved not in sys.path:
                sys.path.insert(0, repo_resolved)
            session = RobotSession(
                host,
                cmd_port,
                cam_port,
                init_pose,
                preset['s4_cap'],
                do_init,
                out_path,
                cap_s=cap_s,
            )

        if mode == 'door-to-pick':
            # Step 1: Auto WB=1 doorway/sign check
            if ssh_target:
                set_wb_fn(ssh_target, ssh_config, 'auto')
                summary['wb_restored'] = True
            door_check = run_door_check_auto_wb(session, sign, marker_dict=marker_dict)
            summary['door_check'] = door_check
            if door_check.get('marker_dict'):
                summary['marker_dict'] = door_check['marker_dict']
            # Step 2: Switch to color pick WB and run deterministic pick (--skip-far with FAR fallback)
            _apply_pick_wb()
            logical_pwm, hold_info = run_stage1_pick(
                session,
                adapter,
                rig,
                color=color,
                skip_far=True,
                far_fallback=True,
                target_cx=resolved_cx,
                target_cy=resolved_cy,
                skip_hold_check=skip_hold_check,
            )
            summary['pan_hold_check'] = hold_info
            summary['handoff_pose'] = logical_to_raw_handoff_pose(rig, logical_pwm)
            summary['finished'] = True

        elif mode == 'pick':
            _apply_pick_wb()
            logical_pwm, hold_info = run_stage1_pick(
                session,
                adapter,
                rig,
                color=color,
                skip_far=skip_far,
                far_fallback=False,
                target_cx=resolved_cx,
                target_cy=resolved_cy,
                skip_hold_check=skip_hold_check,
            )
            summary['pan_hold_check'] = hold_info
            summary['handoff_pose'] = logical_to_raw_handoff_pose(rig, logical_pwm)
            summary['finished'] = True

        elif mode == 'pick-and-sign-place':
            if skip_pick and skip_pick_pose is not None:
                session.lock_gripper_for_carry()
                summary['handoff_pose'] = logical_to_raw_handoff_pose(rig, skip_pick_pose)
                if ssh_target:
                    set_wb_fn(ssh_target, ssh_config, 'auto')
                    wb_dirty = False
                    summary['wb_restored'] = True
                    session._sleep(0.5)
            else:
                _apply_pick_wb()
                logical_pwm, hold_info = run_stage1_pick(
                    session,
                    adapter,
                    rig,
                    color=color,
                    skip_far=skip_far,
                    far_fallback=False,
                    target_cx=resolved_cx,
                    target_cy=resolved_cy,
                    skip_hold_check=skip_hold_check,
                )
                summary['pan_hold_check'] = hold_info
                summary['handoff_pose'] = logical_to_raw_handoff_pose(rig, logical_pwm)
                # Switch to Auto WB=1 before searching for wall sign (never init_servos / open s1!)
                if ssh_target:
                    set_wb_fn(ssh_target, ssh_config, 'auto')
                    wb_dirty = False
                    summary['wb_restored'] = True
                    session._sleep(0.5)
            sign_res = run_stage2_sign_place(
                session,
                rig,
                int(sign),
                resolved_direction,
                marker_dict=marker_dict,
                target_height_px=target_height_px,
            )
            summary['sign_place'] = sign_res
            if sign_res.get('marker_dict'):
                summary['marker_dict'] = sign_res['marker_dict']
            summary['finished'] = True

        elif mode == 'pick-and-door-place':
            _apply_pick_wb()
            logical_pwm, hold_info = run_stage1_pick(
                session,
                adapter,
                rig,
                color=color,
                skip_far=skip_far,
                far_fallback=False,
                target_cx=resolved_cx,
                target_cy=resolved_cy,
                skip_hold_check=skip_hold_check,
            )
            summary['pan_hold_check'] = hold_info
            assert_gripper_closed(logical_pwm, context='before_door_handoff')
            handoff_pose = logical_to_raw_handoff_pose(rig, logical_pwm)
            summary['handoff_pose'] = handoff_pose

            # Close local client without init_servos, then SIGTERM server so STM32 keeps gripper latched.
            session.close()
            stop_server_fn(ssh_target, ssh_config)

            # Restore Auto WB=1 before Stage 2 doorway tracker.
            set_wb_fn(ssh_target, ssh_config, 'auto')
            wb_dirty = False
            summary['wb_restored'] = True

            remote_cmd = build_remote_door_place_cmd(
                rig=rig,
                direction=resolved_direction,
                handoff_pose=handoff_pose,
                min_battery_mv=min_battery_mv,
                remote_door_script=remote_door_script,
                remote_runtime=remote_runtime,
                remote_ras2_optics=remote_ras2_optics,
                remote_lens=remote_lens,
                stop_distance_cm=stop_distance_cm,
                fwd_step_cm=fwd_step_cm,
            )
            summary['remote_door_cmd'] = remote_cmd
            remaining_s = max(30.0, float(cap_s) - (time.monotonic() - t_start))
            rc, stdout, stderr = run_door_fn(ssh_target, ssh_config, remote_cmd, remaining_s)
            stage2_out: dict[str, Any] = {'rc': rc, 'stdout_tail': stdout[-1000:], 'stderr_tail': stderr[-500:]}
            lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
            if lines and lines[-1].startswith('{'):
                try:
                    stage2_out['parsed'] = json.loads(lines[-1])
                except json.JSONDecodeError:
                    pass
            (out_path / 'stage2_door_result.json').write_text(json.dumps(stage2_out, indent=2) + '\n')
            summary['stage2_door_rc'] = rc
            if rc != 0:
                raise RuntimeError(f'Stage 2 track_door_segment_v2.py failed (rc={rc}): {stderr.strip()[-200:]}')
            summary['finished'] = True

    except PickVerifyFailedError as exc:
        summary['pan_hold_check'] = exc.hold_info
        summary['abort_reason'] = 'pick_verify_failed'
        summary['finished'] = False
    except Exception as exc:
        summary['abort_reason'] = str(exc)
        summary['finished'] = False
    finally:
        if session is not None:
            try:
                session.close()
            except Exception as close_exc:
                if summary['abort_reason'] is None:
                    summary['abort_reason'] = f'session_close_failed: {close_exc}'
                    summary['finished'] = False

        if not dry_run:
            if ssh_target:
                if wb_dirty or not summary['wb_restored']:
                    try:
                        set_wb_fn(ssh_target, ssh_config, 'auto')
                        summary['wb_restored'] = True
                    except Exception as wb_exc:
                        summary['wb_restored'] = False
                        if summary['abort_reason'] is None:
                            summary['abort_reason'] = f'wb_restore_failed: {wb_exc}'
                            summary['finished'] = False
            else:
                # No SSH target -> WB was never changed from Auto.
                summary['wb_restored'] = True

        summary['wall_s'] = round(time.monotonic() - t_start, 2)
        (out_path / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    return summary


# ---- CLI --------------------------------------------------------------------------------------

def _non_negative_int(value: str) -> int:
    iv = int(value)
    if iv < 0:
        raise argparse.ArgumentTypeError(f'expected non-negative integer, got {value}')
    return iv


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='Unified CLI executor for all 4 green-room physical skills (ras1/ras2/ugrp1).'
    )
    ap.add_argument(
        'mode_pos',
        nargs='?',
        choices=MODES,
        default=None,
        metavar='MODE',
        help=f'Skill mode (positional): {", ".join(MODES)}',
    )
    ap.add_argument(
        '--mode',
        dest='mode_opt',
        choices=MODES,
        default=None,
        help=f'Skill mode (flag form): {", ".join(MODES)}',
    )
    ap.add_argument('--rig', choices=sorted(RIG_PRESETS), required=True)
    ap.add_argument('--color', choices=COLORS, default='red', help='Target cube color: red (default), blue, or yellow')
    ap.add_argument('--host', default=None, help='Robot IP/hostname (required for live runs)')
    ap.add_argument('--cmd-port', type=int, default=8765)
    ap.add_argument('--cam-port', type=int, default=8766)
    ap.add_argument('--ssh-target', default=None, help='Optional SSH alias for battery/WB/Stage-2')
    ap.add_argument('--ssh-config', default=None, help='Optional SSH config file path')
    ap.add_argument('--calibration', default=None, help='Calibration JSON path')
    ap.add_argument('--repo-root', default=REPO_ROOT_DEFAULT, help='Repo root containing real_robot/')
    ap.add_argument('--sign', type=_non_negative_int, default=None, help='Marker sign ID (non-negative int, e.g. 0, 1, 2, 11, 12, 13)')
    ap.add_argument('--marker-dict', choices=MARKER_DICTS, default='auto', help='Marker dictionary: auto (apriltag36h11 + 4x4_50), apriltag36h11, or 4x4_50')
    ap.add_argument('--direction', choices=DIRECTIONS, default=None, help='Search direction (default: left for ras1/ugrp1, right for ras2)')
    ap.add_argument('--out-dir', default='./green_room_out', help='Output directory (writes summary.json)')
    ap.add_argument('--min-battery-mv', type=int, default=MIN_BATTERY_FLOOR_MV, help='Battery cutoff mV (>= 6850)')
    ap.add_argument('--skip-far', action='store_true', help='Skip FAR pan search and start in NEAR pose')
    ap.add_argument('--skip-pick', action='store_true', help='Skip Stage 1 pick and carry already-held cube (pick-and-sign-place; requires --handoff-pose; no init_servos)')
    ap.add_argument('--handoff-pose', default=None, help='JSON logical PWM {"1":..,"3":..,"4":..,"5":..,"6":..} latched on robot (for --skip-pick)')
    ap.add_argument('--dry-run', action='store_true', help='Validate config/plan and write summary.json without robot contact')
    ap.add_argument('--cap-s', type=float, default=240.0, help='Wall-time cap in seconds (default: 240)')
    ap.add_argument('--wb-temp', type=int, default=None, help='Override manual WB Kelvin for Stage 1 pick (default: color profile: red=3800, blue/yellow=auto)')
    ap.add_argument('--cx', type=float, default=None, help='NEAR_ALIGN target cx in warped px (default: rig preset: ras1=304, ras2=270)')
    ap.add_argument('--cy', type=float, default=None, help='NEAR_ALIGN target cy in warped px (default: rig preset: 386)')
    ap.add_argument('--skip-hold-check', action='store_true', help='Skip automatic pan-hold verification after Stage 1 pick (debug only)')
    ap.add_argument('--sign-target-height-px', type=float, default=DEFAULT_SIGN_TARGET_HEIGHT_PX, help=f'Target marker height in px before floor-touch (default: {DEFAULT_SIGN_TARGET_HEIGHT_PX:.0f} for 80mm tags at ~25-30cm standoff)')
    ap.add_argument('--remote-door-script', default=REMOTE_DOOR_SCRIPT_DEFAULT)
    ap.add_argument('--remote-runtime', default=REMOTE_RUNTIME_DEFAULT)
    ap.add_argument('--remote-ras2-optics', default=REMOTE_RAS2_OPTICS_DEFAULT)
    ap.add_argument('--remote-lens', default=None)
    ap.add_argument('--stop-distance-cm', type=float, default=None)
    ap.add_argument('--fwd-step-cm', type=float, default=None)
    return ap


def resolve_mode(ap: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    if args.mode_pos and args.mode_opt and args.mode_pos != args.mode_opt:
        ap.error(f'conflicting modes: positional={args.mode_pos!r} vs --mode={args.mode_opt!r}')
    mode = args.mode_pos or args.mode_opt
    if not mode:
        ap.error('skill mode is required (pass positional MODE or --mode MODE)')
    return mode


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    mode = resolve_mode(ap, args)
    summary = execute_skill(
        mode=mode,
        rig=args.rig,
        host=args.host,
        cmd_port=args.cmd_port,
        cam_port=args.cam_port,
        ssh_target=args.ssh_target,
        ssh_config=args.ssh_config,
        calibration=args.calibration,
        repo_root=args.repo_root,
        sign=args.sign,
        color=args.color,
        marker_dict=args.marker_dict,
        direction=args.direction,
        out_dir=args.out_dir,
        min_battery_mv=args.min_battery_mv,
        skip_far=args.skip_far,
        skip_pick=args.skip_pick,
        handoff_pose_json=args.handoff_pose,
        dry_run=args.dry_run,
        cap_s=args.cap_s,
        wb_temp=args.wb_temp,
        cx=args.cx,
        cy=args.cy,
        skip_hold_check=args.skip_hold_check,
        target_height_px=args.sign_target_height_px,
        remote_door_script=args.remote_door_script,
        remote_runtime=args.remote_runtime,
        remote_ras2_optics=args.remote_ras2_optics,
        remote_lens=args.remote_lens,
        stop_distance_cm=args.stop_distance_cm,
        fwd_step_cm=args.fwd_step_cm,
    )
    print(json.dumps(summary), flush=True)
    return 0 if summary['finished'] and summary['abort_reason'] is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
