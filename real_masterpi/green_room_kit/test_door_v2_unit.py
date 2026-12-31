"""Standalone offline unit tests for door_v2 safety guards and ras1 green-room calibration."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'configs' / 'ras1_green_20261223.json'


def _load_tracker():
    stubs = {
        'green_wall_mapper': {'camera_geometry': None},
        'ras1_door_observation': {'CameraProjection': None, 'door_candidates': None, 'wall_lines': None},
        'run_ras1_door_approach': {
            'AXES': {}, 'RAS2_AXES': {}, 'UGRP1_AXES': {}, 'UGRP1_WRIST': 740,
            'interrupted': False, 'load_ras2_optics': None,
        },
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        for name, attrs in stubs.items():
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            sys.modules[name] = m
        spec = importlib.util.spec_from_file_location('track_door_segment_v2_test', HERE / 'track_door_segment_v2.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_ras1_green_config_deadband_and_hsv():
    cfg = json.loads(CONFIG.read_text())
    assert cfg['robot_id'] == 'ras1'
    assert cfg['sim_no_motion_max'] == pytest.approx(0.30)
    for wheel in cfg['wheels'].values():
        assert wheel['points'][0][0] == pytest.approx(0.30)
    assert cfg['servos']['4']['offset_pwm'] == -100
    v = cfg['vision']
    assert v['red_hue_max'] == 7
    assert v['red_hue_min_high'] == 165
    assert v['red_sat_min'] == 100
    assert v['red_v_min'] == 100
    assert v['red_glare_v_min'] == 235
    assert v['red_glare_sat_min'] == 35
    assert v['approach_oscillation_watchdog'] is False
    assert v['act_max_cube_shift_px'] == pytest.approx(400.0)


def test_handoff_pose_parsing_and_validation():
    t = _load_tracker()
    pose = t.parse_handoff_pose('{"1": 1480, "3": 650, "4": 2000, "5": 1950, "6": 1500}')
    assert pose == {1: 1480, 3: 650, 4: 2000, 5: 1950, 6: 1500}
    with pytest.raises(ValueError):
        t.parse_handoff_pose('{"1": 1480, "3": 650}')  # missing joints
    with pytest.raises(ValueError):
        t.parse_handoff_pose('{"1": 400, "3": 650, "4": 2000, "5": 1950, "6": 1500}')  # out of range


def test_gripper_guard_allows_only_single_armed_release():
    t = _load_tracker()
    calls = []
    guard = t.GripperGuard(types.SimpleNamespace(write_servo=lambda *a: calls.append(a)))
    with pytest.raises(RuntimeError):
        guard.write_servo(1, 2000, 0.5)
    guard.write_servo(3, 740, 0.5)
    guard.arm_release()
    guard.write_servo(1, 2000, 0.65)
    with pytest.raises(RuntimeError):
        guard.write_servo(1, 2000, 0.65)
    assert calls == [(3, 740, 0.5), (1, 2000, 0.65)]
    assert guard.refused == [(1, 2000), (1, 2000)]


def test_battery_glitch_filter():
    t = _load_tracker()
    readings = iter([{'battery_mv': 65528}, {'battery_mv': 65528}, {'battery_mv': 7482}, {'battery_mv': 7450}])
    assert t.read_battery_mv(lambda: next(readings), KeyError) == 7450
    all_bad = iter([{'battery_mv': 65528}] * 10)
    assert t.read_battery_mv(lambda: next(all_bad), KeyError) is None


def test_ras1_safe_s4_clamp_constant():
    src = (HERE / 'track_door_segment_v2.py').read_text()
    assert '--rig' in src and 'ras1' in src
    assert 'place_on_door_line' in src
    assert 'P1_handoff_pose' in src
    assert 'P2_gripper_guard' in src
    assert 'P3_battery_valid_range' in src
    assert 'P4_closed_gripper_required' in src


def test_back_wall_retreat_stall_guard():
    t = _load_tracker()
    aligner = t.DoorSegmentAligner(stop_distance_m=0.38, yaw_tol_deg=5.0)
    seg = {
        'cx_px': 10.0,
        'bearing_deg': 1.0,
        'yaw_err_deg': 12.0,
        'distance_m': 0.30,
        'lateral_m': 0.0,
        'width_m': 0.36,
    }
    # First two retreats stall (distance stays 0.30m -> delta < 0.008m).
    d1 = aligner.decide(seg)
    assert d1[:2] == ('fwd', -1) and d1[3] == 'retreat_for_orbit_clearance'
    d2 = aligner.decide(seg)
    assert d2[:2] == ('fwd', -1) and d2[3] == 'retreat_for_orbit_clearance'
    # Third decision trips back_wall_blocked and skips retreat to orbit sideways instead.
    d3 = aligner.decide(seg)
    assert aligner.back_wall_blocked is True
    assert d3[0] == 'lat' and d3[3] == 'orbit_perpendicular_to_segment'


def test_ras2_green_config_servo_offset_zero():
    cfg = json.loads((HERE / 'configs' / 'ras2_green_oof_v2.json').read_text())
    assert cfg['robot_id'] == 'ras2'
    assert cfg['servos']['4']['offset_pwm'] == 0
    assert cfg['vision']['red_hue_max'] == 7


def test_grasp_deterministic_rig_presets():
    spec = importlib.util.spec_from_file_location('grasp_deterministic_test', HERE / 'grasp_deterministic.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    ras2 = mod.RIG_PRESETS['ras2']
    assert ras2['s4_cap'] == 2400
    for key in ('far', 'near', 'pre', 'verify_closed'):
        assert ras2[key]['4'] <= 2400
    assert ras2['touch_s4'] <= 2400
    assert ras2['mid_lift_s4'] <= 2400

    ras1 = mod.RIG_PRESETS['ras1']
    assert ras1['touch_s4'] == 2030
    assert ras1['s4_cap'] == 2500
    assert ras1['verify_closed']['1'] == 1480
