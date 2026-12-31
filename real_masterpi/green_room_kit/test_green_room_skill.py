"""Offline unit and safety tests for green_room_skill.py."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

KIT_DIR = Path(__file__).resolve().parent
MARKERS_DIR = KIT_DIR / 'markers'
SCRIPT_PATH = KIT_DIR / 'green_room_skill.py'

if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import green_room_skill as grs


# ---- Helpers for mocked live sessions ---------------------------------------------------------

def _make_red_cube_jpeg(cx: int = 304, cy: int = 386, size: int = 80, width: int = 640, height: int = 480) -> bytes:
    """Synthesize a clean BGR JPEG containing a bright red square centered at (cx, cy)."""
    img = np.full((height, width, 3), (40, 140, 40), dtype=np.uint8)  # green room background
    half = size // 2
    x0, x1 = max(0, cx - half), min(width, cx + half)
    y0, y1 = max(0, cy - half), min(height, cy + half)
    img[y0:y1, x0:x1] = (20, 20, 235)  # vivid red in BGR
    # Add a white glare specular spot inside one corner to verify glare-immune bbox center.
    gx0, gx1 = x0 + 4, min(x1, x0 + 16)
    gy0, gy1 = y0 + 4, min(y1, y0 + 16)
    img[gy0:gy1, gx0:gx1] = (240, 240, 255)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


def _make_blank_green_jpeg(width: int = 640, height: int = 480) -> bytes:
    img = np.full((height, width, 3), (40, 140, 40), dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


def _make_aruco_frame_jpeg(
    sign_id: int,
    marker_size: int = 120,
    cx: int = 320,
    cy: int = 240,
    dict_name: str = '4x4_50',
) -> bytes:
    """Render an ArUco/AprilTag marker on a white border card inside a 640x480 frame."""
    img = np.full((480, 640, 3), (50, 130, 50), dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(grs.ARUCO_DICT_MAP[dict_name])
    marker = cv2.aruco.generateImageMarker(dictionary, sign_id, marker_size)
    marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    pad = 24
    x0, y0 = cx - marker_size // 2, cy - marker_size // 2
    img[y0 - pad:y0 + marker_size + pad, x0 - pad:x0 + marker_size + pad] = (255, 255, 255)
    img[y0:y0 + marker_size, x0:x0 + marker_size] = marker_bgr
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


class _IdentityAdapter:
    def transform_frame(self, jpeg_bytes: bytes) -> bytes:
        return jpeg_bytes


class _FakeRobotLink:
    def __init__(self) -> None:
        self.init_calls: list[dict[str, int]] = []
        self.sent_rows: list[dict[str, Any]] = []
        self.stops: list[str] = []
        self.closed = False

    def init_servos(self, pwm: dict[str, int], duration: float) -> dict[str, Any]:
        self.init_calls.append(dict(pwm))
        return {'status': 'applied', 'pwm': dict(pwm)}

    def send(self, row: dict[str, Any]) -> dict[str, Any]:
        self.sent_rows.append(row)
        return {'status': 'applied'}

    def stop(self, reason: str) -> dict[str, Any]:
        self.stops.append(reason)
        return {'status': 'stopped', 'reason': reason}

    def close(self) -> None:
        self.closed = True


class _FakeCameraLink:
    def __init__(self, frame_provider) -> None:
        self._provider = frame_provider
        self.closed = False
        self.reads = 0

    def newest(self):
        self.reads += 1
        data = self._provider(self.reads)
        return ({'t_arrival_laptop': time.monotonic() + 10.0}, data)

    def close(self) -> None:
        self.closed = True


# ---- 1. Servo cap tests across ras1 / ras2 / ugrp1 --------------------------------------------

@pytest.mark.parametrize('rig', ['ras1', 'ras2', 'ugrp1'])
def test_rig_presets_pass_validation_and_caps(rig: str):
    grs.validate_rig_preset(rig)
    preset = grs.RIG_PRESETS[rig]
    offset = preset['s4_offset_pwm']
    for key in grs.POSE_KEYS:
        pose = preset[key]
        s4 = pose['4']
        assert s4 <= preset['s4_cap'], f'{rig}.{key} s4={s4} > {preset["s4_cap"]}'
        assert s4 + offset <= 2400, f'{rig}.{key} raw s4={s4 + offset} > 2400'


def test_ras2_and_ugrp1_hard_s4_cap_2400_all_poses():
    for rig in ('ras2', 'ugrp1'):
        preset = grs.RIG_PRESETS[rig]
        assert preset['s4_offset_pwm'] == 0
        assert preset['s4_cap'] == 2400
        assert preset['far']['4'] == 2320
        assert preset['near']['4'] == 2400
        assert preset['pre']['4'] == 1720
        assert preset['touch']['4'] == 1930
        assert preset['mid_lift']['4'] == 1950
        assert preset['verify_closed']['4'] == 2000
        assert preset['carry_search'] == {'1': 1480, '3': 960, '4': 2100, '5': 1380, '6': 1500}
        for key in grs.POSE_KEYS:
            assert preset[key]['4'] <= 2400
    # ras2 Dec 30 calibrated soft touch PWM (s3=1155, s4=1930, s5=2410)
    ras2 = grs.RIG_PRESETS['ras2']
    for k in ('touch', 'place_touch', 'place_release'):
        assert ras2[k]['3'] == 1155
        assert ras2[k]['4'] == 1930
        assert ras2[k]['5'] == 2410


def test_ras1_offset_and_handoff_conversion():
    ras1 = grs.RIG_PRESETS['ras1']
    assert ras1['s4_offset_pwm'] == -100
    assert ras1['s4_cap'] == 2500
    assert ras1['touch']['4'] == 2030
    assert ras1['verify_closed']['4'] == 2100
    assert ras1['carry_search'] == {'1': 1480, '3': 960, '4': 2200, '5': 1380, '6': 1500}
    assert ras1['default_direction'] == 'left'
    assert grs.RIG_PRESETS['ras2']['default_direction'] == 'right'

    raw = grs.logical_to_raw_handoff_pose('ras1', ras1['verify_closed'])
    assert raw == {'1': 1480, '3': 650, '4': 2000, '5': 1950, '6': 1500}

    raw_r2 = grs.logical_to_raw_handoff_pose('ras2', grs.RIG_PRESETS['ras2']['verify_closed'])
    assert raw_r2 == {'1': 1480, '3': 650, '4': 2000, '5': 1950, '6': 1500}


def test_runtime_s4_cap_and_carry_gripper_guard(tmp_path: Path):
    link = _FakeRobotLink()
    cam = _FakeCameraLink(lambda _: _make_blank_green_jpeg())
    session = grs.RobotSession(
        '127.0.0.1',
        8765,
        8766,
        grs.RIG_PRESETS['ras2']['verify_closed'],
        s4_cap=2400,
        do_init=True,
        out_dir=tmp_path,
        link=link,
        cam=cam,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(ValueError, match='servo 4 cap 2400 exceeded'):
        session.smooth_to({'4': 2401})

    session.lock_gripper_for_carry()
    with pytest.raises(RuntimeError, match='refused gripper open'):
        session.smooth_to({'1': 2000})

    # Arm release explicitly unlocks gripper open for floor-touch release.
    session.arm_release()
    session.smooth_to({'1': 2000})
    assert session.pwm['1'] == 2000
    session.close()
    assert link.closed and cam.closed and link.stops


# ---- 2. Real ArUco DICT_4X4_50 detection on printed sign PNGs ---------------------------------

@pytest.mark.parametrize(
    ('filename', 'expected_id'),
    [
        ('page-2.png', 11),
        ('page-3.png', 12),
        ('page-4.png', 13),
    ],
)
def test_real_aruco_marker_pages_11_12_13(filename: str, expected_id: int):
    png_path = MARKERS_DIR / filename
    assert png_path.exists(), f'missing marker file {png_path}'

    marker = grs.detect_aruco_sign(png_path, expected_id)
    assert marker is not None, f'failed to detect ArUco DICT_4X4_50 ID {expected_id} in {filename}'
    assert marker['id'] == expected_id
    assert marker['marker_dict'] == '4x4_50'
    assert marker['height_px'] > 100.0
    assert marker['width_px'] > 100.0
    assert marker['area_px'] > 10000.0

    # Also verify JPEG bytes input path works identically.
    marker_bytes = grs.detect_aruco_sign(png_path.read_bytes(), expected_id, marker_dict='4x4_50')
    assert marker_bytes is not None and marker_bytes['id'] == expected_id and marker_bytes['marker_dict'] == '4x4_50'

    # Wrong ID must return None.
    wrong_id = 11 if expected_id != 11 else 12
    assert grs.detect_aruco_sign(png_path, wrong_id) is None


@pytest.mark.parametrize('tag_id', [0, 1, 2])
def test_synthetic_apriltag_36h11_detection_ids_0_1_2(tag_id: int):
    jpeg = _make_aruco_frame_jpeg(tag_id, marker_size=140, cx=320, cy=240, dict_name='apriltag36h11')

    # Detect via auto (both dicts) AND explicit apriltag36h11.
    m_auto = grs.detect_aruco_sign(jpeg, tag_id, marker_dict='auto')
    assert m_auto is not None
    assert m_auto['id'] == tag_id
    assert m_auto['marker_dict'] == 'apriltag36h11'
    assert m_auto['height_px'] > 100.0

    m_explicit = grs.detect_aruco_sign(jpeg, tag_id, marker_dict='apriltag36h11')
    assert m_explicit is not None
    assert m_explicit['id'] == tag_id
    assert m_explicit['marker_dict'] == 'apriltag36h11'

    # Wrong ID returns None.
    assert grs.detect_aruco_sign(jpeg, tag_id + 1, marker_dict='apriltag36h11') is None


def test_cli_dry_run_apriltag36h11_sign_0(tmp_path: Path):
    out_dir = tmp_path / 'at36h11_sign0'
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        'pick-and-sign-place',
        '--rig', 'ras1',
        '--host', '<ras1-host>',
        '--sign', '0',
        '--marker-dict', 'apriltag36h11',
        '--out-dir', str(out_dir),
        '--dry-run',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f'stderr={proc.stderr}\nstdout={proc.stdout}'
    summ = json.loads((out_dir / 'summary.json').read_text())
    assert summ['finished'] is True
    assert summ['sign'] == 0
    assert summ['marker_dict'] == 'apriltag36h11'
    assert summ['handoff_pose'] == {'1': 1480, '3': 650, '4': 2000, '5': 1950, '6': 1500}


# ---- 3. CLI --dry-run tests for all 4 modes ---------------------------------------------------

@pytest.mark.parametrize('mode', grs.MODES)
@pytest.mark.parametrize('use_flag_mode', [False, True])
def test_cli_dry_run_all_modes(tmp_path: Path, mode: str, use_flag_mode: bool):
    out_dir = tmp_path / f'{mode}_{"flag" if use_flag_mode else "pos"}'
    cmd = [sys.executable, str(SCRIPT_PATH)]
    if use_flag_mode:
        cmd.extend(['--mode', mode])
    else:
        cmd.append(mode)
    cmd.extend([
        '--rig', 'ras2',
        '--host', '<ras2-host>',
        '--out-dir', str(out_dir),
        '--min-battery-mv', '6850',
        '--cap-s', '240',
        '--dry-run',
    ])
    if mode in ('pick-and-sign-place', 'door-to-pick'):
        cmd.extend(['--sign', '12'])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f'stderr={proc.stderr}\nstdout={proc.stdout}'

    summary_path = out_dir / 'summary.json'
    assert summary_path.exists()
    summ = json.loads(summary_path.read_text())
    for required_key in ('finished', 'abort_reason', 'mode', 'rig', 'sign', 'wb_restored', 'dry_run'):
        assert required_key in summ
    assert summ['finished'] is True
    assert summ['abort_reason'] is None
    assert summ['mode'] == mode
    assert summ['rig'] == 'ras2'
    assert summ['wb_restored'] is True
    assert summ['dry_run'] is True
    assert summ['handoff_pose']['4'] <= 2400
    assert summ['handoff_pose']['1'] <= 1700
    if mode == 'pick-and-door-place':
        assert '--place-on-door-line' in summ['remote_door_cmd']
        assert '--direction right' in summ['remote_door_cmd']


def test_dry_run_rejects_battery_below_floor(tmp_path: Path):
    summ = grs.execute_skill(
        mode='pick',
        rig='ras2',
        host='127.0.0.1',
        out_dir=tmp_path / 'low_batt',
        min_battery_mv=6500,
        dry_run=True,
    )
    assert summ['finished'] is False
    assert '6850' in (summ['abort_reason'] or '')
    assert (tmp_path / 'low_batt' / 'summary.json').exists()


# ---- 4. Mocked session tests: WB ordering, gripper closed, zero init_servos while carrying ----

def test_mocked_pick_and_sign_place_wb_order_and_carry_invariants(tmp_path: Path):
    wb_calls: list[str | int] = []
    link = _FakeRobotLink()

    red_jpeg = _make_red_cube_jpeg(cx=270, cy=386, size=90)
    sign_far_jpeg = _make_aruco_frame_jpeg(11, marker_size=64, cx=320, cy=240)
    sign_close_jpeg = _make_aruco_frame_jpeg(11, marker_size=180, cx=320, cy=240)

    state = {'sign_frames': 0}

    def frame_provider(_n: int) -> bytes:
        # Before Auto WB is restored (Stage 1 pick), return red cube locked at (304, 386).
        if not wb_calls or wb_calls[-1] == 3800:
            return red_jpeg
        # During Stage 2 sign place (Auto WB), first return far sign then close sign at standoff.
        state['sign_frames'] += 1
        return sign_far_jpeg if state['sign_frames'] <= 2 else sign_close_jpeg

    cam = _FakeCameraLink(frame_provider)
    sessions: list[grs.RobotSession] = []

    def make_session(**kwargs):
        s = grs.RobotSession(
            kwargs['host'],
            kwargs['cmd_port'],
            kwargs['cam_port'],
            kwargs['init_pwm'],
            kwargs['s4_cap'],
            kwargs['do_init'],
            kwargs['out_dir'],
            cap_s=kwargs['cap_s'],
            link=link,
            cam=cam,
            sleep_fn=lambda _: None,
        )
        sessions.append(s)
        return s

    out_dir = tmp_path / 'sign_place_mock'
    summ = grs.execute_skill(
        mode='pick-and-sign-place',
        rig='ras2',
        host='198.51.100.10',
        ssh_target='ras2',
        calibration='fake_cal.json',
        sign=11,
        out_dir=out_dir,
        skip_far=True,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls.append(m),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=make_session,
    )

    assert summ['finished'] is True
    assert summ['abort_reason'] is None
    assert summ['wb_restored'] is True
    assert summ['marker_dict'] == '4x4_50'
    # WB ordering: 3800 K for Stage 1 pick -> auto for Stage 2 sign place.
    assert wb_calls[0] == 3800
    assert wb_calls[-1] == 'auto'
    # init_servos called ONLY once at start, NEVER while carrying.
    assert len(link.init_calls) == 1
    assert sessions[0].init_servos_calls == 1
    # Every sent row respected ras2 s4 <= 2400.
    assert all(row['pwm']['4'] <= 2400 for row in link.sent_rows)
    # After pinch closed (first s1 <= 1700), s1 stayed <= 1700 through every motion until floor-touch release.
    s1_series = [row['pwm']['1'] for row in link.sent_rows]
    first_closed = next(i for i, v in enumerate(s1_series) if v <= 1700)
    # Find the release transition back to > 1700; during carry (between pinch and floor-touch), s1 <= 1700.
    reopen_idx = next(i for i in range(first_closed + 1, len(s1_series)) if s1_series[i] > 1700)
    # Ensure wheels moved (approach) strictly while s1 <= 1700.
    wheel_moves_during_carry = [
        row for row in link.sent_rows[first_closed:reopen_idx]
        if any(abs(w) > 0 for w in row['wheels'])
    ]
    assert wheel_moves_during_carry, 'expected approach wheel pulses while carrying'
    assert all(row['pwm']['1'] <= 1700 for row in wheel_moves_during_carry)
    # Release happened only at ras2 calibrated floor-touch pose (s3=1155, s4=1930, s5=2410).
    assert link.sent_rows[reopen_idx]['pwm']['3'] == 1155
    assert link.sent_rows[reopen_idx]['pwm']['4'] == 1930
    assert link.sent_rows[reopen_idx]['pwm']['5'] == 2410
    # Required verification images written.
    assert (out_dir / 'verify_pan_1250.jpg').exists()
    assert (out_dir / 'verify_pan_1500.jpg').exists()
    assert (out_dir / 'post_place_verify_sign11.jpg').exists()
    assert (out_dir / 'summary.json').exists()
    assert link.closed and cam.closed and link.stops


def test_mocked_pick_and_sign_place_apriltag36h11_id0_auto_dict(tmp_path: Path):
    wb_calls: list[str | int] = []
    link = _FakeRobotLink()
    red_jpeg = _make_red_cube_jpeg(cx=270, cy=386, size=90)
    tag0_jpeg = _make_aruco_frame_jpeg(0, marker_size=180, cx=320, cy=240, dict_name='apriltag36h11')
    cam = _FakeCameraLink(lambda _n: red_jpeg if (not wb_calls or wb_calls[-1] == 3800) else tag0_jpeg)

    def make_session(**kwargs):
        return grs.RobotSession(
            kwargs['host'],
            kwargs['cmd_port'],
            kwargs['cam_port'],
            kwargs['init_pwm'],
            kwargs['s4_cap'],
            kwargs['do_init'],
            kwargs['out_dir'],
            cap_s=kwargs['cap_s'],
            link=link,
            cam=cam,
            sleep_fn=lambda _: None,
        )

    out_dir = tmp_path / 'sign0_apriltag_mock'
    summ = grs.execute_skill(
        mode='pick-and-sign-place',
        rig='ras2',
        host='198.51.100.10',
        ssh_target='ras2',
        calibration='fake_cal.json',
        sign=0,
        marker_dict='auto',
        out_dir=out_dir,
        skip_far=True,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls.append(m),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=make_session,
    )

    assert summ['finished'] is True
    assert summ['sign'] == 0
    assert summ['marker_dict'] == 'apriltag36h11'
    assert summ['marker_dict_requested'] == 'auto'
    assert summ['wb_restored'] is True
    assert wb_calls == [3800, 'auto']
    assert (out_dir / 'post_place_verify_sign0.jpg').exists()


def test_mocked_pick_and_door_place_sequence_and_handoff(tmp_path: Path):
    events: list[tuple[str, Any]] = []
    link = _FakeRobotLink()
    cam = _FakeCameraLink(lambda _: _make_red_cube_jpeg(cx=304, cy=386, size=90))

    def make_session(**kwargs):
        return grs.RobotSession(
            kwargs['host'],
            kwargs['cmd_port'],
            kwargs['cam_port'],
            kwargs['init_pwm'],
            kwargs['s4_cap'],
            kwargs['do_init'],
            kwargs['out_dir'],
            cap_s=kwargs['cap_s'],
            link=link,
            cam=cam,
            sleep_fn=lambda _: None,
        )

    out_dir = tmp_path / 'door_place_mock'
    summ = grs.execute_skill(
        mode='pick-and-door-place',
        rig='ras1',
        host='198.51.100.11',
        ssh_target='ras1',
        calibration='fake_cal.json',
        out_dir=out_dir,
        skip_far=True,
        check_battery_fn=lambda _t, _c, _m: 7500,
        set_wb_fn=lambda _t, _c, m: events.append(('wb', m)),
        stop_server_fn=lambda _t, _c: events.append(('kill_term', True)),
        run_door_fn=lambda _t, _c, cmd, _to: (
            events.append(('door_cmd', cmd)) or (0, '{"status":"placed_on_door_line"}\n', '')
        ),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=make_session,
    )

    assert summ['finished'] is True
    assert summ['wb_restored'] is True
    # Strict handoff order: WB=3800 -> kill -TERM -> WB=auto -> track_door_segment_v2.py
    assert [e[0] for e in events] == ['wb', 'kill_term', 'wb', 'door_cmd']
    assert events[0][1] == 3800
    assert events[2][1] == 'auto'
    door_cmd = events[3][1]
    assert 'track_door_segment_v2.py' in door_cmd
    assert '--place-on-door-line' in door_cmd
    assert '--direction left' in door_cmd
    assert '--min-battery-mv 6850' in door_cmd
    # ras1 logical s4=2100 -> raw handoff s4=2000, s1=1480 <= 1700.
    assert summ['handoff_pose'] == {'1': 1480, '3': 650, '4': 2000, '5': 1950, '6': 1500}
    assert (out_dir / 'stage2_door_result.json').exists()


def test_mocked_door_to_pick_wb_order_and_far_fallback(tmp_path: Path):
    wb_calls: list[str | int] = []
    link = _FakeRobotLink()
    sign_jpeg = _make_aruco_frame_jpeg(11, marker_size=100, cx=320, cy=240)
    blank_jpeg = _make_blank_green_jpeg()
    red_jpeg = _make_red_cube_jpeg(cx=270, cy=386, size=90)

    state = {'wb3800_reads': 0}

    def frame_provider(_n: int) -> bytes:
        if not wb_calls or wb_calls[-1] == 'auto':
            return sign_jpeg
        # First read in WB=3800 (NEAR_PROBE) returns blank -> triggers FAR fallback!
        state['wb3800_reads'] += 1
        if state['wb3800_reads'] == 1:
            return blank_jpeg
        return red_jpeg

    cam = _FakeCameraLink(frame_provider)

    def make_session(**kwargs):
        return grs.RobotSession(
            kwargs['host'],
            kwargs['cmd_port'],
            kwargs['cam_port'],
            kwargs['init_pwm'],
            kwargs['s4_cap'],
            kwargs['do_init'],
            kwargs['out_dir'],
            cap_s=kwargs['cap_s'],
            link=link,
            cam=cam,
            sleep_fn=lambda _: None,
        )

    out_dir = tmp_path / 'door_to_pick_mock'
    summ = grs.execute_skill(
        mode='door-to-pick',
        rig='ras2',
        host='198.51.100.10',
        ssh_target='ras2',
        calibration='fake_cal.json',
        sign=11,
        out_dir=out_dir,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls.append(m),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=make_session,
    )

    assert summ['finished'] is True
    assert summ['wb_restored'] is True
    # Auto WB check -> WB=3800 K pick -> Auto WB restored in finally.
    assert wb_calls == ['auto', 3800, 'auto']
    assert summ['door_check']['sign_detected'] is True
    assert (out_dir / 'door_check_auto_wb.jpg').exists()
    assert (out_dir / 'after_far.jpg').exists()  # proves FAR fallback ran!
    assert (out_dir / 'verify_pan_1250.jpg').exists()
    assert (out_dir / 'verify_pan_1500.jpg').exists()


def test_miss_streak_abort_still_restores_auto_wb_and_stops_wheels(tmp_path: Path):
    wb_calls: list[str | int] = []
    link = _FakeRobotLink()
    cam = _FakeCameraLink(lambda _: _make_blank_green_jpeg())

    def make_session(**kwargs):
        return grs.RobotSession(
            kwargs['host'],
            kwargs['cmd_port'],
            kwargs['cam_port'],
            kwargs['init_pwm'],
            kwargs['s4_cap'],
            kwargs['do_init'],
            kwargs['out_dir'],
            cap_s=kwargs['cap_s'],
            link=link,
            cam=cam,
            sleep_fn=lambda _: None,
        )

    out_dir = tmp_path / 'miss_abort'
    summ = grs.execute_skill(
        mode='pick',
        rig='ras2',
        host='198.51.100.10',
        ssh_target='ras2',
        calibration='fake_cal.json',
        out_dir=out_dir,
        skip_far=True,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls.append(m),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=make_session,
    )

    assert summ['finished'] is False
    assert 'after 6 back pulses' in (summ['abort_reason'] or '')
    assert summ['wb_restored'] is True
    assert wb_calls == [3800, 'auto']
    assert link.closed and cam.closed and link.stops
    assert (out_dir / 'near_not_found.jpg').exists()
    assert (out_dir / 'summary.json').exists()


def test_rig_default_cx_cy_and_cli_override(tmp_path: Path):
    assert grs.RIG_PRESETS['ras1']['target_cx'] == 304.0
    assert grs.RIG_PRESETS['ras2']['target_cx'] == 270.0
    assert grs.RIG_PRESETS['ras2']['target_cy'] == 386.0

    out_dir = tmp_path / 'cx_override'
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            'pick',
            '--rig', 'ras2',
            '--cx', '268.5',
            '--cy', '382.0',
            '--out-dir', str(out_dir),
            '--dry-run',
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    summ = json.loads((out_dir / 'summary.json').read_text())
    assert summ['target_cx'] == 268.5
    assert summ['target_cy'] == 382.0


def test_verify_pan_hold_synthetic_and_recorded_frames():
    # Rigidly held cube at bottom edge moves < 5 px across pan 1250 -> 1500.
    held_1250 = _make_red_cube_jpeg(cx=326, cy=455, size=50)
    held_1500 = _make_red_cube_jpeg(cx=328, cy=454, size=50)
    ok, info = grs.verify_pan_hold(held_1250, held_1500)
    assert ok is True and info['shift_px'] < 10.0

    # Dropped cube on floor shifts ~200 px across pan 1250 -> 1500.
    drop_1250 = _make_red_cube_jpeg(cx=70, cy=340, size=70)
    drop_1500 = _make_red_cube_jpeg(cx=280, cy=345, size=70)
    ok_drop, info_drop = grs.verify_pan_hold(drop_1250, drop_1500)
    assert ok_drop is False and info_drop['shift_px'] > 150.0

    # Missing cube in one pan frame fails.
    ok_miss, info_miss = grs.verify_pan_hold(_make_blank_green_jpeg(), held_1500)
    assert ok_miss is False and info_miss['reason'] == 'cube_missing_in_pan_verify'

    # If real recorded hold/miss frames exist in scratch, verify against them too!
    ras1_hold_dir = KIT_DIR.parent / 'green_room_ras1_20261223'
    if (ras1_hold_dir / 'verify_pan_1250.jpg').exists() and (ras1_hold_dir / 'verify_pan_1500.jpg').exists():
        ok_r1, info_r1 = grs.verify_pan_hold(
            (ras1_hold_dir / 'verify_pan_1250.jpg').read_bytes(),
            (ras1_hold_dir / 'verify_pan_1500.jpg').read_bytes(),
        )
        assert ok_r1 is True and info_r1['shift_px'] < 10.0

    ras2_miss_dir = KIT_DIR / 'runs' / 'ras2_sign0_live_1'
    if (ras2_miss_dir / 'verify_pan_1250.jpg').exists() and (ras2_miss_dir / 'verify_pan_1500.jpg').exists():
        ok_r2, info_r2 = grs.verify_pan_hold(
            (ras2_miss_dir / 'verify_pan_1250.jpg').read_bytes(),
            (ras2_miss_dir / 'verify_pan_1500.jpg').read_bytes(),
        )
        assert ok_r2 is False and info_r2['shift_px'] > 150.0


def test_dropped_cube_aborts_before_stage2_sign_place(tmp_path: Path):
    wb_calls: list[str | int] = []
    link = _FakeRobotLink()
    locked_jpeg = _make_red_cube_jpeg(cx=270, cy=386, size=90)
    drop_1250 = _make_red_cube_jpeg(cx=65, cy=340, size=75)
    drop_1500 = _make_red_cube_jpeg(cx=280, cy=345, size=75)
    tag0_jpeg = _make_aruco_frame_jpeg(0, marker_size=180, cx=320, cy=240, dict_name='apriltag36h11')

    # Track pan servo in link.sent_rows to return shifted floor cube during pan=1250 verify!
    def frame_provider(_n: int) -> bytes:
        if wb_calls and wb_calls[-1] == 'auto':
            return tag0_jpeg
        if link.sent_rows and link.sent_rows[-1]['pwm']['6'] == 1250:
            return drop_1250
        # After pan=1250 happened, next frame is pan=1500 with floor cube back at x=280.
        if any(row['pwm']['6'] == 1250 for row in link.sent_rows):
            return drop_1500
        return locked_jpeg

    cam = _FakeCameraLink(frame_provider)

    def make_session(**kwargs):
        return grs.RobotSession(
            kwargs['host'],
            kwargs['cmd_port'],
            kwargs['cam_port'],
            kwargs['init_pwm'],
            kwargs['s4_cap'],
            kwargs['do_init'],
            kwargs['out_dir'],
            cap_s=kwargs['cap_s'],
            link=link,
            cam=cam,
            sleep_fn=lambda _: None,
        )

    out_dir = tmp_path / 'dropped_abort'
    summ = grs.execute_skill(
        mode='pick-and-sign-place',
        rig='ras2',
        host='198.51.100.10',
        ssh_target='ras2',
        calibration='fake_cal.json',
        sign=0,
        marker_dict='apriltag36h11',
        out_dir=out_dir,
        skip_far=True,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls.append(m),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=make_session,
    )

    assert summ['finished'] is False
    assert summ['abort_reason'] == 'pick_verify_failed'
    assert summ['pan_hold_check']['ok'] is False
    assert summ['pan_hold_check']['shift_px'] > 150.0
    assert summ['wb_restored'] is True
    assert wb_calls == [3800, 'auto']
    # Must NOT have entered Stage 2 or created post_place_verify_sign0.jpg.
    assert 'sign_place' not in summ
    assert not (out_dir / 'post_place_verify_sign0.jpg').exists()
    assert link.closed and cam.closed and link.stops

    # Debug flag --skip-hold-check bypasses the abort.
    wb_calls2: list[str | int] = []
    link2 = _FakeRobotLink()

    def frame_provider2(_n: int) -> bytes:
        if wb_calls2 and wb_calls2[-1] == 'auto':
            return tag0_jpeg
        if link2.sent_rows and link2.sent_rows[-1]['pwm']['6'] == 1250:
            return drop_1250
        if any(row['pwm']['6'] == 1250 for row in link2.sent_rows):
            return drop_1500
        return locked_jpeg

    cam2 = _FakeCameraLink(frame_provider2)
    out_dir2 = tmp_path / 'dropped_skip_check'
    summ2 = grs.execute_skill(
        mode='pick-and-sign-place',
        rig='ras2',
        host='198.51.100.10',
        ssh_target='ras2',
        calibration='fake_cal.json',
        sign=0,
        marker_dict='apriltag36h11',
        out_dir=out_dir2,
        skip_far=True,
        skip_hold_check=True,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls2.append(m),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=lambda **kw: grs.RobotSession(
            kw['host'], kw['cmd_port'], kw['cam_port'], kw['init_pwm'], kw['s4_cap'],
            kw['do_init'], kw['out_dir'], cap_s=kw['cap_s'], link=link2, cam=cam2, sleep_fn=lambda _: None,
        ),
    )
    assert summ2['finished'] is True
    assert summ2['pan_hold_check']['skipped'] is True
    assert (out_dir2 / 'post_place_verify_sign0.jpg').exists()


def _make_rotated_red_cube_jpeg(cx: int = 275, cy: int = 386, size: int = 80, angle_deg: float = 0.0) -> bytes:
    """Synthesize a red square rotated by angle_deg centered at (cx, cy)."""
    img = np.full((480, 640, 3), (40, 140, 40), dtype=np.uint8)
    box = cv2.boxPoints(((float(cx), float(cy)), (float(size), float(size)), float(angle_deg)))
    cv2.fillConvexPoly(img, np.int32(np.round(box)), (20, 20, 235))
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


def test_diamond_cube_detection_and_auto_orbit(tmp_path: Path):
    flat_jpeg = _make_rotated_red_cube_jpeg(cx=270, cy=386, size=80, angle_deg=0.0)
    diamond_jpeg = _make_rotated_red_cube_jpeg(cx=270, cy=386, size=80, angle_deg=45.0)

    flat_err = grs.detect_cube_flat_err_deg(flat_jpeg)
    diamond_err = grs.detect_cube_flat_err_deg(diamond_jpeg)
    assert flat_err is not None and flat_err < 5.0
    assert diamond_err is not None and diamond_err > 40.0

    # Mock NEAR_ALIGN: first frame shows 45-deg diamond, after orbit frames show flat face.
    link = _FakeRobotLink()
    state = {'reads': 0}

    def frame_provider(_n: int) -> bytes:
        state['reads'] += 1
        return diamond_jpeg if state['reads'] == 1 else flat_jpeg

    cam = _FakeCameraLink(frame_provider)
    out_dir = tmp_path / 'diamond_orbit'
    summ = grs.execute_skill(
        mode='pick',
        rig='ras2',
        host='198.51.100.10',
        ssh_target='ras2',
        calibration='fake_cal.json',
        out_dir=out_dir,
        skip_far=True,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, _m: None,
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=lambda **kw: grs.RobotSession(
            kw['host'], kw['cmd_port'], kw['cam_port'], kw['init_pwm'], kw['s4_cap'],
            kw['do_init'], kw['out_dir'], cap_s=kw['cap_s'], link=link, cam=cam, sleep_fn=lambda _: None,
        ),
    )

    assert summ['finished'] is True
    # Confirm str_r (n=2) + rot_l (n=2) orbit pulses fired before lowering arm!
    wheel_rows = [row['wheels'] for row in link.sent_rows if any(abs(w) > 0 for w in row['wheels'])]
    str_r_rows = [w for w in wheel_rows if w[0] > 0 and w[1] < 0 and w[2] < 0 and w[3] > 0]
    rot_l_rows = [w for w in wheel_rows if w[0] < 0 and w[1] > 0 and w[2] < 0 and w[3] > 0]
    assert len(str_r_rows) == 2
    assert len(rot_l_rows) == 2


def test_skip_pick_handoff_validation_and_carry_without_init_servos(tmp_path: Path):
    # Missing --handoff-pose fails cleanly.
    s_missing = grs.execute_skill(
        mode='pick-and-sign-place',
        rig='ras2',
        host='127.0.0.1',
        sign=0,
        skip_pick=True,
        out_dir=tmp_path / 'sp_missing',
        dry_run=True,
    )
    assert s_missing['finished'] is False and '--handoff-pose' in (s_missing['abort_reason'] or '')

    # Open gripper s1 > 1700 refused.
    with pytest.raises(RuntimeError, match='not closed'):
        grs.parse_handoff_pose_json('{"1":1900,"3":650,"4":2000,"5":1950,"6":1500}', 'ras2')

    # ras2 s4 > 2400 refused.
    with pytest.raises(ValueError, match='exceeds s4_cap=2400'):
        grs.parse_handoff_pose_json('{"1":1480,"3":650,"4":2450,"5":1950,"6":1500}', 'ras2')

    # Live mocked skip-pick carry to AprilTag 36h11 ID 0: ZERO init_servos, Auto WB=1 immediately, s1 locked!
    wb_calls: list[str | int] = []
    link = _FakeRobotLink()
    tag0_far = _make_aruco_frame_jpeg(0, marker_size=64, cx=320, cy=240, dict_name='apriltag36h11')
    tag0_close = _make_aruco_frame_jpeg(0, marker_size=180, cx=320, cy=240, dict_name='apriltag36h11')
    state = {'reads': 0}

    def frame_provider(_n: int) -> bytes:
        state['reads'] += 1
        return tag0_far if state['reads'] <= 2 else tag0_close

    cam = _FakeCameraLink(frame_provider)
    out_dir = tmp_path / 'sp_live_mock'
    handoff = '{"1":1420,"3":650,"4":2000,"5":1950,"6":1500}'
    summ = grs.execute_skill(
        mode='pick-and-sign-place',
        rig='ras2',
        host='198.51.100.20',
        ssh_target='ras2',
        sign=0,
        marker_dict='apriltag36h11',
        skip_pick=True,
        handoff_pose_json=handoff,
        out_dir=out_dir,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls.append(m),
        session_factory=lambda **kw: grs.RobotSession(
            kw['host'], kw['cmd_port'], kw['cam_port'], kw['init_pwm'], kw['s4_cap'],
            kw['do_init'], kw['out_dir'], cap_s=kw['cap_s'], link=link, cam=cam, sleep_fn=lambda _: None,
        ),
    )

    assert summ['finished'] is True
    assert summ['abort_reason'] is None
    assert summ['marker_dict'] == 'apriltag36h11'
    assert summ['wb_restored'] is True
    assert wb_calls == ['auto']
    assert len(link.init_calls) == 0  # ZERO init_servos calls!
    assert all(row['pwm']['4'] <= 2400 for row in link.sent_rows)
    # Gripper stayed at 1420 (never loosened!) until arm reached ras2 floor-touch (s3=1155, s4=1930, s5=2410).
    s1_vals = [row['pwm']['1'] for row in link.sent_rows]
    first_release_step = next(i for i, v in enumerate(s1_vals) if v != 1420)
    assert all(v == 1420 for v in s1_vals[:first_release_step])
    assert link.sent_rows[first_release_step]['pwm']['3'] == 1155
    assert link.sent_rows[first_release_step]['pwm']['4'] == 1930
    assert link.sent_rows[first_release_step]['pwm']['5'] == 2410
    assert s1_vals[-1] == 2000
    assert (out_dir / 'post_place_verify_sign0.jpg').exists()
    assert (out_dir / 'summary.json').exists()


def test_sign_approach_edge_loss_rotates_toward_last_dx(tmp_path: Path):
    """When marker drops off the right frame edge (last_dx > 80), rotate rot_r before backing up."""
    assert grs.DEFAULT_SIGN_TARGET_HEIGHT_PX == 95.0
    link = _FakeRobotLink()
    # Frame 1 (pan=1500 search): marker seen far right (cx=500 -> dx=+180 > 80).
    # Frame 2 (approach step 0): marker briefly lost off right edge (blank frame) -> MUST rotate rot_r!
    # Frame 3 (approach step 1): marker centered and at standoff height (180 px >= 160 px).
    tag0_edge_right = _make_aruco_frame_jpeg(0, marker_size=80, cx=500, cy=240, dict_name='apriltag36h11')
    blank = _make_blank_green_jpeg()
    tag0_centered = _make_aruco_frame_jpeg(0, marker_size=180, cx=320, cy=240, dict_name='apriltag36h11')

    seq = [tag0_edge_right, blank, tag0_centered, tag0_centered, tag0_centered]
    idx = {'i': 0}

    def frame_provider(_n: int) -> bytes:
        i = min(idx['i'], len(seq) - 1)
        idx['i'] += 1
        return seq[i]

    cam = _FakeCameraLink(frame_provider)
    out_dir = tmp_path / 'edge_recover'
    summ = grs.execute_skill(
        mode='pick-and-sign-place',
        rig='ras2',
        host='198.51.100.20',
        ssh_target='ras2',
        sign=0,
        marker_dict='apriltag36h11',
        skip_pick=True,
        handoff_pose_json='{"1":1480,"3":650,"4":2000,"5":1950,"6":1500}',
        out_dir=out_dir,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, _m: None,
        session_factory=lambda **kw: grs.RobotSession(
            kw['host'], kw['cmd_port'], kw['cam_port'], kw['init_pwm'], kw['s4_cap'],
            kw['do_init'], kw['out_dir'], cap_s=kw['cap_s'], link=link, cam=cam, sleep_fn=lambda _: None,
        ),
    )

    assert summ['finished'] is True
    # First wheel pulse during approach MUST be rot_r (w[0]>0, w[1]<0, w[2]>0, w[3]<0), NOT back!
    wheel_rows = [row['wheels'] for row in link.sent_rows if any(abs(w) > 0 for w in row['wheels'])]
    assert wheel_rows, 'expected at least one wheel pulse'
    first_w = wheel_rows[0]
    assert first_w[0] > 0 and first_w[1] < 0 and first_w[2] > 0 and first_w[3] < 0, f'expected rot_r, got {first_w}'


def _make_colored_cube_jpeg(bgr: tuple[int, int, int], cx: int = 270, cy: int = 386, size: int = 90) -> bytes:
    img = np.full((480, 640, 3), (40, 140, 40), dtype=np.uint8)
    half = size // 2
    img[cy - half:cy + half, cx - half:cx + half] = bgr
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize(
    ('color', 'bgr', 'other_color'),
    [
        ('blue', (230, 80, 20), 'red'),
        ('yellow', (20, 230, 235), 'blue'),
    ],
)
def test_color_blue_and_yellow_detection_and_mock_pick(tmp_path: Path, color: str, bgr: tuple[int, int, int], other_color: str):
    cube_jpeg = _make_colored_cube_jpeg(bgr, cx=270, cy=386, size=90)
    b = grs.detect_color_raw(cube_jpeg, color=color)
    assert b is not None and abs(b[1] - 270.0) <= 2.0 and abs(b[2] - 386.0) <= 2.0
    assert grs.detect_color_raw(cube_jpeg, color=other_color) is None
    assert grs.detect_color_raw(_make_blank_green_jpeg(), color=color) is None

    # Mock full pick with --color blue / yellow.
    wb_calls: list[str | int] = []
    link = _FakeRobotLink()
    cam = _FakeCameraLink(lambda _n: cube_jpeg)
    out_dir = tmp_path / f'pick_{color}'
    summ = grs.execute_skill(
        mode='pick',
        rig='ras2',
        color=color,
        host='198.51.100.20',
        ssh_target='ras2',
        calibration='fake_cal.json',
        out_dir=out_dir,
        skip_far=True,
        check_battery_fn=lambda _t, _c, _m: 7600,
        set_wb_fn=lambda _t, _c, m: wb_calls.append(m),
        adapter_factory=lambda _r, _c: _IdentityAdapter(),
        session_factory=lambda **kw: grs.RobotSession(
            kw['host'], kw['cmd_port'], kw['cam_port'], kw['init_pwm'], kw['s4_cap'],
            kw['do_init'], kw['out_dir'], cap_s=kw['cap_s'], link=link, cam=cam, sleep_fn=lambda _: None,
        ),
    )
    assert summ['finished'] is True
    assert summ['color'] == color
    assert summ['wb_restored'] is True
    assert wb_calls[-1] == 'auto'
    assert summ['pan_hold_check']['ok'] is True
    assert summ['pan_hold_check']['color'] == color


def test_recorded_live_blue_cube_detection_zero_fp():
    blue_img = KIT_DIR / 'runs' / 'ras2_blue_check' / 'blue_check_auto.jpg'
    if blue_img.exists():
        b = grs.detect_color_raw(blue_img.read_bytes(), color='blue')
        assert b is not None and b[0] >= 800, f'expected solid blue cube blob, got {b}'
        assert grs.detect_color_raw(blue_img.read_bytes(), color='red') is None

    empty_or_red = KIT_DIR / 'runs' / 'ras2_newfloor_check' / 'far_auto_wb.jpg'
    if empty_or_red.exists():
        assert grs.detect_color_raw(empty_or_red.read_bytes(), color='blue') is None
