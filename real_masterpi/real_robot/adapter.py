"""Unified per-robot Sim2Real adaptation layer (perception + vision + calibration metadata).

Every robot has one profile JSON under `configs/real_robot/<robot_id>.json`:
- Pi side (`real_robot/executor.py`): reads `wheels`, `pulse_scale`, `servos` so every sim
  14-value command produces sim-equivalent physical motion on that robot.
- Laptop side (`Sim2RealAdapter`): reads `camera` and `vision` from the exact same JSON so
  every real camera frame is warped into the simulator's camera model `(K_SIM, D_SIM, -18 deg)`
  and colour/vision filters match the robot's physical environment before reaching `PickBrain`,
  `SignBrain`, `ACT`, or any future multi-robot planner.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from .calibration import (
    ABORT_ON_APPROACH_FAIL_DEFAULT,
    ACT_MAX_CUBE_SHIFT_PX_DEFAULT,
    ACT_MAX_DRIVE_TICKS_DEFAULT,
    ACT_MAX_LATERAL_RUN_DEFAULT,
    APPROACH_DIST_TOL_M_DEFAULT,
    APPROACH_LAT_TOL_M_DEFAULT,
    APPROACH_POS_GATE_M_DEFAULT,
    APPROACH_VISUAL_CLOSED_LOOP_DEFAULT,
    BLUE_V_MIN_DEFAULT,
    BODY_SAT_MIN_DEFAULT,
    DARK_V_MAX_DEFAULT,
    FACE_ALIGN_WIDE_EDGE_M_DEFAULT,
    FACE_ALIGN_YAW_TOL_DEG_DEFAULT,
    LOST_STOP_TICKS_DEFAULT,
    RED_GLARE_SAT_MIN_DEFAULT,
    RED_GLARE_V_MIN_DEFAULT,
    RED_HUE_MAX_DEFAULT,
    RED_HUE_MIN_HIGH_DEFAULT,
    RED_SAT_MIN_DEFAULT,
    RED_V_MIN_DEFAULT,
    SEG5_CLEAN_DEFAULT,
    SKIP_FACE_ALIGN_DEFAULT,
    SURVEY_EARLY_STOP_DEFAULT,
    Calibration,
    CameraConfig,
    VisionConfig,
    load as load_calibration,
)


class Sim2RealAdapter:
    """Applies one robot's perception-side calibration (SimCameraWarp + vision env) transparently."""

    def __init__(
        self,
        calibration: Calibration | None = None,
        *,
        camera: CameraConfig | None = None,
        vision: VisionConfig | None = None,
        calibration_path: str | Path | None = None,
    ):
        self.calibration = calibration
        self.calibration_path = str(calibration_path) if calibration_path is not None else None
        self.camera: CameraConfig = camera if camera is not None else (
            calibration.camera if calibration is not None else CameraConfig()
        )
        self.vision: VisionConfig = vision if vision is not None else (
            calibration.vision if calibration is not None else VisionConfig()
        )
        self._warper = None
        if self.camera.enabled:
            from .camera_warp import SimCameraWarp
            self._warper = SimCameraWarp(
                f_real=self.camera.f_real,
                pitch_offset_deg=self.camera.pitch_offset_deg,
                yaw_offset_deg=self.camera.yaw_offset_deg,
                roll_offset_deg=self.camera.roll_offset_deg,
                cx_real=self.camera.cx_real,
                cy_real=self.camera.cy_real,
                d_real=self.camera.d_real,
                jpeg_quality=self.camera.jpeg_quality,
            )

    @classmethod
    def from_file(cls, path: str | Path, *, camera_overrides: dict | None = None,
                  vision_overrides: dict | None = None) -> 'Sim2RealAdapter':
        cal = load_calibration(path)
        cam = replace(cal.camera, **(camera_overrides or {}))
        vis = replace(cal.vision, **(vision_overrides or {}))
        return cls(cal, camera=cam, vision=vis, calibration_path=path)

    @property
    def frame_transform(self):
        return self._warper

    def transform_frame(self, jpeg: bytes) -> bytes:
        return self._warper(jpeg) if self._warper is not None else jpeg

    def vision_env(self) -> dict[str, str]:
        """Return only non-default UGRP_* environment overrides so sim defaults stay untouched."""
        env: dict[str, str] = {}
        if self.vision.camera_pitch_offset_deg != 0.0:
            env['UGRP_CAMERA_PITCH_OFFSET_DEG'] = str(self.vision.camera_pitch_offset_deg)
        if self.vision.camera_pitch_table:
            env['UGRP_CAMERA_PITCH_TABLE'] = json.dumps([list(r) for r in self.vision.camera_pitch_table])
        if self.vision.approach_posture_commit:
            env['UGRP_APPROACH_POSTURE_COMMIT'] = '1'
        if self.vision.approach_oscillation_watchdog:
            env['UGRP_APPROACH_OSC_WATCHDOG'] = '1'
        if self.vision.area_scale != 1.0:
            env['UGRP_APPROACH_AREA_SCALE'] = str(self.vision.area_scale)
        if self.vision.survey_size_ratio_min > 0.0:
            env['UGRP_SURVEY_SIZE_RATIO_MIN'] = str(self.vision.survey_size_ratio_min)
        if self.vision.approach_contact_target_m > 0.0:
            env['UGRP_APPROACH_CONTACT_TARGET_M'] = str(self.vision.approach_contact_target_m)
        if self.vision.handover_prewarm:
            env['UGRP_HANDOVER_PREWARM'] = '1'
        if self.vision.red_hue_max != RED_HUE_MAX_DEFAULT:
            env['UGRP_RED_HUE_MAX'] = str(self.vision.red_hue_max)
        if self.vision.red_hue_min_high != RED_HUE_MIN_HIGH_DEFAULT:
            env['UGRP_RED_HUE_MIN_HIGH'] = str(self.vision.red_hue_min_high)
        if self.vision.red_sat_min != RED_SAT_MIN_DEFAULT:
            env['UGRP_RED_SAT_MIN'] = str(self.vision.red_sat_min)
        if self.vision.red_v_min != RED_V_MIN_DEFAULT:
            env['UGRP_RED_V_MIN'] = str(self.vision.red_v_min)
        if self.vision.red_glare_v_min != RED_GLARE_V_MIN_DEFAULT:
            env['UGRP_RED_GLARE_V_MIN'] = str(self.vision.red_glare_v_min)
        if self.vision.red_glare_sat_min != RED_GLARE_SAT_MIN_DEFAULT:
            env['UGRP_RED_GLARE_SAT_MIN'] = str(self.vision.red_glare_sat_min)
        if self.vision.blue_v_min != BLUE_V_MIN_DEFAULT:
            env['UGRP_BLUE_V_MIN'] = str(self.vision.blue_v_min)
        if self.vision.dark_v_max != DARK_V_MAX_DEFAULT:
            env['UGRP_DARK_V_MAX'] = str(self.vision.dark_v_max)
        if self.vision.body_sat_min != BODY_SAT_MIN_DEFAULT:
            env['UGRP_BODY_SAT_MIN'] = str(self.vision.body_sat_min)
        if self.vision.seg5_clean != SEG5_CLEAN_DEFAULT:
            env['UGRP_SEG5_CLEAN'] = '1' if self.vision.seg5_clean else '0'
        if self.vision.survey_early_stop != SURVEY_EARLY_STOP_DEFAULT:
            env['UGRP_SURVEY_EARLY_STOP'] = '1' if self.vision.survey_early_stop else '0'
        if self.vision.skip_face_align != SKIP_FACE_ALIGN_DEFAULT:
            env['UGRP_SKIP_FACE_ALIGN'] = '1' if self.vision.skip_face_align else '0'
        if self.vision.abort_on_approach_fail != ABORT_ON_APPROACH_FAIL_DEFAULT:
            env['UGRP_ABORT_ON_APPROACH_FAIL'] = '1' if self.vision.abort_on_approach_fail else '0'
        if self.vision.lost_stop_ticks != LOST_STOP_TICKS_DEFAULT:
            env['UGRP_LOST_STOP_TICKS'] = str(self.vision.lost_stop_ticks)
        if self.vision.act_max_drive_ticks != ACT_MAX_DRIVE_TICKS_DEFAULT:
            env['UGRP_ACT_MAX_DRIVE_TICKS'] = str(self.vision.act_max_drive_ticks)
        if self.vision.act_max_lateral_run != ACT_MAX_LATERAL_RUN_DEFAULT:
            env['UGRP_ACT_MAX_LATERAL_RUN'] = str(self.vision.act_max_lateral_run)
        if self.vision.act_max_cube_shift_px != ACT_MAX_CUBE_SHIFT_PX_DEFAULT:
            env['UGRP_ACT_MAX_CUBE_SHIFT_PX'] = str(self.vision.act_max_cube_shift_px)
        if self.vision.approach_lat_tol_m != APPROACH_LAT_TOL_M_DEFAULT:
            env['UGRP_APPROACH_LAT_TOL_M'] = str(self.vision.approach_lat_tol_m)
        if self.vision.approach_dist_tol_m != APPROACH_DIST_TOL_M_DEFAULT:
            env['UGRP_APPROACH_DIST_TOL_M'] = str(self.vision.approach_dist_tol_m)
        if self.vision.approach_pos_gate_m != APPROACH_POS_GATE_M_DEFAULT:
            env['UGRP_APPROACH_POS_GATE_M'] = str(self.vision.approach_pos_gate_m)
        if self.vision.approach_visual_closed_loop != APPROACH_VISUAL_CLOSED_LOOP_DEFAULT:
            env['UGRP_APPROACH_VISUAL_CLOSED_LOOP'] = '1' if self.vision.approach_visual_closed_loop else '0'
        if self.vision.face_align_wide_edge_m != FACE_ALIGN_WIDE_EDGE_M_DEFAULT:
            env['UGRP_FACE_ALIGN_WIDE_EDGE_M'] = str(self.vision.face_align_wide_edge_m)
        if self.vision.face_align_yaw_tol_deg != FACE_ALIGN_YAW_TOL_DEG_DEFAULT:
            env['UGRP_FACE_ALIGN_YAW_TOL_DEG'] = str(self.vision.face_align_yaw_tol_deg)
        return env

    @contextmanager
    def vision_context(self):
        """Temporarily apply this robot's vision thresholds to process env (inherited by ACT worker)."""
        keys = (
            'UGRP_CAMERA_PITCH_OFFSET_DEG',
            'UGRP_CAMERA_PITCH_TABLE',
            'UGRP_APPROACH_POSTURE_COMMIT',
            'UGRP_APPROACH_OSC_WATCHDOG',
            'UGRP_APPROACH_AREA_SCALE',
            'UGRP_RED_HUE_MAX',
            'UGRP_RED_HUE_MIN_HIGH',
            'UGRP_RED_SAT_MIN',
            'UGRP_RED_V_MIN',
            'UGRP_RED_GLARE_V_MIN',
            'UGRP_RED_GLARE_SAT_MIN',
            'UGRP_BLUE_V_MIN',
            'UGRP_DARK_V_MAX',
            'UGRP_BODY_SAT_MIN',
            'UGRP_SEG5_CLEAN',
            'UGRP_SURVEY_EARLY_STOP',
            'UGRP_SKIP_FACE_ALIGN',
            'UGRP_ABORT_ON_APPROACH_FAIL',
            'UGRP_LOST_STOP_TICKS',
            'UGRP_ACT_MAX_DRIVE_TICKS',
            'UGRP_ACT_MAX_LATERAL_RUN',
            'UGRP_ACT_MAX_CUBE_SHIFT_PX',
            'UGRP_APPROACH_LAT_TOL_M',
            'UGRP_APPROACH_DIST_TOL_M',
            'UGRP_APPROACH_POS_GATE_M',
            'UGRP_APPROACH_VISUAL_CLOSED_LOOP',
            'UGRP_SURVEY_SIZE_RATIO_MIN',
            'UGRP_APPROACH_CONTACT_TARGET_M',
            'UGRP_HANDOVER_PREWARM',
            'UGRP_FACE_ALIGN_WIDE_EDGE_M',
            'UGRP_FACE_ALIGN_YAW_TOL_DEG',
        )
        prev = {k: os.environ.get(k) for k in keys}
        overrides = self.vision_env()
        try:
            for k in keys:
                if k in overrides:
                    os.environ[k] = overrides[k]
                else:
                    os.environ.pop(k, None)
            yield self
        finally:
            for k, old in prev.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

    def summary(self) -> dict:
        out = {
            'calibration_path': self.calibration_path,
            'robot_id': self.calibration.robot_id if self.calibration is not None else None,
            'measured': self.calibration.measured if self.calibration is not None else None,
            'camera': self._warper.config() if self._warper is not None else None,
            'vision': asdict(self.vision),
        }
        if self.calibration is not None:
            out['pulse_scale'] = dict(self.calibration.pulse_scale)
            non_default_servos = {
                str(sid): asdict(cfg)
                for sid, cfg in self.calibration.servos.items()
                if cfg.offset_pwm != 0 or cfg.min_pwm != 500 or cfg.max_pwm != 2500
            }
            if non_default_servos:
                out['servos'] = non_default_servos
        return out

    def preflight_check(
        self,
        jpeg: bytes,
        kind: str,
        *,
        already_warped: bool = True,
        min_dist_m: float = 0.28,
        max_dist_m: float = 1.20,
    ) -> dict:
        """Inspect a start frame before moving: verify target blob is visible, whole (unclipped), and in range."""
        import importlib.util
        import math

        frame = jpeg if already_warped else self.transform_frame(jpeg)
        ac_path = (
            Path(__file__).resolve().parents[1]
            / 'solo_pipeline' / 'harness' / 'approach_survey_v1_parts' / 'approach_core.py'
        )
        spec = importlib.util.spec_from_file_location('ugrp_preflight_approach_core', ac_path)
        ac = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ac)

        with self.vision_context():
            comps = ac.components(frame, kind)
            a_scale = ac.area_scale()

        if not comps:
            return {
                'ok': False,
                'reason': 'no_target_blob',
                'kind': kind,
                'n_blobs': 0,
                'best': None,
                'recommendation': f'Place the {kind} cube 0.35-0.55 m straight ahead of the robot before starting.',
            }

        best = comps[0]
        whole = bool(ac._is_whole(best))
        d_hat_m = float(ac.D_STOP_M * math.sqrt((ac.A_REF_PX * a_scale) / max(1, best['A'])))
        best_info = {
            'A': int(best['A']),
            'cx': round(float(best['cx']), 1),
            'cy': round(float(best['cy']), 1),
            'x0': int(best['x0']),
            'y0': int(best['y0']),
            'x1': int(best['x1']),
            'y1': int(best['y1']),
            'whole': whole,
            'd_hat_m': round(d_hat_m, 3),
        }
        if not whole:
            return {
                'ok': False,
                'reason': 'clipped',
                'kind': kind,
                'n_blobs': len(comps),
                'best': best_info,
                'recommendation': 'Target blob touches the frame edge or fisheye rim (often too close); move cube back to ~0.40-0.55 m.',
            }
        if d_hat_m < min_dist_m:
            return {
                'ok': False,
                'reason': 'too_close',
                'kind': kind,
                'n_blobs': len(comps),
                'best': best_info,
                'recommendation': f'Estimated distance {d_hat_m:.2f} m < {min_dist_m:.2f} m; move cube slightly farther (~0.40-0.55 m).',
            }
        if d_hat_m > max_dist_m:
            return {
                'ok': False,
                'reason': 'too_far',
                'kind': kind,
                'n_blobs': len(comps),
                'best': best_info,
                'recommendation': f'Estimated distance {d_hat_m:.2f} m > {max_dist_m:.2f} m; move cube closer (~0.40-0.55 m).',
            }
        return {
            'ok': True,
            'reason': 'ok',
            'kind': kind,
            'n_blobs': len(comps),
            'best': best_info,
            'recommendation': 'Ready to run.',
        }
