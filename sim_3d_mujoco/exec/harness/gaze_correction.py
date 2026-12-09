"""Code-side gaze correction for the solo approach. DEFAULT OFF.

The rule owns the gaze servos while the robot drives and hands the arm back to
ACT as soon as the robot stands still.  It is a post-processing step on the
ACT action: the four wheels and the gripper servos (1 and 5) are never
touched, only servo 6 (pan) and servos 3 and 4 (tilt).

INPUTS
  * the robot's own RGB frame of the current tick (the cyan target blob), and
  * the robot's own issued command row of the same tick (wheels and PWM).
Nothing else is read.  No simulator evaluation value (contact force, tilt,
clearance, linear speed), no ground truth, no map, no teacher label and no
simulator import ever reaches this rule: the module is plain numpy + OpenCV
and it is imported only when the opt-in flag is given.

OUTPUT
  A new command row whose PWM of servos 3, 4 and 6 is corrected.  The caller
  records that row as the robot's own issued command, so the ACT input
  history stays consistent with what the robot really commanded.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# --- own camera calibration (the robot's own hardware profile) --------------
# sim/masterpi_camera_profile.py holds the measured fisheye intrinsics of the
# physical camera: fx 619.519, fy 622.165 and the principal point of the
# 640x480 raw frame at (287.689, 218.697).  The camera-runtime.json of the
# three recorded episodes stores the MuJoCo form [fx, fy, W/2-cx, H/2-cy] =
# [619.519, 622.165, 32.311, 21.303], which is the same principal point.
# This is the robot's own camera calibration, not a task or ground truth input.
CAMERA_FX_PX = 619.5194540517232
CAMERA_FY_PX = 622.1654884818748
CAMERA_CX_PX = 287.68910608896766
CAMERA_CY_PX = 218.69686648455726
FRAME_W, FRAME_H = 640, 480

# --- cyan contract (the same numbers as harness/m1_color_perception.py) -----
MIN_SATURATION = 150
MIN_VALUE = 45
HUE_LO, HUE_HI = 85, 98
MIN_BLOB_AREA_PX = 120

PWM_MIN, PWM_MAX = 500, 2500


def decode_frame(jpeg):
    """Decode one own RGB JPEG into the BGR frame the cyan contract expects."""
    if not jpeg:
        return None
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (FRAME_H, FRAME_W, 3):
        return None
    return frame


def cyan_centroid(frame):
    """Centre of the largest cyan blob in one own RGB frame, or None.

    The largest connected component of the cyan hue band is the target the
    rule tracks.  A partially visible target is accepted on purpose: when the
    target is leaving the frame the visible part is all the robot has, and
    its centroid is then biased towards the frame interior, which only makes
    the correction more conservative.
    """
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 \
            or frame.shape != (FRAME_H, FRAME_W, 3):
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((HUE_LO, MIN_SATURATION, MIN_VALUE), np.uint8),
                       np.array((HUE_HI, 255, 255), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[index, cv2.CC_STAT_AREA]) < MIN_BLOB_AREA_PX:
        return None
    return float(centroids[index][0]), float(centroids[index][1])


class GazeCorrection:
    """Rule-based gaze correction from own RGB + own issued commands. DEFAULT OFF.

    EVIDENCE (offline measurement on three recorded student episodes, seeds
    90004 / 90005 / 90006, using only their own commands.jsonl and their own
    rgb/r1 frames; no simulator, no ground truth, no evaluation value)

    For every consecutive tick pair the image motion of a static in-scene box
    of the same episode (the second coloured box of that scene: cyan in
    90004, red in 90005 and 90006) was regressed on the robot's own issued
    command changes and on the commanded chassis rate, over 926 tick pairs
    (90004: 568, 90005: 223, 90006: 135):

        d(image x) per PWM of servo 6 : +0.762 +/- 0.027 px/PWM
            per seed  +0.700 (90004)  +0.704 (90005)  +0.972 (90006)
        d(image y) per PWM of servo 3 : +0.844 +/- 0.018 px/PWM
            per seed  +0.849 (90004)  +1.021 (90005)  +0.794 (90006)
        d(image y) per PWM of servo 4 : -0.899 +/- 0.020 px/PWM
            per seed  -0.911 (90004)  -1.195 (90005)  -0.831 (90006)

    The sign is therefore, on 3 seeds of evidence:
      * servo 6 UP moves the target to the RIGHT in the image, so a target
        on the right of the frame needs servo 6 DOWN;
      * servo 3 UP moves the target DOWN in the image, so a target below the
        frame centre needs servo 3 DOWN;
      * servo 4 UP moves the target UP in the image, so a target below the
        frame centre needs servo 4 UP.

    Both recorded losses are that same direction.  Seed 90005 left the frame
    through the bottom edge (centroid y 459.2 at 8.1 s, no cyan at 8.2 s) and
    seed 90006 through the right edge (centroid x 566.9 at 7.7 s, no cyan at
    7.8 s); the pan step issued at that tick was +51 PWM (1329 -> 1380),
    which pushed the target out of the frame in the measured direction.  The
    successful episode (seed 90004) laid the arm down from servo 3/4 =
    730/2365 to 500/2500 about 0.20 m before the box, i.e. it tilted the
    camera down onto the target, the same tilt this rule commands.

    The three gains above are the measured image motion of the target per PWM
    unit, so the PWM change that brings the target back to the optical centre
    is (offset in px) / (gain in px per PWM).
    """

    # Image motion of the target per PWM unit (measured, 3 seeds, see above).
    # The gains are signed: servo 6 up moves the target right, servo 3 up
    # moves it down and servo 4 up moves it up.
    GAIN_SERVO6_PX_PER_PWM = 0.762
    GAIN_SERVO3_PX_PER_PWM = 0.844
    GAIN_SERVO4_PX_PER_PWM = -0.899

    # Central window around the own optical centre.  +-64 px is 10 % of the
    # 640 px frame width.  The two recorded losses happened 240.5 px (seed
    # 90005, bottom) and 279.2 px (seed 90006, right) away from that centre,
    # so the window keeps a 3.7x margin to the recorded loss point, and the
    # window is wider than the target's own blob during the approach (915 to
    # 5700 px of cyan, i.e. a 34 to 76 px diameter), so the rule does not
    # chase the target's own outline.  Inside the window nothing moves.
    WINDOW_PX = 64

    # Largest PWM change per tick.  The servo limit of the port is
    # 2000 PWM/s, i.e. 200 PWM per 0.1 s tick, and the largest pan step in
    # the three recordings is 51 PWM (seed 90006), so this cap never clips a
    # recorded step and stays more than 3x inside the actuator limit.
    MAX_STEP_PWM = 60

    # Consecutive ticks with all four ACT wheels at zero after which the arm
    # is handed back to ACT for the rest of the episode.
    STILL_TICKS = 3

    def __init__(self, *, window_px=None, max_step_pwm=None, still_ticks=None):
        self.window_px = self.WINDOW_PX if window_px is None else int(window_px)
        self.max_step_pwm = self.MAX_STEP_PWM if max_step_pwm is None else int(max_step_pwm)
        self.still_ticks = self.STILL_TICKS if still_ticks is None else int(still_ticks)
        self.still = 0
        self.handed_back = False
        self.handed_back_tick = None
        self.ticks = 0
        self.visible = 0
        self.corrected = 0
        self.last = None

    @staticmethod
    def _clamp(value, low, high):
        return max(low, min(high, value))

    def _step(self, delta):
        """Largest PWM change per tick this rule is allowed to ask for."""
        return max(-self.max_step_pwm, min(self.max_step_pwm, delta))

    @staticmethod
    def _round_step(delta):
        """Round to whole PWM units but keep the sign of a non-zero step.

        A target that sits a fraction of a pixel outside the window must
        still be commanded towards the window, so a non-zero step never
        rounds to zero.
        """
        if not delta:
            return 0
        magnitude = int(math.floor(abs(delta) + 0.5)) or 1
        return magnitude if delta > 0 else -magnitude

    def correction(self, center, pwm):
        """Corrected PWM of servos 3, 4 and 6 for the target at `center`.

        Returns a dict with the corrected PWM, the requested PWM step (the
        step before the end stops of the servos are applied), the offset of
        the target from the optical centre and the offset excess that is
        corrected.  A target inside the central window is left alone: the
        offset excess, not the offset itself, is what is corrected.
        """
        offset_x = center[0] - CAMERA_CX_PX
        offset_y = center[1] - CAMERA_CY_PX
        excess_x = offset_x - self._clamp(offset_x, -self.window_px, self.window_px)
        excess_y = offset_y - self._clamp(offset_y, -self.window_px, self.window_px)

        # Pan: servo 6 up moves the target right, so a target on the right of
        # the frame needs servo 6 down.
        d6 = self._round_step(self._step(-excess_x / self.GAIN_SERVO6_PX_PER_PWM))
        pwm6 = int(self._clamp(pwm['6'] + d6, PWM_MIN, PWM_MAX))

        # Tilt: servo 3 up moves the target down and servo 4 up moves it up, so
        # a target below the frame centre needs servo 3 down and servo 4 up.
        # Both servos take half of the required image motion each.  When one
        # of them already stands at its end stop the other one takes the rest,
        # so a saturated servo does not silently halve the correction.
        need = -excess_y
        applied = {}
        intended = {}
        for servo, gain in (('3', self.GAIN_SERVO3_PX_PER_PWM),
                            ('4', self.GAIN_SERVO4_PX_PER_PWM)):
            step = self._round_step(self._step(need / (2. * gain)))
            intended[servo] = step
            applied[servo] = (int(self._clamp(pwm[servo] + step, PWM_MIN, PWM_MAX))
                              - int(pwm[servo]))

        def lost_motion():
            """Image motion the end stops of the servos swallowed."""
            return (self.GAIN_SERVO3_PX_PER_PWM * (intended['3'] - applied['3'])
                    + self.GAIN_SERVO4_PX_PER_PWM * (intended['4'] - applied['4']))

        lost = lost_motion()
        if abs(lost) > 1.:
            for servo, gain in (('3', self.GAIN_SERVO3_PX_PER_PWM),
                                ('4', self.GAIN_SERVO4_PX_PER_PWM)):
                step = self._round_step(self._step(lost / gain))
                # The intent stays inside the per tick cap, the applied change
                # additionally stays inside the range of the servo.
                intended[servo] = int(self._clamp(intended[servo] + step,
                                                  -self.max_step_pwm, self.max_step_pwm))
                new = int(self._clamp(pwm[servo] + applied[servo] + step, PWM_MIN, PWM_MAX))
                new = int(self._clamp(new, int(pwm[servo]) - self.max_step_pwm,
                                      int(pwm[servo]) + self.max_step_pwm))
                applied[servo] = new - int(pwm[servo])
                lost = lost_motion()
                if abs(lost) <= 1.:
                    break
        return {'pwm': {'3': int(pwm['3'] + applied['3']),
                        '4': int(pwm['4'] + applied['4']),
                        '6': pwm6},
                'requested': {'3': intended['3'], '4': intended['4'], '6': d6},
                'offset_x': offset_x, 'offset_y': offset_y,
                'excess_x': excess_x, 'excess_y': excess_y}

    def apply(self, command, jpeg):
        """Return the command the robot issues this tick.

        `command` is the ACT command of this tick and `jpeg` is the robot's
        own RGB frame of the same tick.  The wheels and the PWM of servos 1
        and 5 are copied unchanged; only servos 3, 4 and 6 may change.  The
        caller records the returned row as the robot's own issued command.
        """
        self.ticks += 1
        pwm = command['pwm']
        if all(w == 0. for w in command['wheels']):
            self.still += 1
        else:
            self.still = 0
        if not self.handed_back and self.still >= self.still_ticks:
            self.handed_back = True
            self.handed_back_tick = self.ticks
        if self.handed_back:
            self.last = {'applied': False, 'reason': 'arm_returned_to_act'}
            return command
        center = cyan_centroid(decode_frame(jpeg))
        if center is None:
            self.last = {'applied': False, 'reason': 'target_not_visible'}
            return command
        self.visible += 1
        plan = self.correction(center, pwm)
        corrected = dict(pwm)
        corrected.update(plan['pwm'])
        applied = corrected != pwm
        if applied:
            self.corrected += 1
        self.last = {'applied': applied,
                     'reason': 'corrected' if applied else 'inside_central_window',
                     'target_px': [round(center[0], 2), round(center[1], 2)],
                     'offset_px': [round(plan['offset_x'], 2), round(plan['offset_y'], 2)],
                     'delta_pwm': {k: plan['pwm'][k] - pwm[k] for k in ('3', '4', '6')},
                     'requested_pwm': plan['requested'],
                     'pwm': {k: corrected[k] for k in ('3', '4', '6')}}
        return {**command, 'pwm': corrected}

    def record(self):
        """Counters for the run summary."""
        return {'ticks': self.ticks,
                'ticks_with_visible_target': self.visible,
                'ticks_corrected': self.corrected,
                'handed_back_to_act': self.handed_back,
                'handed_back_at_tick': self.handed_back_tick,
                'still_ticks_seen': self.still,
                'constants': {'window_px': self.window_px,
                              'max_step_pwm': self.max_step_pwm,
                              'still_ticks': self.still_ticks,
                              'pan_gain_px_per_pwm': self.GAIN_SERVO6_PX_PER_PWM,
                              'tilt_gain_3_px_per_pwm': self.GAIN_SERVO3_PX_PER_PWM,
                              'tilt_gain_4_px_per_pwm': self.GAIN_SERVO4_PX_PER_PWM},
                'evidence': {'seeds': [90004, 90005, 90006],
                             'tick_pairs': 926,
                             'source': 'own commands.jsonl and own rgb/r1 only'},
                'last': self.last}
