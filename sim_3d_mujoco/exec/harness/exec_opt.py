"""Opt-in execution experiments for the frozen-scene student runner."""
from dataclasses import asdict, dataclass
import json
import math
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class Options:
    physics_dt_ms: float | None = None
    noslip_iterations: int | None = None
    solver_iterations: int | None = None
    solver_tolerance: float | None = None
    physics_until_act: bool = False
    render_offsamples: int | None = None
    render_segments: int | None = None
    robot_render_every: int | None = None
    overhead_every: int | None = None
    overhead_empty_tiles: bool = False
    verify_overhead_tiles: bool = False
    wheel_deadlines: bool = False
    # idle-tick trims (DEFAULT off; the control laws are untouched, only stand-still ticks and the redundant part of a sweep go)
    sign_scan_early_stop: bool = False   # destination-sign sweep ends once the sign is in the place memory
    align_fast: bool = False             # face alignment waits 2 ticks after a pulse instead of 3
    survey_fast: bool = False            # look-around: 3 settle ticks per pan pose (was 5), 1 restore tick (was 7)
    act_hold_short: bool = False         # grasp end rule: 25 held rows (was 45), then 1.5 s settle (was 3.1 s) before the carry
    # multi-carry repairs (DEFAULT off; 2026-11-19)
    zone_close_fix: bool = False         # --zone-confirm-close accepts a sign card whose top border is cut off by the picture edge, read up to 2.6 m
    zone_close_far: bool = False         # with --zone-close-fix: the first close look is taken 2.3 m (not 1.5 m) from the floor point in front of the sign, readings up to 3.3 m
    return_pose_fallback: bool = False   # way back after a delivery starts from the dead-reckoned pose when the ceiling cameras lost the robot
    door_lane_fix: bool = False          # two robots face to face at the door: the one with the higher number backs away from the lane so the other passes
    oracle_return_face: bool = False     # --fixed oracle --multi-carry: the way back ends facing the next assigned box (the plan's place for it), not the middle of the remembered boxes
    oracle_wide_pick: bool = False       # --fixed oracle --multi-carry: a second carry accepts a listed box of the right colour within 1.0 m of the plan's place (0.30 m for the first carry)
    sign_raw_read: bool = False          # the destination sign is also looked for in the raw picture (a card at the top edge of the rectified picture is often not found there)
    place_aside: bool = False            # --multi-carry --overhead: a box set down at a wall sign where an earlier box lies goes to the nearest place along the wall 0.30 m from it (team ledger), not onto the same point
    end_retreat: bool = False            # --multi-carry --overhead: a robot that has set its last box down backs off and parks off the zone of its sign, off the lines door -> sign and out of the zone of the door
    robot_points_fix: bool = False       # --multi-carry: camera floor points within 0.5 m of a robot the ceiling cameras measure are that robot's body: not kept as obstacles after it has driven on
    look_turn: bool = False              # a look-around repeated because the assigned box was not listed first turns the robot 40 deg right, then 80 deg left, then 120 deg right
    look_explore: bool = False           # --multi-carry --look-around-option --overhead: a look-around the planner repeats first drives to the place that sees the most floor of the room no earlier look of the robot saw (the plan names no place for its box: an LLM planner)
    own_view_narrow: bool = False        # --multi-carry: a listed box is dropped only within 0.35 m of the median of the settled number-tag reads of a robot (was 0.45 m of the last read, taken while the camera was still turning)
    look_closer: bool = False            # --fixed oracle --multi-carry --look-around-option: a look-around repeated because the plan's box was not listed first drives to a viewpoint 1.5 m from the plan's place for it, off any robot standing between (the survey sees a box only up to about 2.3 m)
    approach_visual: bool = False        # --approach-survey-v1: the picture re-anchors the drive record while the robot drives to the box (identity gate 0.50 m until the first anchor), the first anchor ends the dead-reckoned drive, which otherwise stops 0.70 m (not 0.40 m) from the box
    act_done_exit: bool = False          # --approach-survey-v1 with --regrasp-max N: the learned done bit raised 100 rows in a row in the grasp skill, the end rule not fired, is a failed grasp (empty-gripper path)
    # gate-failure repairs (DEFAULT off; 20261121-gatefail, one switch per cause)
    return_retry_fix: bool = False       # --door-lane-fix --multi-carry: a way back tried again keeps the box it set down where it set it down (it is not "0.31 m in front of the robot" any more: that point was on the door axis)
    return_fail_retreat: bool = False    # --end-retreat: a way back that failed for good (tries used up) backs off the door lane and parks (the end-retreat), instead of ending where it stands
    door_align_tries: int | None = None  # lining-up looks in front of the door: this many aligns before not_lined_up (3 without the switch)
    arrival_check: bool = False          # a carry that has driven through the door / to its set-down point ends at_zone only when the ceiling-camera pose says so (else not_at_zone); a finished robot's retreat is checked the same way
    dropped_ledger: bool = False         # --multi-carry --overhead: a box a robot drops while carrying goes into a team ledger and is an obstacle of the door approaches until a robot picks it up
    drop_sudden: bool = False            # while carrying, a drop (the box colour gone from the picture's bottom rows 440:470 for 10 frames) is declared only when the fill fell suddenly, not when it faded out over seconds (S38 r2: a tilted held box left the picture's bottom edge; the robot let go of it)
    blind_grasp_check: bool = False      # --regrasp-max N / carry_to: the held check reads 'not held' after a BLIND grasp (the approach did not end in an aligned face) whose picture bottom band shows no box colour (P2-PILOT LOPEN-SHR r1 carried nothing for 135 s and reported at_zone)
    empty_park: bool = False             # --order-reveal: a robot whose box list stays empty is not ended after EMPTY_ASKS_MAX asks (no wake-up, outside reveal.finish): it waits for the reveal, then parks like a robot that chose finish
    park_retreat: bool = False           # --end-retreat --order-reveal: a robot parked after a delivery (it chose finish after the reveal) backs off the zone and the door lane at once and waits there, not on the sign until the run ends (P2-PILOT LSTAR-LOC r1: 562 s on sign12, a box set down on it)
    regrasp_continue: bool = False       # --multi-carry --overhead --regrasp-max N (LLM planner only): a robot whose tries for a box are used up is not ended: the box is left out of its list after N + 1 failures and it goes back to the pick decision (P2-PILOT: 3 robots, 2,541.8 robot-seconds)
    # pilot-2 repairs (DEFAULT off; 20261121-pilot1 TASK-FIX2, one switch per cause)
    skip_delivered: bool = False         # --multi-carry --overhead --place-aside|--end-retreat: a listed box within 0.40 m of a box the team ledger says lies at a sign is not in the robot's own list (P2-PILOT-2 P-SHR r3 carried r2's delivered box out of sign11)
    zone_miss_decide: bool = False       # --arrival-check --multi-carry --overhead (LLM planner only): a drive that ends short of the set-down point does not end the robot: the box stays in the gripper and the planner chooses (the same zone again, wait, put the box down here); not_at_zone goes on to the 'next' point (P2-PILOT-2 P-SHR r3 540.6 s, r2 620.3 s)
    zone_route_obstacles: bool = False   # --dropped-ledger --multi-carry --overhead: the drives after the door (to the zone, to the set-down point) route around the dropped-box ledger and the robots the ceiling cameras measure, and a box a carry set down short of its zone goes into that ledger (P2-PILOT-2 P-SHR r2 drove into the finished r3 in front of sign11)
    park_door_clear: bool = False        # --park-retreat --order-reveal: a robot parked inside the door band (2.0 m of the door centre), in the box room or the destination room, at the pick point or after a carry, drives the end-retreat like one parked after a delivery (P2-PILOT-2 L-open shared r3 held r1's way back for 577 s)
    # door traffic (DEFAULT off; 20261121-door, one switch per cause)
    door_token: bool = False             # --multi-carry --overhead: robots that wait at the same door (two or more inside the door band, 20 s in a row, nobody advancing in the zone) are put in an order by a fixed rule (inside the zone first, the nearer to the door first, then the lower number); the first passes, the others back off to a parking point outside the band and wait there until it is through (harness/door_token_v1.py). Nothing goes to the planner (P2-PILOT-3 L-open shared: three robots waited 90 s each, three ways back in a row, all ended)
    end_door_clear: bool = False         # --end-retreat --multi-carry --overhead: a robot whose run ends in the door band (2.0 m of the door centre) by ANY path (zone_unconfirmed, no_clear_way_to_door, a failed carry, student_done) drives out of the band first (RetreatNav, with and without the back-off, retried while another robot is in the way) (P2-PILOT-3 P-shared r2 ended zone_unconfirmed 0.32 m from the door and r1 waited behind it for 300 s)
    pass_lane_clear: bool = False        # --overhead --multi-carry: the drive through the door does not start while another robot stands in the lane in front of this robot on its own side of the door line (P2-PILOT-3 P-shared and P-local 242.2 s: r1 started 0.19 m behind r3, its box touched r3's rear cage, not_at_zone 0.135 m short of the door line)
    retreat_zone_clear: bool = False     # --place-aside|--end-retreat --overhead --multi-carry: every retreat/parking point (door-token, end-door-clear, park-retreat, end-retreat) lies outside every sign zone rectangle with margin and clear of ledger delivered boxes, and leaving a parking point avoids ledger delivered boxes (P2-PILOT-4 P-shared: r2 door-token retreat parked in sign11 at (5.54,-0.83) and pushed cyan_1 out on release)
    dropped_ledger_fix: bool = False     # --dropped-ledger --overhead --multi-carry: prevent ghost points in the dropped-box ledger: clear on same-colour pickup using measured pose (carry start, held-check, regrasp/recovery), expire entries unsupported by own-camera observation, ceiling robot occupancy or 120 s TTL, and never give up at the door solely on a ledger point (P2-PILOT-5 L-star shared & P-local)
    # checkpoint zone-retry repairs (DEFAULT off; 20261121-door task 7, one switch per cause, LLM-only)
    zone_approach_fix: bool = False      # --zone-route-obstacles --overhead --multi-carry: when the zone route is blocked, try alternative approach directions / closer stand-off points toward the sign, ignore camera or ledger points once if still blocked, and never back away from a sign already seen (checkpoint RUN-05 S07 r1)
    zone_search_fix: bool = False        # --overhead --multi-carry: skip crossing the door back to the box room when already in the destination room after a drop/regrasp, keep look-again inside clear of walls/robots, and exhaust all available destination-room viewpoints before giving up (checkpoint RUN-07 S12 r3)
    zone_fail_decide: bool = False       # --zone-miss-decide --arrival-check --overhead --multi-carry (LLM planner only): zone_unconfirmed and zone_not_seen_from_door return to a planner decision (retry / wait / put down) with bounded retries, after which the box is put down and the robot continues to its next carry instead of ending

    def settings(self):
        return {name: value for name, value in asdict(self).items() if value is not None and value is not False}

    def model_settings(self):
        physics = {'timestep': None if self.physics_dt_ms is None else self.physics_dt_ms / 1000,
                   'noslip_iterations': self.noslip_iterations, 'iterations': self.solver_iterations,
                   'tolerance': self.solver_tolerance}
        quality = {'offsamples': self.render_offsamples, 'numslices': self.render_segments,
                   'numstacks': self.render_segments}
        return [{k: v for k, v in group.items() if v is not None} for group in (physics, quality)]

    def transform(self, xml):
        physics, quality = self.build_settings()
        if not (physics or quality):
            return xml
        root = ET.fromstring(xml)

        def child(parent, name):
            elem = parent.find(name)
            return ET.SubElement(parent, name) if elem is None else elem

        if physics:
            child(root, 'option').attrib.update({k: str(v) for k, v in physics.items()})
        if quality:
            child(child(root, 'visual'), 'quality').attrib.update({k: str(v) for k, v in quality.items()})
        return ET.tostring(root, encoding='unicode')

    def build_settings(self):
        physics, quality = self.model_settings()
        return ({} if self.physics_until_act else physics), quality

    def compiled_settings(self, model):
        """Check the compiled model after all frozen dependency transforms."""
        result = {}
        for group, owner in zip(self.build_settings(), (model.opt, model.vis.quality)):
            for name, expected in group.items():
                actual = type(expected)(getattr(owner, name))
                if actual != expected:
                    raise ValueError(f'compiled {name}={actual}, requested {expected}')
                result[name] = actual
        return result

    def start_before_act(self, world):
        fast, _ = self.model_settings()
        opt = world.model.opt
        saved = {k: type(v)(getattr(opt, k)) for k, v in fast.items()}
        state = {'original': saved, 'requested': fast, 'start_world_s': float(world.data.time), 'restore_world_s': None}
        for k, v in fast.items():
            setattr(opt, k, v)
        world._exec_before_act = state
        return state


def restore_at_first_act(world):
    state = world._exec_before_act
    if state['restore_world_s'] is None:
        for k, v in state['original'].items():
            setattr(world.model.opt, k, v)
        state['restore_world_s'] = float(world.data.time)


def add_arguments(parser):
    p = parser.add_argument_group('execution experiments (default off)')
    p.add_argument('--physics-dt-ms', type=float, choices=(0.25, 0.5, 1.0), help='physics step in milliseconds')
    p.add_argument('--noslip-iterations', type=int, help='post-solver friction iterations, including zero')
    p.add_argument('--solver-iterations', type=int, help='main solver iteration limit')
    p.add_argument('--solver-tolerance', type=float, help='main solver early stopping tolerance')
    p.add_argument('--physics-until-act', action='store_true',
                   help='use requested physics only during approach; restore the original world options at the first ACT command')
    p.add_argument('--render-offsamples', type=int, choices=(0, 1, 2, 4, 8), help='offscreen MSAA samples')
    p.add_argument('--render-segments', type=int, choices=(8, 12, 16, 24, 32),
                   help='slices and stacks for rendered primitives, including robot and ceiling cameras')
    p.add_argument('--robot-render-every', type=int, help='fresh own RGB every N control ticks, including ACT')
    p.add_argument('--overhead-every', type=int, help='ceiling update period in control ticks, after first fix')
    p.add_argument('--overhead-empty-tiles', action='store_true', help='omit ceiling tiles outside every top card')
    p.add_argument('--verify-overhead-tiles', action='store_true',
                   help='also detect on all tiles at the same tick and require identical poses')
    p.add_argument('--wheel-deadlines', action='store_true', help='rewrite wheel commands only at lease boundaries')
    p.add_argument('--sign-scan-early-stop', action='store_true',
                   help='end the destination-sign sweep at the first look window after which the sign is accepted into the place memory')
    p.add_argument('--align-fast', action='store_true', help='face alignment: 2 stand-still ticks after each pulse instead of 3')
    p.add_argument('--survey-fast', action='store_true',
                   help='look-around: 3 settle ticks after each pan command instead of 5, 1 restore tick instead of 7 (frames are read on the same rule)')
    p.add_argument('--act-hold-short', action='store_true',
                   help='grasp end rule asks for 25 held end-posture rows instead of 45 and the carry starts 1.5 s after it instead of 3.1 s')
    p.add_argument('--zone-close-fix', action='store_true',
                   help='with --zone-confirm-close: the close look accepts a destination sign whose top border is cut off by the picture edge (the code corners must lie inside) '
                        'and reads it from up to 2.6 m instead of 2.0 m')
    p.add_argument('--zone-close-far', action='store_true',
                   help='with --zone-confirm-close --zone-close-fix: take the first close look 2.3 m from the floor point in front of the sign (1.5 m otherwise) and read the sign up to 3.3 m: '
                        'the code is found reliably only while the card top, 0.255 m above the floor, is inside the picture of the downward looking carrying camera (measured on frames of MC6-P2_N03_S02 r3)')
    p.add_argument('--return-pose-fallback', action='store_true',
                   help='--multi-carry: the way back starts from the dead-reckoned pose (the last measured pose plus the planned rows) when the ceiling cameras have not read the robot for 1.5 s')
    p.add_argument('--oracle-return-face', action='store_true',
                   help='--fixed oracle --multi-carry (reference plan only): the way back leaves the door toward, and ends facing, the place the plan names for the next box. '
                        'Without it the robot faces the middle of the boxes it remembers; in P2_N03_S07 r3 stood 2.6 m from its box at 67 degrees and never saw it')
    p.add_argument('--oracle-wide-pick', action='store_true',
                   help='--fixed oracle --multi-carry (reference plan only): at a second carry the plan takes the listed box of the right colour nearest to its place within 1.0 m, '
                        'not within 0.30 m. A box 2-3 m away is read 0.3-0.5 m off (range error); in P2_N03_S09 r3 the blue box e was listed 0.51 m off and the run finished without it')
    p.add_argument('--look-turn', action='store_true',
                   help='--multi-carry: a look-around the planner repeats because its box was not listed (the same place gives the same list) first turns the robot '
                        '40 degrees right, then 80 degrees left, then 120 degrees right (the box was at 67 degrees, the edge of the survey, in P2_N03_S07 r3)')
    p.add_argument('--look-explore', action='store_true',
                   help='--multi-carry --look-around-option --overhead: a look-around the planner repeats (it chose look_around, or the reference plan did because its box was not listed) first drives to the place '
                        'from which a look would see the most floor of the room that no earlier look of this robot saw (a look sees 0.25-2.0 m ahead within 110 degrees: a box is listed up to about 2.3 m), '
                        'clear of walls, boxes and robots (a cell behind a robot does not count), at most 3 m of driving, and does not move when less than 1 m2 of unseen floor would come into view. '
                        'Uses only the ceiling-camera poses, the places the robot looked from and the map. With --look-closer and a place named by the plan, the plan\'s place is used instead. '
                        'The option text the planner reads changes from "turn in place" to "move to a part of the room I have not seen yet"')
    p.add_argument('--own-view-narrow', action='store_true',
                   help='--multi-carry: a listed box is dropped only within 0.35 m of the median of the number-tag reads of a robot taken at least 4 pictures after the last pan command (the 0.45 m rule used the last read; '
                        'reads in the first pictures after a pan command put a robot 0.5-0.85 m off and dropped real boxes 0.7-1.2 m from every robot: CF-P2_N03_S09 r2 first look)')
    p.add_argument('--look-closer', action='store_true',
                   help='--fixed oracle --multi-carry --look-around-option --overhead (reference plan only): a look-around the plan repeats because its box was not listed (the same place gives the same list) '
                        'first drives to a viewpoint 1.5 m from the plan\'s place for the box (or 1.2 m) that has no other robot on the line to the place, clear of walls, boxes and robots, and faces the place '
                        '(nothing changes when the robot already stands 0.9-1.9 m from the place with a clear line, or is closer). The survey keeps blobs of 100 px or more: a box is that big up to about 2.3 m, '
                        'and a robot on the line hides it. In CF-P2_N03_S03 r2 the box stood 2.67 m away, 0.17 m beside the line to a waiting robot, and four looks from the same place showed the same picture')
    p.add_argument('--sign-raw-read', action='store_true',
                   help='the carry navigation also looks for the destination sign in the raw camera picture and maps the code corners into the rectified view. The card of a sign 2.4-2.7 m away '
                        'stands at the very top of the rectified picture of the carrying robot (camera 0.23 m high, 18 degrees down), where the code is often cut off: FIN-P2_N03_S10 r1 and '
                        'FIN-P2_N03_S04 r2 got no sign reading from any of the 72 / 108 look frames of the door scan and set the box down inside the door (zone_not_seen_from_door). '
                        'In the raw picture the code is found in those frames (S10 r1: 380 frames of 900 against 240)')
    p.add_argument('--place-aside', action='store_true',
                   help='--multi-carry --overhead: every robot writes where its box came to rest at a wall sign into a team ledger (its ceiling-camera pose plus the set-down offset 0.31 m, written when the '
                        'release is over). A box that goes to a sign where the ledger lists a box is set down at the nearest place along the wall that is at least 0.30 m from every listed box '
                        '(at most 0.30 m from the sign point it read; the box already there decides the side, toward the middle of the sign), not on the same point. CF-P2_N03_S02/S03/S07/S08/S10: in 5 of 20 '
                        'second set-downs at one sign the box came to rest within 3.6 cm of the first and stood on it (clearance 0.02-0.03 m, tilt up to 27 degrees); the 13 that came to rest 7 cm or more apart all lay on the floor. '
                        'Nothing changes while no box lies at the sign')
    p.add_argument('--end-retreat', action='store_true',
                   help='--multi-carry --overhead: a robot told to finish after its last release backs off 0.45 m and drives to a parking point that is outside the scoring rectangle of every sign the team has located '
                        '(0.35 m), 0.55 m off the lines door -> set-down point and door -> sign, 1.6 m from the door, clear of walls, robots and boxes; none found -> it stays. Without it the robot stands '
                        '0.31 m behind its box, on the inner edge of the zone: CF-P2_N03_S02 r3 and S05 r3 set their box down on the rear cage of the finished r2 (clearance 0.10 m, tilt 36-43 degrees)')
    p.add_argument('--robot-points-fix', action='store_true',
                   help='--multi-carry with the ceiling cameras: floor points the own camera puts into the place memory within 0.5 m of a robot the ceiling cameras measure now are that robot, '
                        'not a thing on the floor, and are dropped at once (a robot that has driven on leaves no trail). In FIN-P2_N03_S03 r2 the nine points of r3 passing the door '
                        'stayed 0.3 m in front of the door lane and ruled out every stopping point (no_clear_way_to_door, 350 s). When no stopping point is clear and no robot is at the door, the '
                        'approach is planned once more without the remembered camera points (the walls, the listed boxes and the robots measured now still count) before the box is set down')
    p.add_argument('--door-lane-fix', action='store_true',
                   help='--multi-carry: two robots face to face at the door (each the obstacle beyond the door of the other) end the deadlock: the robot with the higher number '
                        'backs away from the door lane, the other passes (without it both wait 20 times and give up); a robot waits up to 90 s at a busy door instead of 40 s, '
                        'a lower-numbered robot has the right of way only within 2.0 m of the door, a robot the ceiling cameras missed keeps its last place for 5 s, '
                        'a stop too close to the door for another look is checked for heading and offset like any look stop, '
                        'and a way back that failed at the door is tried again (twice)')
    p.add_argument('--approach-visual', action='store_true',
                   help='--approach-survey-v1: the dead-reckoned drive to the box no longer decides where the box is. A whole blob of the box colour within 0.50 m of the booked position and '
                        'closer than 1.3 m by its area re-anchors the booked position every tick (d, bearing, tilt posture, identity gate, search direction), and the first such sighting '
                        'ends the dead-reckoned drive (the closed-loop approach takes over); the drive stops 0.70 m from the box (0.40 m without the switch) when the box was never sighted. '
                        'In P2_N03_S09 r3 the box stood whole in the picture for 220 ticks while the 0.25 m gate rejected it (booked position 0.30 m off after a 1.75 m drive)')
    p.add_argument('--return-retry-fix', action='store_true',
                   help='--multi-carry --door-lane-fix: the way back that is tried again (after 10 s standing) keeps the box the robot set down at the place where it set it down. Without the switch '
                        'the retry puts it 0.31 m in front of the robot where it stands now: S30 r3 stood on the door axis 0.9 m from the door, the invented box lay on the axis 0.6 m from the door and ruled out '
                        'every stopping point (no_clear_way_to_door twice, then the run ended in the door lane)')
    p.add_argument('--return-fail-retreat', action='store_true',
                   help='--end-retreat: a way back that has failed for good (tries used up) does not end where the robot stands: it backs off and parks like a finished robot (parking point outside the zones, off the '
                        'door lanes, 2.3 m from the door; no parking point or no room behind: it stays). S30 r3 ended in the door lane 0.9 m from the door and r1 waited there for 90 s')
    p.add_argument('--door-align-tries', type=int, metavar='N',
                   help='lining up in front of the door: up to N aligns (a move to the stopping point and a new look) before not_lined_up (3 without the switch). The empty robot of the way back turns about 20 percent more '
                        'than planned (6.05 degrees a pulse, planned 5.07), so a way back needs 3-4 aligns in 4 of 66 gate returns (S30 r3: 4, failed); carries needed at most 2 in 161')
    p.add_argument('--arrival-check', action='store_true',
                   help='a carry ends at_zone only when the measured pose agrees: after the drive through the door the robot centre is past the door line (a quarter of the planned distance beyond it) or the carry ends '
                        'not_at_zone (the robot backs out of the door frame first, the box is set down where it stands); after the drive to the set-down point the box point (0.31 m ahead of the robot) is within '
                        '0.6 m of the planned one, else not_at_zone; a finished robot that ends more than 0.8 m from its parking point reports not_retreated instead of retreated. No fresh ceiling pose: nothing is judged '
                        '(recorded as not verified). S19 r3 reported at_zone 2.9 m from its sign, jammed in the door frame, and r1 then waited 112 s behind it')
    p.add_argument('--dropped-ledger', action='store_true',
                   help='--multi-carry --overhead: a robot that loses its box while carrying writes where the box lies (its ceiling-camera pose plus 0.13 m ahead) into a team ledger; the door approaches of every robot '
                        'count that box as an obstacle (the camera points of the door corridor are thrown away as stale, so a box dropped there was invisible: S19 r2 dropped one 0.79 m in front of the door, r3 pushed it into the door frame). '
                        'The entry goes when a robot starts a carry of a box within 0.5 m of it')
    p.add_argument('--drop-sudden', action='store_true',
                   help='while carrying, a drop (the box colour gone from the picture bottom rows 440:470 for 10 frames in a row: the robot stops, looks around, regrasps or ends) is declared only when the fill fell '
                        'suddenly: the 10 frames before the empty run must have held at least half of the carry\'s held level. S38 r2: the held box tilted 14 -> 31 degrees during a 24 s scan in the door and slid out '
                        'of the picture\'s bottom edge over 9 s (0.80 -> 0.03) while it was in the gripper, and the robot let go of it on the false drop; real drops (S19 r2, S30 r1) empty the band in one frame (0.8 -> 0.026)')
    p.add_argument('--blind-grasp-check', action='store_true',
                   help='the held check (back off, look for the box on the floor ahead) also reads "not held" when the grasp was blind and the picture bottom band shows no box colour: a blind grasp is one whose approach ended in timeout / '
                        'search_exhausted or whose face alignment ended without aligned_* (quality_exhausted). The carry then ends box_not_held (the robot looks around and picks again), never at_zone. P2-PILOT LOPEN-SHR r1: approach '
                        'handover_near_clipped, alignment quality_exhausted, band fill 0.026, finger force 0 N for the whole carry, at_zone reported (a box that was not there). Recorded: 2 of 2 such carries had an empty hand, 0 of 356 others; '
                        'the band fill alone cannot decide (56 of 343 recorded carries that held the box read below 0.035)')
    p.add_argument('--empty-park', action='store_true',
                   help='--order-reveal (team runner): a robot that sees no box it can grasp and has used its EMPTY_ASKS_MAX (3) asks no longer has its run ended by the executor. P2-PILOT: LOPEN-LOC r3 (576 s) and r2 (874 s), P-LOC r3 (688 s) and LSTAR-SHR r2 (512 s) ended '
                        'this way: not a `finish` choice, so the robot could not be woken (the leader\'s assign line for it, 615.5 s, never reached anyone) and the end is not in reveal.finish. Before the reveal the robot waits (nobody may '
                        'end before it); after it the robot is parked like one that chose finish (record key because: empty_asks), woken by news of a new order, and gets one more real ask. Unchanged for a planner that cannot deliver news')
    p.add_argument('--park-retreat', action='store_true',
                   help='--end-retreat --order-reveal: a robot that chose finish after a delivery and is parked (it may be woken by news of a new order) drives the end-retreat (back off, park off the zone of every sign and the door lane) '
                        'at once, then keeps waiting there. Without it the retreat runs only when the run ends (the release): P2-PILOT LSTAR-LOC r1 stood on sign12 from 254.1 s to 816.4 s, r3 set a box down on it at 800 s, and at 816.4 s the '
                        'retreat found no room behind it. The set-down point is remembered for the way back after the wake-up. A robot parked in the box room is not moved')
    p.add_argument('--regrasp-continue', action='store_true',
                   help='--multi-carry --overhead --regrasp-max N, planner that can decide (an LLM; a reference plan keeps the old end): an empty-gripper check with no try left no longer ends the robot. Failures are counted per box '
                        '(colour and arena position within 0.30 m); a box that failed N + 1 times is left out of the robot\'s own list and the robot goes back to the pick decision (look around, the planner chooses another box, '
                        'wait or finish); another box has its own count and a carry that starts clears the count. A failure that cannot be put on a box, or one on a box that is already left out, ends the robot as before. '
                        'P2-PILOT: the executor ended 3 robots this way (96.3, 96.3 and 1,082 s), 2,541.8 robot-seconds, with no finish choice, no wake-up and nothing in reveal.finish')
    p.add_argument('--skip-delivered', action='store_true',
                   help='--multi-carry --overhead and --place-aside or --end-retreat (they write the team ledger): a box the robot lists in a look-around that lies within 0.40 m of a box the team ledger says was set down at a sign is '
                        'a delivered box and is left out of the robot\'s own list (it never reaches the planner; no planner wording changes). P2-PILOT-2 P-SHR r3 dropped its box in the destination room, looked around there, listed '
                        'r2\'s delivered blue box (ledger 0.107 m from the listed place) as "<cyan box> in the box room", grasped it (409 s) and set it down outside sign11: r2\'s delivery was gone. '
                        'The record has report.skip_delivered')
    p.add_argument('--zone-miss-decide', action='store_true',
                   help='--arrival-check --multi-carry --overhead, planner that can decide (an LLM; a reference plan keeps the old end): when the drive to the set-down point ends more than 0.60 m short of it (the arrival check) the carry does not end: '
                        'the box stays in the gripper, the robot stands, is told "I stopped before reaching the <zone> and I still hold the <box>" and the destination question is asked again with the options of the zone it was taking the box to '
                        '(the same zone: plan the drive again from the measured pose; wait; put the box down here). At most 2 decisions per carry and 3 asks per decision (then the box is put down); a miss after the last decision ends the carry '
                        'not_at_zone as before, but the robot goes on to the next decision point (look around / go back / finish) instead of ending its run. P2-PILOT-2 P-SHR: r3 (540.6 s, 0.685 m short) and r2 (620.3 s, 0.611 m short) '
                        'ended `not_at_zone` and with it their runs: 2 of 3 robots lost')
    p.add_argument('--zone-route-obstacles', action='store_true',
                   help='--dropped-ledger --multi-carry --overhead: the two drives after the door (to 0.9 m short of the sign, to the set-down point) were planned with no obstacle at all. With the switch a leg whose straight way passes '
                        'within 0.26 m of a box of the dropped-box ledger, or of a robot the ceiling cameras measure now, goes through one waypoint beside it (the way the drives before the door are routed); no way around, or a waypoint '
                        'within 0.30 m of a known wall point: the straight plan as before. A carry that ends not_at_zone writes the box it set down (the ceiling pose plus 0.31 m) into the dropped-box ledger. P2-PILOT-2 P-SHR: '
                        'r2 (620.3 s) drove into the finished r3, which stood at (4.82, -1.107) on the way to sign11 (contacts r3__base_lower_collision, r3__rear_cage_collision, 616-630 s); r3 (540.6 s) pushed the box it had dropped '
                        'in the lane (cargo_cyan_1 contacts)')
    p.add_argument('--park-door-clear', action='store_true',
                   help='--park-retreat --order-reveal (needs --end-retreat --overhead --multi-carry): a robot that is parked (it chose finish after the reveal, or its box list stayed empty) and stands inside the door band, 2.0 m of the door centre, '
                        'in either room, retreats to a parking point 2.3 m from the door centre like one parked after a delivery. --park-retreat did it only after at_zone in the destination room. At the next point (after a carry, any outcome) '
                        'the ceiling pose decides; at the pick point (empty list, finish: the look-around list is waiting) the robot drives without backing off first and looks around again from the parking point. '
                        'P2-PILOT-2 L-open shared: r3 stood 0.886 m from the door (2.22, -0.79) from 640 s and parked there at 685.4 s; r1 returned through the door at 693.9 s, found a robot beyond the door (free_beyond_m 0.23) '
                        'and its way back failed 3 times (577 s)')
    p.add_argument('--door-token', action='store_true',
                   help='--multi-carry --overhead: one arbiter for the robots that wait at the same door. Two or more robots inside the door band (2.6 m of the door centre) that have only waited (door_busy_wait, no_clear_stopping_point, '
                        'robot_beyond_door_wait, yield_to_robot_at_the_door) for 20 s in a row, while no robot advanced inside the door zone (1.5 m), are put in an order by ceiling-camera positions and robot numbers only: a robot inside '
                        'the zone before one outside it, among those inside the nearer to the door first, then the lower number. The first passes; the others back off to a parking point 2.3 m from the door centre (RetreatNav) and wait '
                        'there; the next goes when the passer is 1.5 m beyond the door line or its carry / way back is over; the token ends when the last is through or a stage lasts 120 s. At most 3 retreats per robot and carry. '
                        'The planner is told nothing and asked nothing. P2-PILOT-3 L-open shared: r3 stood 0.52 m and r2 0.76 m from the door, each the obstacle that ruled out the other one\'s stopping points: 45 waits, '
                        'no_clear_way_to_door, three ways back, all three robots ended')
    p.add_argument('--end-door-clear', action='store_true',
                   help='--end-retreat --multi-carry --overhead: a robot whose run ends inside the door band (2.0 m of the door centre) drives out of it first, whatever ends the run (zone_unconfirmed, a failed carry, no_clear_way_to_door, '
                        'the end of the planner\'s run). RetreatNav with the back-off, else without it; planning is tried again for 60 s while another robot is in the way. --end-retreat acts only after a delivery and '
                        '--park-door-clear only for a robot parked by the planner. P2-PILOT-3 P-shared: r2 ended zone_unconfirmed 0.32 m from the door with its box and r1 waited 0.99 m from the door for 300 s (three ways back failed)')
    p.add_argument('--pass-lane-clear', action='store_true',
                   help='--multi-carry --overhead: the drive through the door does not start (robot_beyond_door_wait) while another robot stands within 0.35 m of the door axis in the lane in front of this robot, on its own side of the door '
                        'line (the check looked only beyond the line). P2-PILOT-3 P-shared and P-local, 242.2 s: r1 started 0.19 m behind r3 in the lane, its box touched r3\'s rear cage from 222 s and it stopped 0.135 m short of the line '
                        '(not_at_zone, arrival check)')
    p.add_argument('--retreat-zone-clear', action='store_true',
                   help='--place-aside|--end-retreat --overhead --multi-carry: every retreat and parking point (door-token retreat, end-door-clear, park-retreat, end-retreat) stays outside every sign zone rectangle with margin '
                        'and clear of boxes the team ledger says were delivered; a robot starting inside a sign zone may drive out without going deeper into it; leaving a parking point adds the ledger\'s delivered boxes as route '
                        'obstacles so the robot does not push a delivered box out of its zone (P2-PILOT-4 P-shared: r2 parked inside sign11 at (5.54, -0.83) during door_token retreat and pushed cyan_1 out at 303.5 s)')
    p.add_argument('--dropped-ledger-fix', action='store_true',
                   help='--dropped-ledger --overhead --multi-carry: prevent stale ghost points in the dropped-box ledger. Records box colour and world time on each entry; clears matching-colour entries within 0.5 m using the '
                        'robot\'s measured ceiling pose at pickup across carry, regrasp and recovery paths; expires entries unsupported by observation (own-camera clear view with no matching box blob, a robot occupying the spot '
                        'in ceiling cameras, or 120 s TTL without re-observation; no true positions); and retries door approach once ignoring ledger points before giving up when only ledger points block the door '
                        '(P2-PILOT-5 L-star shared: [2.803, -1.019] ended all 3 robots; P-local: [3.807, -1.131] ended r1 and r3)')
    p.add_argument('--zone-approach-fix', action='store_true',
                   help='--zone-route-obstacles --overhead --multi-carry: when the zone route is blocked, try other approach directions or closer stand-off points toward the sign with clear line of sight; '
                        'ignore camera or dropped-ledger obstacle points once if still blocked (like --robot-points-fix); and never back away from a sign that was already seen when re-observing up close '
                        '(checkpoint RUN-05 S07 r1: r3 blocked straight line to sign12, go_to_zone planned fwd:0.020, back_off_and_reobserve_zone moved past 3.3 m -> zone_unconfirmed)')
    p.add_argument('--zone-search-fix', action='store_true',
                   help='--overhead --multi-carry: when starting a zone carry already inside the destination room (e.g. after dropping and re-grasping there), stay in the destination room and scan instead of '
                        'crossing back through the door into the box room; keep look-again inside clear of walls and robots; and exhaust every available destination-room viewpoint before giving up '
                        '(checkpoint RUN-07 S12 r3: dropped and regrasped in D1, crossed back into B1, sidestep revealed 0 -> zone_not_seen_from_door)')
    p.add_argument('--zone-fail-decide', action='store_true',
                   help='--zone-miss-decide --arrival-check --overhead --multi-carry, planner that can decide (an LLM; a reference plan keeps the old end): zone_unconfirmed and zone_not_seen_from_door no longer end '
                        'the robot. The box stays held and the planner chooses at the destination point (retry the same zone, wait, put the box down here); after a bounded retry count (2 decisions) the box is put down '
                        'and the robot continues to its next carry rather than ending')
    p.add_argument('--act-done-exit', action='store_true',
                   help='grasp failure exit (with --regrasp-max 1 or more, like the box-not-seen exit): the learned done bit raised for 100 control rows in a row (10 s) in the grasp skill, '
                        'the grasp end rule not fired, is reported as a failed grasp: empty gripper, look around and choose again, or the robot ends when no try is left. '
                        'Without it the done bit is ignored there and a robot whose box is gone stands until the cap (20261119-stall/STALL.md)')


def from_args(parser, args):
    options = Options(**{name: getattr(args, name) for name in Options.__dataclass_fields__})
    for name in ('solver_iterations', 'robot_render_every', 'overhead_every'):
        value = getattr(options, name)
        if value is not None and value < 1:
            parser.error('--' + name.replace('_', '-') + ' must be positive')
    if options.noslip_iterations is not None and options.noslip_iterations < 0:
        parser.error('--noslip-iterations must be nonnegative')
    if options.solver_tolerance is not None and not (math.isfinite(options.solver_tolerance) and options.solver_tolerance >= 0):
        parser.error('--solver-tolerance must be finite and nonnegative')
    if options.physics_until_act and not options.model_settings()[0]:
        parser.error('--physics-until-act needs at least one physics override')
    if (options.overhead_every or options.overhead_empty_tiles or options.verify_overhead_tiles) and not args.overhead:
        parser.error('ceiling switches require --overhead')
    if (options.place_aside or options.end_retreat) and not (args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--place-aside and --end-retreat require --overhead and --multi-carry')
    if options.return_fail_retreat and not (options.end_retreat and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--return-fail-retreat requires --end-retreat, --overhead and --multi-carry')
    if options.regrasp_continue and not (args.overhead and getattr(args, 'multi_carry', False) and getattr(args, 'regrasp_max', 1) >= 1):
        parser.error('--regrasp-continue requires --overhead, --multi-carry and --regrasp-max of at least 1')
    if options.park_retreat and not (options.end_retreat and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--park-retreat requires --end-retreat, --overhead and --multi-carry')
    if options.zone_miss_decide and not (options.arrival_check and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--zone-miss-decide requires --arrival-check, --overhead and --multi-carry')
    if options.park_door_clear and not (options.park_retreat and getattr(args, 'order_reveal', None)):
        parser.error('--park-door-clear requires --park-retreat and --order-reveal')
    if options.zone_route_obstacles and not (options.dropped_ledger and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--zone-route-obstacles requires --dropped-ledger, --overhead and --multi-carry')
    if options.skip_delivered and not ((options.place_aside or options.end_retreat) and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--skip-delivered requires --place-aside or --end-retreat (they write the team ledger), --overhead and --multi-carry')
    if options.dropped_ledger and not (args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--dropped-ledger requires --overhead and --multi-carry')
    for _name in ('door_token', 'pass_lane_clear'):
        if getattr(options, _name) and not (args.overhead and getattr(args, 'multi_carry', False)):
            parser.error('--%s requires --overhead and --multi-carry' % _name.replace('_', '-'))
    if options.end_door_clear and not (options.end_retreat and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--end-door-clear requires --end-retreat, --overhead and --multi-carry')
    if options.retreat_zone_clear and not ((options.place_aside or options.end_retreat) and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--retreat-zone-clear requires --place-aside or --end-retreat (they write the team ledger), --overhead and --multi-carry')
    if options.dropped_ledger_fix and not (options.dropped_ledger and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--dropped-ledger-fix requires --dropped-ledger, --overhead and --multi-carry')
    if options.zone_approach_fix and not (options.zone_route_obstacles and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--zone-approach-fix requires --zone-route-obstacles, --overhead and --multi-carry')
    if options.zone_search_fix and not (args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--zone-search-fix requires --overhead and --multi-carry')
    if options.zone_fail_decide and not (options.zone_miss_decide and options.arrival_check and args.overhead and getattr(args, 'multi_carry', False)):
        parser.error('--zone-fail-decide requires --zone-miss-decide, --arrival-check, --overhead and --multi-carry')
    if options.door_align_tries is not None and options.door_align_tries < 1:
        parser.error('--door-align-tries must be at least 1')
    return options if options.settings() else None


def advance_wheel_deadlines(world, requests, until):
    # Each request owns its port until the next yield. The v7 wheel setter
    # only assigns motor_command. tick() can issue a new stop/hold tuple.
    # Reapply after such a write even if the requested lease did not expire.
    issued = [None] * len(requests)
    due = [-math.inf] * len(requests)
    while float(world.data.time) < until - 1e-8:
        now = float(world.data.time)
        for i, req in enumerate(requests):
            port = req['port']
            port.tick(now)
            if req['wheels'] is not None and (now >= due[i] or issued[i] is not port._motor_commands):
                deadlines = req['deadlines']
                port._set_motors(tuple(w if now < end else 0. for w, end in zip(req['wheels'], deadlines)))
                issued[i] = port._motor_commands
                due[i] = min((end for end in deadlines if now < end), default=math.inf)
        world._physics_step_for(requests[0]['robot'])


def read_tiles(cameras, needed, capture, reader, verify, stats):
    """Keep overlapping tiles in the reader's original order, including area ties."""
    pictures = {name: capture(name) for name, _ in cameras if verify or name in needed}
    selected = {name: pic for name, pic in pictures.items() if name in needed}
    result = reader.read(selected)
    stats['selected'] += len(selected)
    stats['omitted'] += len(cameras) - len(selected)
    if verify:
        full = reader.read(pictures)
        stats['checks'] += 1
        if full != result:
            stats['mismatches'] += 1
            raise ValueError(f'ceiling tile poses differ: selected={result}, full={full}')
    return result


def reused_frame_reason(idle_reason, every, tick, previous_frame):
    if previous_frame is None:
        return None
    if idle_reason is None and every and tick % every:
        return 'cadence'
    return idle_reason


class DecisionTrace:
    """Observe arguments at the actual planner interface, after task setup."""

    def __init__(self, brain, path):
        self.brain = brain
        self.boxes = {}
        self.path = path
        path.touch(exist_ok=False)

    def __getattr__(self, name):
        return getattr(self.brain, name)

    def tell(self, rid, facts):
        if 'seen_boxes' in facts:
            self.boxes[rid] = facts['seen_boxes']
        return self.brain.tell(rid, facts)

    def decide(self, rid, now_s, point, options):
        row = {'rid': rid, 't': now_s, 'point': point, 'options': options, 'boxes': self.boxes.get(rid, [])}
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        return self.brain.decide(rid, now_s, point, options)


class DeliveryAudit:
    """Evaluation side only. Time the last uninterrupted physical setdown in a zone."""

    def __init__(self, world, layout, zones, criteria, scoring_keys):
        import numpy as np

        m = world.model
        self.criteria = criteria
        self.zones = zones
        self.boxes = {}
        self.scoring_keys = {box['id']: scoring_keys[box['body']] for box in layout}
        self.fingers = {m.geom(rid + '__' + side + '_finger').id for rid in world.controllers
                        for side in ('left', 'right')}
        for box in layout:
            body = m.body(box['body']).id
            geoms = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
            if not len(geoms):
                raise ValueError('no collision geometry for delivery audit: ' + box['id'])
            self.boxes[box['id']] = (body, geoms)
        self.current = {}
        self.last_s = None
        self.samples = 0

    def sample(self, world, now):
        import mujoco
        import numpy as np

        d, m, limits = world.data, world.model, self.criteria
        finger_load = {}
        wrench = np.empty(6)
        for contact_index in range(d.ncon):
            contact = d.contact[contact_index]
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.fingers or b in self.fingers:
                mujoco.mj_contactForce(m, d, contact_index, wrench)
                finger, other = (a, b) if a in self.fingers else (b, a)
                pair = (int(m.geom_bodyid[other]), finger)
                finger_load[pair] = finger_load.get(pair, 0.) + abs(wrench[0])
        loaded = {body for (body, _), force in finger_load.items() if force >= limits['finger_max_n']}
        for key, (body, geoms) in self.boxes.items():
            x, y = d.xpos[body, :2]
            zone = next((z for z, (x0, x1, y0, y1) in self.zones.items() if x0 <= x <= x1 and y0 <= y <= y1), None)
            if zone is not None and body not in loaded:
                # Same box support height, upright angle and speed as the student evaluator.
                z_bottom = (d.geom_xpos[geoms, 2] - (np.abs(d.geom_xmat[geoms, 6:9]) * m.geom_size[geoms]).sum(axis=1)).min()
                lo, hi = limits['clearance_m']
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, wrench, 0)
                if (not lo <= z_bottom <= hi or d.xmat[body, 8] < math.cos(math.radians(limits['tilt_deg']))
                        or np.linalg.norm(wrench[3:]) > limits['linear_speed_m_s']):
                    zone = None
            else:
                zone = None
            if key not in self.current or self.current[key][0] != zone:
                self.current[key] = (zone, now)
        self.last_s = now
        self.samples += 1

    def record(self):
        held = self.criteria['hold_s']
        settled = {key: {'zone': zone, 'at_s': round(start + held, 1)}
                   for key, (zone, start) in self.current.items()
                   if zone is not None and self.last_s - start >= held - 1e-8}
        return {'samples': self.samples, 'last_s': self.last_s, 'criteria': self.criteria,
                'scoring_keys': self.scoring_keys, 'settled': settled}
