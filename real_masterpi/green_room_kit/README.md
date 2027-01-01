# Real-Robot Green-Room & `CMAS vs OWN` Experiment Kit (2026-12-31)

Self-contained real-robot skill runner, multi-robot `CMAS vs OWN` communication-architecture harness, fleet preflight helper, calibrated green-room configs, and printable AprilTag 36h11 wall-sign cut-guides for UGRP MasterPi robots (`ras1`, `ras2`, `ugrp1`). Uses only each robot's onboard wrist camera — no overhead camera required.

> **Scope note:** Individual 3-robot AprilTag placements (`ID 0/1/2`), the 2-robot inter-room relay (`ras2` → `ras1`), separate `ras2` live carpet ACT grasp, and the NIM `CMAS/OWN` dry-run matrix (12/12) are verified. Simultaneous 3-robot live LLM autonomous transport is the remaining next step.

---

## Directory Index

| Path | Description |
| --- | --- |
| `green_room_skill.py` | Unified 4-mode physical skill CLI (`pick`, `pick-and-sign-place`, `pick-and-door-place`, `door-to-pick`) with multi-color cube detection (`red`, `blue`, `yellow`), diamond-angle auto-orbit, pan-hold verification, AprilTag `36h11` + ArUco `4x4_50` auto-detection, and strict hardware safety guards. |
| `test_green_room_skill.py` | Offline unit & mocked-session test suite covering per-rig `s4` caps, color profiles, diamond auto-orbit, pan-hold verification, WB transitions, `--skip-pick --handoff-pose` carry invariants, edge-loss sign recovery, and AprilTag/ArUco detection. |
| `run_real_comm_exp.py` | Multi-robot `CMAS` vs `OWN` experiment orchestrator (2-robot or 3-robot room line; `none`, `drop_r2`, `order_change` faults; live NVIDIA NIM planner `nvidia/nemotron-3.5-super-vl-120b-a12b` or offline `replay`; markdown comparison aggregator). |
| `preflight_fleet.sh` | Zero-motion fleet readiness & sync script (SSH reachability, active-session idle guard, `/dev/video0` lock check, I2C battery voltage gate `>= 6850 mV`, Auto WB=1 restore, optional `--apply --start-servers`). |
| `REAL_EXP_PLAYBOOK.md` | Fast-track operator runbook from wall-sign printing through fleet preflight, single-skill smoke checks, and live `CMAS vs OWN` trials. |
| `configs/ras1_green_20261223.json` | Calibrated `ras1` green-room profile (`servos.4.offset_pwm = -100`, 0-FP `WB=3800 K` red HSV/glare mask, wheel deadband fix). |
| `configs/ras2_green_oof_v2.json` | Calibrated `ras2` green-room profile (`servos.4.offset_pwm = 0`, `s4 <= 2400` safe cap, continuous wheel curve). |
| `markers/apriltag36h11_id0_1_2_80mm_A4.pdf` | Printable A4 100%-scale cut-guide PDF for `AprilTag 36h11` IDs `0, 1, 2` at **80 mm × 80 mm** (recommended). |
| `markers/apriltag36h11_id0_1_2_120mm_A4.pdf` | Printable A4 100%-scale PDF for `AprilTag 36h11` IDs `0, 1, 2` at **120 mm × 120 mm**. |
| `markers/page-{2,3,4}.png` | Rendered `ArUco DICT_4X4_50` sign fixtures (IDs `11`, `12`, `13`) used by offline detection tests. |

---

## Honest Verified Results (2026-12-30)

All hardware metrics below were measured live on `ras2` in the green room under the safety invariants listed at the bottom of this page (no simulation substitution, no overhead camera):

| Verification Item | Verified Outcome | Key Measurements / Notes |
| --- | --- | --- |
| **`ras2` calibrated floor-touch & alignment** | **Calibrated & locked in `RIG_PRESETS['ras2']`** | `s3=1155`, `s4=1930`, `s5=2410`, `target_cx=270` (`servos.4.offset_pwm = 0`, hard cap `s4 <= 2400` across all poses). |
| **`ras2` Red 30 mm cube pick** | **2 / 2 rigid holds** | Pan-hold shift **`0.71 px`** (well below `45 px` gate), including a **FAR-search repeat**. |
| **`ras2` Blue 30 mm cube pick** | **1 / 1 rigid hold** | Pan-hold shift **`0.5 px`** with automatic **diamond-orientation orbit** (`str_r` + `rot_l`) squaring the cube face before descent. |
| **`ras2` Blue cube → `AprilTag 36h11 ID 0` E2E placement** | **1 / 1 `finished=true`** | Full `pick-and-sign-place` (`--color blue --sign 0 --marker-dict auto`): pick → pan-hold verify → Auto WB=1 → carry search (zero `init_servos`, gripper locked `s1 <= 1700`) → marker approach → floor-touch release & verify. |
| **Live NVIDIA NIM planner** | **Verified online** | `nvidia/nemotron-3.5-super-vl-120b-a12b` `--check-nim` non-thinking healthcheck ping (`enable_thinking=False`, `max_tokens=32`) latency **`0.255 s`** (distinct from full 3D CoT planning calls `10.8–23.2 s`; API key read per request from `~/.config/nvidia/api_key`, never printed or logged). |
| **Multi-robot `CMAS vs OWN` dry-run matrix** | **12 / 12 PASS** | Full sweep across `CMAS` & `OWN`, fault modes (`none`, `drop_r2`, `order_change`), `green_room` sign/door backends, and `AprilTag 36h11` / `ArUco 4x4_50` marker configs. |

---

## Quickstart

### 1. Offline Verification (No Hardware Needed)

```bash
python3 -m py_compile green_room_skill.py test_green_room_skill.py run_real_comm_exp.py
bash -n preflight_fleet.sh
python3 -m pytest -q test_green_room_skill.py
```

### 2. Environment & Preflight

Configure SSH aliases (`ras1`, `ras2`, `ugrp1`) in `~/.ssh/ugrp_robots.conf` (or set `UGRP_SSH_CONFIG` / `SSHCFG`) and place your NVIDIA NIM key in `~/.config/nvidia/api_key` (mode `0600`).

```bash
export UGRP_REPO_ROOT="$(cd ../.. && pwd)"   # repo root containing real_robot/

# NIM connectivity check
python3 run_real_comm_exp.py --check-nim

# Read-only fleet check (zero writes, zero motion)
bash preflight_fleet.sh

# Sync configs/runtime, restore Auto WB=1, and start robot servers
bash preflight_fleet.sh --apply --start-servers
```

### 3. Single-Skill Smoke Test (Dry-Run First)

```bash
# Dry-run check (zero motion)
python3 green_room_skill.py pick-and-sign-place \
  --rig ras2 --color blue --host <RAS2_IP> --ssh-target ras2 \
  --calibration configs/ras2_green_oof_v2.json \
  --sign 0 --marker-dict auto --min-battery-mv 6850 \
  --out-dir ./runs/smoke_ras2_tag0 --dry-run

# Remove --dry-run for live execution once preflight reports GO.
```

### 4. Multi-Robot `CMAS vs OWN` Experiment

```bash
# Offline dry-run with AprilTag 36h11 IDs 0,1
python3 run_real_comm_exp.py --mode cmas --robots ras1,ras2 \
  --sign-ids 0,1 --marker-dict apriltag36h11 --planner replay --dry-run

# Live run + comparison table aggregation (see REAL_EXP_PLAYBOOK.md for full fault sweep)
python3 run_real_comm_exp.py --mode cmas --robots ras1,ras2 \
  --sign-ids 0,1 --marker-dict auto --fault none --planner nemotron --out ./runs/live_20261230
python3 run_real_comm_exp.py --aggregate ./runs/live_20261230
```

See [REAL_EXP_PLAYBOOK.md](REAL_EXP_PLAYBOOK.md) for the full step-by-step live runbook.

---

## Mandatory Hardware Safety Invariants

- **Battery cutoff**: Hard abort below **`6,850 mV`** (with I2C glitch filtering for `5000..9000 mV`).
- **Servo `s4` mechanical limit**: `ras2` and `ugrp1` (`servos.4.offset_pwm = 0`) enforce **`s4 <= 2400`** across all static presets and runtime commands; `ras1` (`offset_pwm = -100`) enforces logical `s4 <= 2500` (raw `s4 <= 2400`).
- **Carrying gripper lock**: `init_servos` is **never** called while holding a cube (`s1 <= 1700` preserved until floor-touch release).
- **White balance handoff**: `red` Stage 1 pick uses `WB=3800 K`; `blue`/`yellow` pick, Stage 2 sign/door search, and `finally` cleanup always restore **`Auto WB=1`**.
- **Secrets hygiene**: API keys and SSH credentials are never printed, logged, or committed.
