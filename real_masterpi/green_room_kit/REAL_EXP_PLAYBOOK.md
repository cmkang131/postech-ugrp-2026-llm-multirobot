# Dec 30 Fast-Track Runbook — Green-Room Multi-Robot `CMAS vs OWN`

> **Stack**: Deterministic Dec 23 Green-Room Skills (`green_room_skill.py`) + NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`, ~0.25–0.31 s) + Wrist Camera + Printed **AprilTag 36h11** (`0, 1, 2`) or **ArUco 4x4_50** (`11, 12, 13`) signs (`--marker-dict auto` detects both!). No overhead camera required.

```bash
KIT="${KIT:-$(pwd)}"   # path to this experiment kit directory
PY="${PY:-python3}"
SSH_CFG="${SSH_CFG:-$HOME/.ssh/ugrp_robots.conf}"
RAS1_IP="${RAS1_IP:-<RAS1_IP>}"
RAS2_IP="${RAS2_IP:-<RAS2_IP>}"
```

---

## Step 0 — Physical Setup & Power On
1. **Wall signs (tape vertically, bottom edge ~5 cm above floor)**:
   - **AprilTag 36h11 (`ID 0, 1, 2`)**: Print `markers/apriltag36h11_id0_1_2_80mm_A4.pdf` (80 mm × 80 mm cut-guide, A4 **100% actual size** — recommended) or `markers/apriltag36h11_id0_1_2_120mm_A4.pdf` (120 mm × 120 mm variant), and pass `--sign-ids 0,1 --marker-dict apriltag36h11` (or default `--marker-dict auto`).
   - **ArUco `4x4_50` (`ID 11, 12, 13`)**: Also supported via `--marker-dict auto` (or `4x4_50`):
     - **2-robot (`ras1,ras2`)**: Room 1 `[Red 30mm Cube]` → **`Sign 11` (or Tag `0`)** (1|2 handover) → Room 2 → **`Sign 12` (or Tag `1`)** (destination).
     - **3-robot (`ras1,ras2,ugrp1`)**: adds Room 3 → **`Sign 13` (or Tag `2`)** (destination; `Sign 12`/Tag `1` = 2|3 handover).
2. **Power on robots** with charged 2S batteries (**`>= 6850 mV`** cutoff; verify Tailscale online).
3. **Quick NIM API healthcheck**:
   ```bash
   $PY "$KIT/run_real_comm_exp.py" --check-nim
   ```

---

## Step 1 — Fleet Preflight, Sync & Server Startup
```bash
# Check-only first (zero writes, zero motion):
bash "$KIT/preflight_fleet.sh"

# Sync server files + Dec 23 configs + Stage 2 bundle + camera-chain.json, stop ugrp-camera, restore Auto WB=1, start servers:
bash "$KIT/preflight_fleet.sh" --apply --start-servers
```
Confirm all active robots show **`ONLINE | IDLE | BATTERY >= 6850 mV | AUTO_WB=1 | SERVER=UP | GO`**.

---

## Step 2 — 4-Mode / 5-Skill Quick Smoke Commands (`ras1` / `ras2`)
*(Add `--dry-run` first to verify CLI/config with zero motion; remove `--dry-run` for live execution.)*

```bash
# 1) Stage 1 Pick only (ras1)
$PY "$KIT/green_room_skill.py" pick --rig ras1 --host "$RAS1_IP" \
  --ssh-target ras1 --ssh-config "$SSH_CFG" \
  --calibration "$KIT/configs/ras1_green_20261223.json" \
  --min-battery-mv 6850 --out-dir "$KIT/runs/smoke_ras1_pick"

# 2) Pick -> Doorway-Line Place (ras1; kill -TERM keeps s1 latched closed -> Auto WB=1 -> Stage 2)
$PY "$KIT/green_room_skill.py" pick-and-door-place --rig ras1 --host "$RAS1_IP" \
  --ssh-target ras1 --ssh-config "$SSH_CFG" \
  --calibration "$KIT/configs/ras1_green_20261223.json" \
  --direction left --min-battery-mv 6850 --out-dir "$KIT/runs/smoke_ras1_door"

# 3) Door/Handover Boundary -> Pick (ras2; Auto WB check -> WB=3800K -> pick, s4 <= 2400)
$PY "$KIT/green_room_skill.py" door-to-pick --rig ras2 --host "$RAS2_IP" \
  --ssh-target ras2 --ssh-config "$SSH_CFG" \
  --calibration "$KIT/configs/ras2_green_oof_v2.json" \
  --sign 11 --skip-far --min-battery-mv 6850 --out-dir "$KIT/runs/smoke_ras2_door_pick"

# 4) Pick -> Sign Place (ras1 -> Sign 11 or AprilTag 36h11 ID 0; --marker-dict auto detects both!)
$PY "$KIT/green_room_skill.py" pick-and-sign-place --rig ras1 --host "$RAS1_IP" \
  --ssh-target ras1 --ssh-config "$SSH_CFG" \
  --calibration "$KIT/configs/ras1_green_20261223.json" \
  --sign 11 --marker-dict auto --min-battery-mv 6850 --out-dir "$KIT/runs/smoke_ras1_sign11"

# 5) Pick -> Sign Place (ras2 -> Sign 12 or AprilTag 36h11 ID 1, s4 <= 2400 enforced)
$PY "$KIT/green_room_skill.py" pick-and-sign-place --rig ras2 --host "$RAS2_IP" \
  --ssh-target ras2 --ssh-config "$SSH_CFG" \
  --calibration "$KIT/configs/ras2_green_oof_v2.json" \
  --sign 12 --marker-dict auto --min-battery-mv 6850 --out-dir "$KIT/runs/smoke_ras2_sign12"
```

---

## Step 3 — Live Multi-Robot `CMAS vs OWN` Runs & Aggregation
Default is **2-robot (`--robots ras1,ras2`)** with `--skill-backend green_room --skill-mode sign --marker-dict auto`.
- For **already-printed AprilTag 36h11 (`0, 1`)**, add `--sign-ids 0,1 --marker-dict apriltag36h11`.
- For **3-robot**, pass `--robots ras1,ras2,ugrp1` (and `--sign-ids 0,1,2` or default `11,12,13`).
- For **doorway-line handovers**, pass `--skill-mode door`.

```bash
OUT="$KIT/runs/live_20261230"
ROBOTS="ras1,ras2"        # or "ras1,ras2,ugrp1"
SIGN_ARGS="--marker-dict auto"   # or "--sign-ids 0,1 --marker-dict apriltag36h11"

# (A) Baseline (fault=none): CMAS vs OWN
$PY "$KIT/run_real_comm_exp.py" --mode cmas --robots "$ROBOTS" $SIGN_ARGS --fault none         --planner nemotron --out "$OUT"
$PY "$KIT/run_real_comm_exp.py" --mode own  --robots "$ROBOTS" $SIGN_ARGS --fault none         --planner nemotron --out "$OUT"

# (B) Link Drop (fault=drop_r2): CMAS loses r2 cmd vs OWN stays resilient
$PY "$KIT/run_real_comm_exp.py" --mode cmas --robots "$ROBOTS" $SIGN_ARGS --fault drop_r2      --planner nemotron --out "$OUT"
$PY "$KIT/run_real_comm_exp.py" --mode own  --robots "$ROBOTS" $SIGN_ARGS --fault drop_r2      --planner nemotron --out "$OUT"

# (C) Mid-Trial Re-Tasking (fault=order_change)
$PY "$KIT/run_real_comm_exp.py" --mode cmas --robots "$ROBOTS" $SIGN_ARGS --fault order_change --planner nemotron --out "$OUT"
$PY "$KIT/run_real_comm_exp.py" --mode own  --robots "$ROBOTS" $SIGN_ARGS --fault order_change --planner nemotron --out "$OUT"

# (D) Build & inspect comparison table
$PY "$KIT/run_real_comm_exp.py" --aggregate "$OUT"
cat "$OUT/comparison_table.md"
```

---

## Safety Invariants (Non-Negotiable)
| Check | Limit / Rule |
|---|---|
| Battery floor | **`>= 6850 mV`** (hard abort below cutoff) |
| `ras2` servo `s4` | **`s4 <= 2400`** across ALL poses (`servos.4.offset_pwm = 0`) |
| Carrying gripper | **Never call `init_servos`** while carrying (`s1 <= 1700` preserved) |
| White balance | Stage 1 pick = `3800 K`; Stage 2 / Sign search / `finally` = **`Auto WB=1`** |
| Secrets | `~/.config/nvidia/api_key` read per request, never printed or logged |
