#!/usr/bin/env bash
# Fleet preflight & deployment script for UGRP MasterPi robots (ras1, ras2, ugrp1).
#
# Usage:
#   bash preflight_fleet.sh                           # CHECK ONLY (default): zero writes, zero motion
#   bash preflight_fleet.sh --apply                   # + sync server files, Dec 23 configs, Stage 2 bundle & camera-chain.json,
#                                                     #   stop ugrp-camera.service if holding /dev/video0, restore Auto WB=1
#   bash preflight_fleet.sh --apply --start-servers   # + start masterpi_robot_server.py with each robot's green-room config
#   bash preflight_fleet.sh --robots "ras1 ras2"      # restrict robot list
#
# Never moves wheels or servos. Never prints or logs API keys or SSH passwords.
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="$(dirname "$KIT")"
REPO="${REPO:-$(cd "$KIT/../.." 2>/dev/null && pwd || pwd)}"
SSHCFG="${SSHCFG:-$HOME/.ssh/ugrp_robots.conf}"
ROBOTS="${ROBOTS:-ras1 ras2 ugrp1}"
BATTERY_MIN_MV="${BATTERY_MIN_MV:-6850}"
# Optional: set WORKSTATION_IP=<your-workstation-ip> to ignore your own interactive SSH session.
WORKSTATION_IP="${WORKSTATION_IP:-}"
STAGE2_DIR="${STAGE2_DIR:-$SCRATCH/green_room_ras1_20261223/stage2}"
CAMERA_CHAIN="${CAMERA_CHAIN:-$SCRATCH/door_ref_20261208/door-segment-track-and-place-20261208/experiments/2026-11-12-green-wall/camera-chain.json}"

APPLY=0
START_SERVERS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --apply)
      APPLY=1
      ;;
    --start-servers)
      START_SERVERS=1
      ;;
    --robots)
      shift
      [ $# -gt 0 ] || { echo "ERROR: --robots requires a value" >&2; exit 2; }
      ROBOTS="$1"
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

SSH=(ssh -F "$SSHCFG" -o ConnectTimeout=4 -o BatchMode=yes -o StrictHostKeyChecking=accept-new)
SCP=(scp -F "$SSHCFG" -o ConnectTimeout=4 -o BatchMode=yes -q)

robot_config_file() {
  case "$1" in
    ras1)  echo "ras1_green_20261223.json" ;;
    ras2)  echo "ras2_green_oof_v2.json" ;;
    ugrp1) echo "ugrp1_exp.json" ;;
    *)     echo "${1}_exp.json" ;;
  esac
}

mode_label="check-only"
[ "$APPLY" = 1 ] && mode_label="apply"
[ "$START_SERVERS" = 1 ] && mode_label="${mode_label}+start-servers"

echo "=== UGRP Fleet Preflight ($mode_label) | cutoff >= ${BATTERY_MIN_MV} mV | $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

declare -a TABLE_ROWS=()
online_count=0
go_count=0
total_count=0

for r in $ROBOTS; do
  total_count=$((total_count + 1))
  cfg_name="$(robot_config_file "$r")"
  cfg_local="$KIT/configs/$cfg_name"

  # 1) Tailscale / SSH reachability check (graceful OFFLINE)
  if ! "${SSH[@]}" "$r" "echo ok" >/dev/null 2>&1; then
    echo "[$r] OFFLINE (Tailscale/SSH unreachable)"
    TABLE_ROWS+=("$(printf "%-7s | %-8s | %-10s | %-18s | %-12s | %-9s | %-8s | %s" \
      "$r" "OFFLINE" "-" "-" "-" "-" "-" "NO-GO (OFFLINE)")")
    continue
  fi
  online_count=$((online_count + 1))

  reasons=()

  # 2) OS idle guard: detect any other active SSH login outside WORKSTATION_IP (if configured)
  if [ -n "${WORKSTATION_IP}" ]; then
    other_who="$("${SSH[@]}" "$r" "who | grep -v '${WORKSTATION_IP}' | grep sshd || who | grep -v '${WORKSTATION_IP}' | grep -E 'pts/' || true" 2>/dev/null || true)"
  else
    other_who="$("${SSH[@]}" "$r" "who | grep sshd || who | grep -E 'pts/' || true" 2>/dev/null || true)"
  fi
  if [ -n "$other_who" ]; then
    idle_col="BUSY"
    reasons+=("other-ssh")
    echo "[$r] WARN: non-workstation SSH session detected; skipping mutating actions"
  else
    idle_col="IDLE"
  fi

  # 3) /dev/video0 lock check (+ stop ugrp-camera.service if --apply)
  cam_info="$("${SSH[@]}" "$r" '
    ugrp_cam_user=$(systemctl --user is-active ugrp-camera.service 2>/dev/null || true)
    ugrp_cam_sys=$(systemctl is-active ugrp-camera.service 2>/dev/null || true)
    pids=$(fuser /dev/video0 2>/dev/null | tr -s " " || true)
    cmds=""
    for p in $pids; do
      p_clean="${p//[^0-9]/}"
      [ -n "$p_clean" ] && cmds="$cmds $(tr "\0" " " < /proc/$p_clean/cmdline 2>/dev/null | cut -c1-80);"
    done
    printf "user=%s|sys=%s|pids=%s|cmds=%s\n" "$ugrp_cam_user" "$ugrp_cam_sys" "$pids" "$cmds"
  ' 2>/dev/null || echo "user=err|sys=err|pids=|cmds=")"

  if echo "$cam_info" | grep -qE '(user=active|sys=active|ugrp-camera)'; then
    if [ "$APPLY" = 1 ] && [ "$idle_col" = "IDLE" ]; then
      echo "[$r] stopping ugrp-camera.service holding /dev/video0"
      "${SSH[@]}" "$r" "systemctl --user stop ugrp-camera.service 2>/dev/null || true; systemctl stop ugrp-camera.service 2>/dev/null || true; sleep 0.5" >/dev/null 2>&1 || true
      cam_info="$("${SSH[@]}" "$r" '
        pids=$(fuser /dev/video0 2>/dev/null | tr -s " " || true)
        cmds=""
        for p in $pids; do
          p_clean="${p//[^0-9]/}"
          [ -n "$p_clean" ] && cmds="$cmds $(tr "\0" " " < /proc/$p_clean/cmdline 2>/dev/null | cut -c1-80);"
        done
        printf "user=stopped|sys=stopped|pids=%s|cmds=%s\n" "$pids" "$cmds"
      ' 2>/dev/null || echo "user=stopped|sys=stopped|pids=|cmds=")"
    fi
  fi

  cam_pids="$(echo "$cam_info" | sed -n 's/.*|pids=\([^|]*\)|.*/\1/p')"
  cam_cmds="$(echo "$cam_info" | sed -n 's/.*|cmds=\(.*\)/\1/p')"
  if echo "$cam_info" | grep -qE '(user=active|sys=active)'; then
    video_col="LOCKED(ugrp-cam)"
    reasons+=("video0-locked")
  elif [ -n "${cam_pids// /}" ]; then
    if echo "$cam_cmds" | grep -q "masterpi_robot_server.py"; then
      video_col="SERVER"
    else
      video_col="LOCKED(other)"
      reasons+=("video0-locked")
    fi
  else
    video_col="FREE"
  fi

  # 4) Read battery mV (read-only I2C, filter 65528 mV glitch, >= 6850 mV gate)
  batt_mv="$("${SSH[@]}" "$r" '
    for attempt in 1 2; do
      /usr/sbin/i2ctransfer -y -a 1 w1@0x7a 0x00 >/dev/null 2>&1 || continue
      raw=$(/usr/sbin/i2ctransfer -y -a 1 r2@0x7a 2>/dev/null || true)
      if [ -n "$raw" ]; then
        b0=$(echo "$raw" | awk "{print \$1}")
        b1=$(echo "$raw" | awk "{print \$2}")
        if [ -n "$b0" ] && [ -n "$b1" ]; then
          mv=$(( b0 + (b1 << 8) ))
          if [ "$mv" -ge 4000 ] && [ "$mv" -le 12000 ]; then
            echo "$mv"
            exit 0
          fi
        fi
      fi
      sleep 0.2
    done
    echo "ERR"
  ' 2>/dev/null || echo "ERR")"
  batt_mv="$(echo "$batt_mv" | tail -n 1 | tr -d '[:space:]')"

  if [[ "$batt_mv" =~ ^[0-9]+$ ]]; then
    if [ "$batt_mv" -ge "$BATTERY_MIN_MV" ]; then
      batt_col="${batt_mv} mV"
    else
      batt_col="${batt_mv} LOW"
      reasons+=("battery<${BATTERY_MIN_MV}")
    fi
  else
    batt_col="READ_ERR"
    reasons+=("battery-err")
  fi

  # 5) Check Auto WB=1 (restore if --apply and idle)
  awb_val="$("${SSH[@]}" "$r" "v4l2-ctl -d /dev/video0 -C white_balance_automatic 2>/dev/null | awk '{print \$NF}' || true" 2>/dev/null | tr -d '[:space:]')"
  if [ "$awb_val" != "1" ] && [ "$APPLY" = 1 ] && [ "$idle_col" = "IDLE" ]; then
    "${SSH[@]}" "$r" "v4l2-ctl -d /dev/video0 -c white_balance_automatic=1 -c auto_exposure=3 >/dev/null 2>&1 || true" >/dev/null 2>&1 || true
    awb_val="$("${SSH[@]}" "$r" "v4l2-ctl -d /dev/video0 -C white_balance_automatic 2>/dev/null | awk '{print \$NF}' || true" 2>/dev/null | tr -d '[:space:]')"
  fi
  if [ "$awb_val" = "1" ]; then
    awb_col="1 (OK)"
  elif [ -n "$awb_val" ]; then
    awb_col="${awb_val} (NO)"
    reasons+=("awb!=1")
  else
    awb_col="N/A"
    reasons+=("awb-err")
  fi

  # 6) --apply: sync server files, Dec 23 green-room configs, Stage 2 bundle + camera-chain.json
  if [ "$APPLY" = 1 ] && [ "$idle_col" = "IDLE" ]; then
    echo "[$r] syncing server files via sync_fleet_servers.sh --apply"
    ROBOTS="$r" REPO="$REPO" SSHCFG="$SSHCFG" bash "$KIT/sync_fleet_servers.sh" --apply || reasons+=("sync-srv-err")

    "${SSH[@]}" "$r" "mkdir -p ~/ugrp_sim2real/configs/real_robot ~/ugrp_door_v2/experiments/2026-11-12-green-wall ~/ugrp_door_v2/harness" || reasons+=("mkdir-err")

    for cf in "$KIT/configs/ras1_green_20261223.json" "$KIT/configs/ras2_green_oof_v2.json" "$KIT/configs/ugrp1_exp.json"; do
      if [ -f "$cf" ]; then
        "${SCP[@]}" "$cf" "$r:ugrp_sim2real/configs/real_robot/$(basename "$cf")" || reasons+=("sync-cfg-err")
      fi
    done

    if [ -d "$STAGE2_DIR" ]; then
      echo "[$r] syncing Stage 2 bundle -> ~/ugrp_door_v2/"
      tar -C "$STAGE2_DIR" --exclude='__pycache__' --exclude='*.pyc' -cf - . \
        | "${SSH[@]}" "$r" "tar -C ~/ugrp_door_v2 -xf -" || reasons+=("sync-s2-err")
    else
      echo "[$r] WARN: Stage 2 dir not found locally: $STAGE2_DIR"
      reasons+=("missing-stage2")
    fi

    if [ -f "$CAMERA_CHAIN" ]; then
      echo "[$r] syncing camera-chain.json -> ~/ugrp_door_v2/experiments/2026-11-12-green-wall/"
      "${SCP[@]}" "$CAMERA_CHAIN" "$r:ugrp_door_v2/experiments/2026-11-12-green-wall/camera-chain.json" || reasons+=("sync-camchain-err")
    else
      echo "[$r] WARN: camera-chain.json not found locally: $CAMERA_CHAIN"
      reasons+=("missing-camchain")
    fi
  fi

  # 7) Server status & optional --start-servers (only if idle + battery >= cutoff)
  srv_line="$("${SSH[@]}" "$r" "pgrep -af scripts/masterpi_robot_server.py | grep -v pgrep || true" 2>/dev/null || true)"
  if [ "$START_SERVERS" = 1 ] && [ "$idle_col" = "IDLE" ]; then
    if [[ "$batt_mv" =~ ^[0-9]+$ ]] && [ "$batt_mv" -ge "$BATTERY_MIN_MV" ]; then
      if [ -n "$srv_line" ]; then
        echo "[$r] restarting masterpi_robot_server.py with configs/real_robot/$cfg_name"
        "${SSH[@]}" "$r" "pkill -TERM -f scripts/masterpi_robot_server.py 2>/dev/null || true; sleep 1" || true
      else
        echo "[$r] starting masterpi_robot_server.py with configs/real_robot/$cfg_name"
      fi
      if [ -f "$cfg_local" ]; then
        # Use `;` (NOT `&& ... &`) + `setsid` + `-n -T` so no background subshell holds SSH stdout/stderr pipes open.
        "${SSH[@]}" -n -T "$r" "cd ~/ugrp_sim2real || exit 1; setsid nohup python3 scripts/masterpi_robot_server.py --board i2c --calibration configs/real_robot/${cfg_name} --port 8765 --camera-port 8766 --log ${r}_server.jsonl > /tmp/masterpi_server_${r}.log 2>&1 < /dev/null &" || true
        sleep 2
        srv_line="$("${SSH[@]}" "$r" "pgrep -af scripts/masterpi_robot_server.py | grep -v pgrep || true" 2>/dev/null || true)"
      else
        echo "[$r] WARN: local config $cfg_local missing; cannot start server"
        reasons+=("missing-cfg")
      fi
    else
      echo "[$r] refusing --start-servers: battery ${batt_mv} < ${BATTERY_MIN_MV} mV"
    fi
  fi

  if [ -n "$srv_line" ]; then
    srv_col="UP"
  else
    srv_col="DOWN"
  fi

  if [ "${#reasons[@]}" -eq 0 ]; then
    verdict="GO"
    go_count=$((go_count + 1))
  else
    verdict="NO-GO ($(IFS=,; echo "${reasons[*]}"))"
  fi

  TABLE_ROWS+=("$(printf "%-7s | %-8s | %-10s | %-18s | %-12s | %-9s | %-8s | %s" \
    "$r" "ONLINE" "$idle_col" "$video_col" "$batt_col" "$awb_col" "$srv_col" "$verdict")")
done

echo ""
printf "%-7s | %-8s | %-10s | %-18s | %-12s | %-9s | %-8s | %s\n" \
  "ROBOT" "SSH" "IDLE" "VIDEO0" "BATTERY_mV" "AUTO_WB" "SERVER" "VERDICT"
printf "%s\n" "--------+----------+------------+--------------------+--------------+-----------+----------+------------------------"
for row in "${TABLE_ROWS[@]}"; do
  echo "$row"
done
echo ""
echo "Summary: online=${online_count}/${total_count}, GO=${go_count}/${total_count}, mode=${mode_label}"
if [ "$APPLY" = 0 ]; then
  echo "Tip: rerun with --apply --start-servers once robots are powered on and charged (>= ${BATTERY_MIN_MV} mV)."
fi
exit 0
