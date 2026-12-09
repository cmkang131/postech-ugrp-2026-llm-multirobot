# real_masterpi: 실물 Hiwonder MasterPi 명령 경로와 벤치 기록

노트북이 ACT·접근·놓기를 돌리고, 로봇의 Raspberry Pi 4B는 TCP로 받은 JSON 한 줄(바퀴 4, 펄스 길이 4, 서보 5)을 시간에 맞춰 STM32 확장 보드에 쓴다. 3D 시뮬레이터와 같은 명령 규약을 쓰고, 로봇마다 다른 바퀴 배선, 펄스 배율, 서보 오프셋, 카메라 각도는 `configs/<robot_id>.json` 한 파일에서 맞춘다.

**실물에서 검증된 상자 들기는 아직 0건이고, 3대 실물 배송 완주도 0건이다.** 기록된 실물 시행은 모두 상자 접근이나 ACT 집기 단계에서 중단됐고, 상위 협업 구조까지 간 실물 시행은 없다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `real_robot/server.py` | Pi 쪽 TCP 서버(JSON 한 줄씩)와 노트북 쪽 `RobotLink` |
| `real_robot/executor.py` | 명령 검사·적용, 펄스 끝 정지, 범위 밖 명령 거부, 기록 |
| `real_robot/boards.py` | 가짜 보드와 실제 I2C 보드(STM32 `0x7A`, 버스 1, 모터 5 ms·서보 간격) |
| `real_robot/calibration.py` | 로봇별 보정 JSON 로드 |
| `real_robot/camera_warp.py` | 실기 640×480 손목 프레임을 시뮬 카메라 기하로 리맵 |
| `real_robot/adapter.py` | 카메라 워프, 비전 임계값, 시작 전 점검을 묶은 어댑터 |
| `real_robot/overhead_real.py` | 천장 카메라 ArUco(`DICT_4X4_50`) 위치 추정. 평가 전용이며 로봇 입력으로 쓰지 않음 |
| `real_robot/pi_check.py` | Pi에서 도는 읽기 전용 점검(배터리, 카메라, I2C, 온도) |
| `scripts/masterpi_robot_server.py` | Pi 쪽 실행 진입점 |
| `scripts/masterpi_control.py`, `solo_pipeline/harness/` | 위 모듈이 불러 쓰는 보드 제어, 명령 계약, 지면 투영 코드 |
| `configs/ugrp1.json`, `configs/ras2.json` | 로봇별 보정(구조도의 `configs/real_robot/`). `ras1`의 보정 파일은 없다 |
| `bench/ugrp1_t03_camera_bench.json`, `bench/bench_pitch8deg_30mm.csv` | `ugrp1` 84회 벤치 원자료(30 mm 빨간 큐브, 손목 카메라 8° 기울임) |

## 하드웨어 없이 확인

가짜 보드로 Pi 서버를 띄우고 명령 한 줄을 보내 볼 수 있다.

```bash
cd real_masterpi
python3 -B scripts/masterpi_robot_server.py --calibration configs/ugrp1.json --board fake --host 127.0.0.1 --port 18765 &
python3 -B -c "
from real_robot.server import RobotLink
l = RobotLink('127.0.0.1', 18765)
pwm = {'1': 1500, '3': 1500, '4': 1500, '5': 1500, '6': 1500}
print(l.init_servos(pwm, 0.5))
print(l.send({'t': 0.0, 'wheels': [0.35]*4, 'duration_s': [0.1]*4, 'pwm': pwm}))   # applied
print(l.send({'t': 0.1, 'wheels': [0.9, 0, 0, 0], 'duration_s': [0.1, 0, 0, 0], 'pwm': pwm}))   # rejected
print(l.stop('done'))"
```

실제 보드로 돌릴 때는 Pi에서 `--board i2c`로 서버를 띄우고, 노트북에서 `RobotLink('<ROBOT_IP>', 8765)`로 연결한다.
