# 부록 A. 주요 하이퍼파라미터

이 문서는 2026 POSTECH UGRP 4.0033844.01 최종보고서의 부록 A 내용이며, 보고서를 13쪽으로 줄이면서 여기로 옮겼다.

표 A.1. 2D 실행과 3D·실물 스택의 주요 설정값.

| 설정 | 값 | 위치 |
|---|---|---|
| 프로토콜 | `matched` | `run.json` `protocol` |
| 계획 지평 $H$ | 5 (대조군 1) | `--horizon` |
| 결정당 출력 한도 | 16,384 (8k–32k 변화) | `max_output_tokens` |
| 생각 상한 (`think8k`) | 8,192 | 통제 실행 |
| 작성자당 수리 / 정체 판정 | 2회 / 3라운드 | `matched_protocol.py` |
| 환경 스텝 / 계획 라운드 상한 | 30 / 30 | `matched_protocol.py` |
| GROUP 블록 크기 $k$ | 3 (변화 1, 2, 6, 12) | 실행 설정 |
| 문 자리 용량 | 1 | `rooms_doors.py` |
| 문 우선순위 | 계획 순서(기본) / `hash`(`h12` 민감도) | `sensitivity_launch.py` |
| 비동기 이동 1걸음 | `step_s` $=3.0$ s | `async.json` |
| 깨우기 방식 | `wake=event` | `async.json` |
| 하이브리드 하트비트 $\tau$ | 30 / 120 / 600 s | `UGRP_HYBRID_HEARTBEAT_S` |
| 결함 시점 | 이동 4회(`poffm4`, `hw2m4`), 이동 0–10회(`link1m`) | `fault.json` |
| MuJoCo / OpenCV | 3.16.0 / 5.0.0 | `REPORT-ROOMS3.md` |
| MJCF 액추에이터 | 30 (로봇당 바퀴 4 + 팔 4 + 손가락 2) | `rooms3/scenes/seed-0/scene.xml` |
| ACT 체크포인트 | `solo-act-model-gseg-step4000` | `sim2real-work/models/` |
| 실물 보드 속도 / 서보 PWM | 35–100 / 500–2500 | `boards.py` |
| 손목 카메라 / 모델 입력 | 640×480 / 320×240 | `camera_warp.py` |
