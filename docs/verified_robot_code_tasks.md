# 검증된 로봇·코드·태스크 레퍼런스 (STAGE 0)

작성 2026-12-09. 아래 모든 항목은 이 날 실제 파일을 읽어 확인했다. 원본 디렉터리는 읽기만 했다.

상태 표기:
- **[코드]** 소스 코드나 실행 산출물(`async.json`, `fault.json`, `sensitivity.json`, MJCF, 벤치 JSON)에서 직접 확인
- **[보고서]** 프로젝트 보고서(`REPORT-*.md`, `README.md`, `notes.md`)에서 확인
- **[논문만]** `20261208-paper-v3/paper_v6_human_20261208.tex`에만 있고 원 실행 기록은 이번에 다시 열지 않음
- **[미확인]** 어디에서도 찾지 못함

경로 약어: `B1H` = `claude-work/20261127-colab/run/ugrp-b1h`, `P3` = `claude-work/20261123-phase3`, `S2R` = `sim2real-work`, `PAPER` = `claude-work/20261208-paper-v3/paper_v6_human_20261208.tex`

---

## 0. 요청서와 실제 파일이 다른 곳

| 요청서 표현 | 실제 확인값 | 근거 |
|---|---|---|
| 하트비트 폴백 `τ=600 s` | HYBRID 실행 18개의 `async.json`: 120 s 12개, 30 s 3개, 600 s 3개. 600 s는 `roi3v2-poffm4-ultra`, `roi3v2-none-ultra`, `roi3v2-poffm4-glm53`. 기본값은 없고 환경변수 `UGRP_HYBRID_HEARTBEAT_S`로 지정 | [코드] `B1H/async_launch.py:165-172`, `B1H/runs/*HYBRID*/async.json` |
| `mix_launch.py` = 동기 턴 실행기 | `mix_launch.py`는 리더/멤버 역할별로 모델을 나누는 런처(`--role-models`)로, `run_chen2d.py`를 감싼다. 동기 라운드 루프는 `horizon.py`·`episode.py`의 `run_rounds` | [코드] `B1H/mix_launch.py:1-20`, `B1H/async_launch.py:3` |
| HYBRID = 4번째 프레임워크 | `--frameworks` 값이 아니다. `--frameworks CMAS` + `UGRP_HYBRID_HEARTBEAT_S`로 켜며, 중앙 응답 지연이 τ를 넘거나 계획자가 τ 동안 오프라인이면 OWN으로 한 방향 전환 | [코드] `B1H/async_launch.py:40-42, 197-198, 721-723` |
| `door_priority=hash` = 격자 기본 규칙 | 선택 플래그(`sensitivity_launch.py --door-priority hash`). 규칙 `sha256(seed:step:canonical_robot)`. 이 플래그가 켜진 실행은 `h12g16dp-bolt-4x3-GROUP`, `h12o16dp-bolt-4x3-OWN` 두 개. 기본 문 충돌 규칙은 계획 순서 우선 | [코드] `B1H/sensitivity_launch.py:34`, `B1H/sensitivity.py:19`, `B1H/runs/h12g16dp-bolt-4x3-GROUP/sensitivity.json`, `B1H/rooms_doors.py:18-22` |
| 5-DOF 팔 + 그리퍼 | MJCF 로봇당 액추에이터: 바퀴 4 (`wheel_fl/fr/rl/rr_drive`), 팔 4 (`arm_yaw`, `shoulder`, `elbow`, `wrist`), 손가락 2 (`gripper_left/right`). 실물 명령 한 줄은 바퀴 4 + 서보 5. 팔 4관절 + 그리퍼 1 = 서보 5개 | [코드] `P3/rooms3/scenes/seed-0/scene.xml`, `S2R/repo/real_robot/README.md:3` |
| 직렬/PWM 팔 | 우리 코드는 STM32 확장 보드 I2C(`0x7a`) 레지스터에 PWM 펄스(500–2500)를 쓴다(`I2CBoard.write_servo`). 제조사 SDK 문서에는 버스 서보 API도 있다 | [코드] `S2R/repo/real_robot/boards.py:40-70`, `S2R/repo/docs/sim2real_measurement_protocol.md:475` |
| 천장 Logitech C920 | 저장소, 실험 폴더, 논문 어디에도 "C920"·"Logitech"이 없다. 실물 천장 카메라 코드는 있다(`overhead_real.py`, 평가 전용, 로봇 입력으로 쓰지 않음). 기종은 미확인 | [미확인] / [코드] `S2R/repo/real_robot/overhead_real.py:1-16` |
| `SIM2REAL-HANDOVER.md` | 이 이름의 파일이 없다(`find -maxdepth 5`, runs·.git·.venv 제외). 대신 `S2R/repo/real_robot/README.md`, `S2R/repo/docs/sim2real/*.md`, `S2R/release-act-wide-retrain/notes.md`를 읽었다 | [미확인] |
| ACT `solo-act-model-gseg-step4000` | 실재: `S2R/models/solo-act-model-gseg-step4000{,.zip}`, `S2R/colab_act_server.py:2`. 넓은 시작점 재학습 모델은 따로 있다: `solo-act-wide1-seg-step8000`, `solo-act-wide1-histmask-seg-step8000` | [코드] |
| "4 mm 격차" | 4 mm는 그리퍼 측면 여유(한쪽)다. 손가락 중심선 4 mm 안에서 닫힌 8판 중 7판 성공, 4 mm 밖 31판 모두 실패. 실물 최소 전진 15.3 mm가 이 여유의 약 4배 | [논문만] `PAPER:375, 388` |
| 2-방 넘겨주기 게이트 결과 | `REPORT-HANDOVER-GATE.md`에는 FIX3 3/12, FIX4 9/12, FIX5(역할 교체) 8/12까지 있고 FIX6는 대기. 21/24(11/12 + 10/12)는 논문에만 있다 | [보고서] `P3/REPORT-HANDOVER-GATE.md:593` / [논문만] `PAPER:339` |
| `ras1` 보정 | `configs/real_robot/`에 `ugrp1.json`, `ras2.json`만 있고 `ras1.json`은 없다. `ras1`은 점검 기록(`fleet_ras1_20261125.json`)만 있다 | [코드] |

---

## 1. 2D 협업·시뮬레이터 코드 (`B1H`, 최상위 `.py` 61개)

### 1.1 진입점과 런처

| 파일 | 역할 | 상태 |
|---|---|---|
| `run_chen2d.py` | 기본 진입점. `--env {boxnet1, boxnet2, rooms}`. Chen 외 BoxNet1 원본 모듈을 먼저 바이트 그대로 불러온 뒤 확장 프로토콜을 붙인다 | [코드] `:1-15` |
| `mix_launch.py` (124줄) | 역할별 모델 런처. `--role-models leader=<id>,member=<id>`. 리더 역할(CMAS 작성자, HMAS-2 중앙, GROUP 팀 작성자)과 멤버 역할(OWN 작성자, 로컬 검토)을 서로 다른 모델로 보낸다. `or/` 모델은 OpenRouter `:free` 경로(`or_route.py`) | [코드] `:1-20` |
| `async_launch.py` (1,107줄) | 이산사건 비동기 실행 오버레이. 해시가 걸린 프로토콜 파일은 건드리지 않고 `horizon.run_rounds`, `episode.run_rounds`를 프로세스 안에서 패치 | [코드] `:1-55` |
| `fault_3r_launch.py` (240줄) | 3대 결함 주입 런처. `async_launch`의 결함 훅에 `FaultModel`을 설치 | [코드] `:75-160` |
| `far_launch.py` / `rooms_far.py` | `--map-set scaled:far<R>` (모든 상자가 목표에서 멀리 시작) | [코드] `far_launch.py:1`, `rooms_far.py:1` |
| `sensitivity_launch.py` / `sensitivity.py` | 문 우선순위(`--door-priority hash`), 수신자 일시정지 민감도 | [코드] |
| `intent_launch.py`, `dmas_launch.py`, `obs_launch.py`, `think_launch.py`, `cap_launch.py` | INTENT·DMAS 구조, 관측 범위(`full/local/neighbor`), 사고 예산, 출력 한도 변형 | [코드] 파일 존재 확인 |

### 1.2 프로토콜·환경 모듈

| 파일 | 역할 | 상태 |
|---|---|---|
| `matched_protocol.py` (255줄) | `matched` 프로토콜의 공통 지시문·보드 분할·이력. `REPAIRS_PER_WRITER=2`, `DEFAULT_STALLED_ROUNDS=3`, `DEFAULT_ENV_STEPS=30`, `DEFAULT_PLANNING_ROUNDS=30`. 출력 형식: 공동 작성자는 `Agent[row, col]`→행동 문자열 JSON 객체 리스트, OWN은 자기 행동 문자열(또는 `null`) 리스트 | [코드] `:10-40` |
| `plan_parse.py` (793줄) | JSON 응답 파서(`PlanParser`, `read_matched_joint`, `read_own_reply`, 절단 응답 앞부분 살리기 `cut_reply_prefix`). 행동 문법 `move(box_<색>, square[r, c])`, `move(box_<색>, target_<색>)`, 문 이동 `DOOR_MOVES` | [코드] `:9-60, 245-709` |
| `horizon.py` (765줄) | H걸음 계획(`--horizon`, H>1은 CMAS·DMAS·OWN·GROUP만), 동기 라운드 실행과 수리 | [코드] `:22-29` |
| `rooms_doors.py` (333줄) | `rooms-doors` 규칙. 방=격자 칸, 로봇 1대씩. 인접 두 방 사이 문 자리 1개(`door[0.5, 1.0]` 형식), 용량 N(실험은 N=1). 문 위 상자 `box_<색>@r_c`는 수신 로봇만 옮길 수 있다. 같은 스텝에 빈 문은 계획 순서상 첫 도착 1개만 받고 나머지는 `door_collision` | [코드] `:1-25` |
| `rooms_doors_planning.py` | 오라클 병렬 계획(`parallel_plan`, `plan_next`, 테스트용) | [코드] `:251-254` |
| `map_sets.py` | `legacy` / `scaled:R`(로봇당 상자 R개) 지도 묶음. `envs-scaled/r<R>/`에 따로 등록해 섞이지 않게 함 | [코드] `:1-62` |
| `LLM.py`, `role_models.py`, `or_route.py` | 모델 호출, 역할별 라우팅, OpenRouter 경로 | [코드] 파일 존재 |

### 1.3 협업 구조

| 구조 | 작성자 | 상태 |
|---|---|---|
| `CMAS` | 중앙 1명이 전원의 공동 계획 | [코드] `async_launch.py:8` |
| `GROUP` | k대씩 블록장(기본 k=3) | [코드] / [논문만] k=3 기본 `PAPER:164` |
| `OWN` | 로봇마다 자기 행동만 | [코드] |
| `HYBRID` | CMAS로 돌다가 τ 초과 시 OWN으로 영구 전환 | [코드] `async_launch.py:40-42` |
| `HMAS-2`, `GROUP-HMAS2`, `DMAS`, `INTENT` | 동기 실행에서만. 비동기 런처는 HMAS-2·GROUP-HMAS2·DMAS를 거부 | [코드] `async_launch.py:90` |

### 1.4 비동기 이산사건 시계 (`async_launch.py:7-50`)

- 작성자(CMAS 1, GROUP G, OWN N)는 열린 계획 주기가 없을 때 보내진다. 응답 도착 = 보낸 시각 + 실측 `elapsed_seconds`.
- 로봇별 명령 큐: 계획 i걸음은 `deliver_t + (i+1)·step_s`에 끝난다. 실험값 `UGRP_ASYNC_STEP_S=3.0` (실행 기록 `async.json`의 `step_s: 3.0`).
- 같은 순간에 끝나는 이동은 하나의 공동 스텝으로 동기 실행기와 같은 경로로 처리(문 충돌 포함). 그 안의 로봇 순서는 (에피소드 시드, 로봇, 명령 일련번호)의 sha256.
- 완료 시점에 이동을 다시 검사하고, 낡은 이동이면 같은 계획의 그 로봇 나머지 이동을 버린다.
- 깨우기 `UGRP_ASYNC_WAKE=event`(기본): 자기 칸과 자기 문 자리에 할 일이 있을 때만 호출.
- 호출은 순차로 내고 지연만 독립인 것처럼 겹친다(엔드포인트 대기열은 모델링하지 않음, 문서에 명시).

### 1.5 이동 기반 결함 주입 (`fault_3r_launch.py:75-160`, 실행 기록 `fault.json`)

| 실행 이름 | `fault_mode` | 매개변수 | 의미 |
|---|---|---|---|
| `poffm4` | `planner_offline_moves` | `k_moves=4` | 이동 4회 뒤 중앙 계획자 영구 단절 |
| `link1m` | `robot_link_moves` | `robot_idx=1, delay_s=20.0, start_moves=0, end_moves=10` | 이동 0–10회 구간에서 로봇 1 링크 20 s 지연 |
| `hw2m4` | `robot_hw_moves` | `robot_idx=2, k_moves=4` | 이동 4회 뒤 로봇 2 영구 고장(`rooms-doors`에서만 허용) |

시간 기반 변형(`planner_offline`, `robot_link`, `robot_hw`)도 있다. 첫 실험 `roi3`가 시간 기반, 후속 `roi3v2`가 이동 기반.

### 1.6 지도 묶음

| 이름 | 내용 | 상태 |
|---|---|---|
| `1×3` … `6×3` | 격자 3대–18대 | [논문만] `PAPER:155` / 실행 이름 `*-1x3-*`, `*-4x3-*` [코드] |
| `scaled:1`, `scaled:2` | 로봇당 상자 1개, 2개 | [코드] `map_sets.py` |
| `scaled:far2` | 상자가 목표에서 먼 지도 | [코드] `far_launch.py` |
| `h12` | 12대(4×3), 상자 24개 고밀도 | [코드] 실행 `h12c16-*-4x3-CMAS`, `harder12_checks/register_r2_harder.py` / 상자 수 [논문만] `PAPER:156` |
| 출력 예산 | 기본 16k, 실험 8k–32k | [논문만] `PAPER:159` |
| `H=5` | 한 호출에 로봇당 최대 5걸음, 대조군 H=1 | [논문만] `PAPER:159` / `--horizon` [코드] |

---

## 2. 3D MuJoCo 시뮬레이션·조작 스택 (`P3`, `claude-work/20261130-mujoco-pilot`)

| 항목 | 값 | 근거 |
|---|---|---|
| 엔진 | MuJoCo 3.16.0, OpenCV 5.0.0 | [보고서] `P3/REPORT-ROOMS3.md` R1 검증 표 |
| 로봇 | MasterPi 3대 `r1/r2/r3`, 하나의 MJCF(`model="ugrp_masterpi_multi_v2+masterpi_v3"`). 액추에이터 30개 = 3 × (바퀴 4 + 팔 4 + 손가락 2), 손가락–상자 접촉 쌍 18개, equality 제약 0 | [코드] `P3/rooms3/scenes/seed-0/scene.xml` / [보고서] |
| 방 | 3개, 각 2.65 × 2.70 m, 문 2개(폭 1.10 m), 문마다 방향별 1상자 자리 2개(중심 간격 0.55 m), 7.95 m 일렬 | [보고서] `REPORT-ROOMS3.md` R1 |
| 벽 | 두께 0.05 m, 높이 0.40 m | [보고서] `REPORT-HANDOVER-GATE.md:9` |
| 상자 | 34 × 40 × 32 mm, 30 g, 상자마다 free joint | [보고서] `REPORT-HANDOVER-GATE.md` 바닥 표 |
| 목표 표지 | ArUco 4×4 카드 0.25 m, 마커 0.1875 m, 중심 높이 0.130 m. Sign 11/12/13 = 방 r1/r2/r3, 남쪽 벽 | [보고서] 같은 표 / `REPORT-ROOMS3.md` |
| 천장 위치추정 | 겹치는 천장 시야 2개. 최대 위치 오차 0.00660 m, 최대 yaw 오차 0.0832 rad (36개 기준 전부 통과, 로봇 시야 9개) | [보고서] `REPORT-ROOMS3.md` R1 검증 표 |
| 손목 인식 | `SurveyApproach`(색 지정 상자 선택·접근·면 정렬), `seg5_v1` 고정 색 분류 전처리(학습 없음) | [보고서] `REPORT-HANDOVER-GATE.md` 동작 1단계 / [코드] `P3/exec/harness/seg_frontend_v1.py:1,20`, `approach_survey_v1.py` |
| 파지 | CPU `GraspActor` + `ChunkExecutor`, ACT 체크포인트 `solo-act-model-gseg-step4000` | [보고서] / [코드] `S2R/models/`, `S2R/colab_act_server.py:2` |
| 놓기 | `ReleaseCodeV1`, 87행 배치 재생표, 정지 관측 10회 | [보고서] `REPORT-HANDOVER-GATE.md`, `REPORT-ROOMS3.md` R2 |
| 2D→3D 변환 | `rooms3/convert.py` + `rooms3/maps.py`. 등록된 `1x3` `scaled:1` 보드를 v20 매니페스트와 바이트 대조, 시드 0/3/6. 3상자 16개 시드 모두 칸 배정·목표 개수 보존 | [보고서] `REPORT-ROOMS3.md` R1 |
| 동역학 표시 | 모든 기록에 `STRUCTURAL_ONLY_DYNAMICS_UNCALIBRATED` | [보고서] `REPORT-ROOMS3.md` R2 |
| rooms3 모듈 | `board.py`, `camera_rig.py`, `check_camera.py`, `check_step.py`, `checks.py`, `convert.py`, `maps.py`, `motors.py`, `picture.py`, `runtime.py`, `scene.py`, `steps.py` | [코드] `ls P3/rooms3` |
| 넘겨주기 실행기 | `exec/sim/handover_scene.py`, `exec/scripts/handover_world.py`, `exec/harness/handover_policy.py` | [보고서] `REPORT-HANDOVER-GATE.md` 실행기 표 |

### 2.1 태스크 결과

| 태스크 | 결과 | 상태 |
|---|---|---|
| 2-방 넘겨주기 게이트(12개 미리 고른 시행 × 원래/역할 교체 표) | FIX3 3/12, FIX4 9/12, FIX5 역할 교체 8/12 | [보고서] `REPORT-HANDOVER-GATE.md:300, 593` |
| 같은 게이트 최종 | 원래 11/12 + 역할 교체 10/12 = 21/24 (87.5%) | [논문만] `PAPER:339` |
| 3-방 이송(시드 0/3/6) | Continuation 1: 요청 이동 10개 중 7개 배치가 관측됐으나 1,500 s 예산에서 잘려 채점 안 됨 | [보고서] `REPORT-ROOMS3.md` 머리말 |
| 3-방 고정 계획 최종 | 세 시드 중 두 개 완수 | [논문만] `PAPER:339` |
| 넓은 시작점 40개 ACT 스트레스 | ACT 단독 2/40 → 바퀴 이력 가림 7/40 → 데드존 수정 `P0` 8/40. RGB 사전 정렬 `P5` 명목 38/40. 회전 이득 2.0배 32/40, 2.5배 18/40. 복합 조건 11/40, 9/40 | `release-act-wide-retrain/notes.md`에서 7/40(histmask) [보고서], 나머지는 [논문만] `PAPER:364-377` |

---

## 3. 실물 Hiwonder MasterPi 하드웨어 스택 (`S2R`)

| 항목 | 값 | 근거 |
|---|---|---|
| 로봇 | `ugrp1`, `ras1`, `ras2` | [코드] `S2R/fleet_{ugrp1,ras1,ras2}_20261125.json` |
| 연산 | Raspberry Pi 4B + Hiwonder 확장 보드(GPIO 40핀) | [보고서] `S2R/repo/docs/masterpi_technical_architecture.md:10, 43` |
| 보드 버스 | STM32 확장 보드 I2C `0x7A`, 버스 1. 연속 프레임 드랍 때문에 모터 5 ms / 서보 간격을 둠 | [코드] `real_robot/pi_check.py:19`, `real_robot/boards.py:40-70` |
| 섀시 | 메카넘 바퀴 4개. 보드 속도 정수 35–100(35 미만 금지) | [코드] `boards.py` `write_motor` / [보고서] `real_robot/README.md` |
| 팔 | 서보 5개(팔 4관절 + 그리퍼), PWM 500–2500 | [코드] `run_ugrp1_t03_bench.py` `POSE_BENCH` 서보 ID 1,3,4,5,6 / [보고서] 측정 프로토콜 `:475` |
| 손목 카메라 | 640×480 어안, 모델 입력 320×240. `camera_warp.py`가 실기 프레임을 시뮬 카메라로 리맵 | [보고서] `docs/sim2real/02_robot_interface.md:12`, `real_robot/README.md` |
| 천장 카메라 | `overhead_real.py`, 시뮬과 같은 상단 ArUco 카드(`DICT_4X4_50`), 평가 전용. 기종 미확인 | [코드] |
| 제어 구조 | 노트북이 ACT·접근·놓기를 돌리고, Pi는 TCP JSON 한 줄(바퀴 4, 펄스 4, 서보 5)을 받아 시간을 지켜 보드에 씀(`server.py`, `executor.py`). 로봇별 보정은 `configs/real_robot/<id>.json` 한 파일 | [보고서] `real_robot/README.md` |
| 원격 ACT | `colab_act_server.py`(Colab T4에서 gseg-step4000 서빙), `colab_act_worker.py`(같은 stdin/stdout 프로토콜) | [코드] 머리 주석 |
| 벤치 | `ugrp1` 84회: `experiments/sim2real-20261125-T03-ugrp1/ugrp1_t03_camera_bench.json`(84개 항목), `bench_pitch8deg_30mm.csv`(84행). 짝지은 펄스 ≤0.15 s, 30 mm 빨간 큐브 | [코드] |
| 벤치 요약 | 최소 전진 15.3 mm (n=6, 시뮬 10.95 mm, +40%), 측면 누수 약 14%, 회전 2–3배(속도 40), ACT 지연 중앙값 1.0–1.1 s(2코어 CPU), 데드존 드롭 49–81%(실물 로그 7회) | [논문만] `PAPER:381-393`. 원자료 재계산은 하지 않음 |
| 실물 결과 | 검증된 들기 0건, 3대 배송 완료 0건. 12/1 `ugrp1` 12회 들기 없음, 12/4 종단간 11회 모두 중단(접근 7, ACT 4), `ras2` ACT 단독 6회 모두 목표 상실 | [논문만] `PAPER:400` / `real_robot/README.md` 머리말 "실물에서 아직 돌려 보지 않았다(가짜 보드 시험만)"는 11-19 시점 |

---

## 확인 안 됨

- 천장 카메라 기종(Logitech C920 여부).
- `SIM2REAL-HANDOVER.md` 파일. 존재하지 않는 것으로 보인다.
- 21/24, 3-방 2/3 완수, 40-seed 수치 대부분, 벤치 요약 수치(15.3 mm, 14%, 2–3배, 1.0–1.1 s, 49–81%)는 논문 원고에만 있고 원 실행 기록으로 다시 계산하지 않았다. 84회라는 표본 수만 원자료로 확인했다.
- `ras1`의 보정 파일과 벤치 기록.
