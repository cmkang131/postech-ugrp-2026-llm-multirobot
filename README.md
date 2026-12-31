# LLM-based multi-robot coordination: 2D grid, 3D MuJoCo, and Hiwonder MasterPi

2026 POSTECH UGRP Track 1 (project 4.0033844.01). Code, run manifests, and analysis data for a study of how LLM planning structures (central, block, per-robot, heartbeat hybrid) behave as team size, output-token budget, and mid-task faults change, on a rooms-and-doors box transport task that we also moved to a 3D MuJoCo scene and to real Hiwonder MasterPi robots.

---

## LLM 기반 다중 로봇의 자연어 통신을 활용한 자율적 역할 분담 및 협력 이송 검증

| | |
|---|---|
| 과제번호 | 4.0033844.01 (2026 POSTECH UGRP Track 1) |
| 멘토교수 | 한수희 (POSTECH 전자전기공학과) |
| 팀원 | 강창민(팀장), 김준오, 이현승, 공경빈 |
| 최종보고서 | [`docs/UGRP_최종보고서_4.0033844.01.pdf`](docs/UGRP_최종보고서_4.0033844.01.pdf) (13쪽) |
| 포스터 | [`docs/UGRP_연구포스터_A1_4.0033844.01.pdf`](docs/UGRP_연구포스터_A1_4.0033844.01.pdf) |

![로봇·코드 전체 구조](assets/fig_arch_robot_code.png)

**그림 1.** 로봇·코드 전체 구조(보고서 그림 2.1). (A) 협업 구조와 `matched` 프로토콜, (B) 실행기·비동기 시계·결함 주입, (C) 2D 격자와 3D MuJoCo, (D) 실물 MasterPi 명령 경로. 고정폭 글자는 이 저장소에 있는 실제 파일 이름이다.

![세 층위 실험 설계](assets/fig_task_design.png)

**그림 2.** 같은 방–문–표지 무대를 2D 격자, 3D MuJoCo, 실물 MasterPi 세 층위에서 검증한 설계(보고서 그림 3.1).

## 무엇을 했나

로봇마다 방이 하나씩 있고, 다른 방의 목표로 가야 하는 상자는 용량 1짜리 문 자리를 거쳐 넘긴다. 언어 모델이 누가 어느 상자를 언제 문으로 보낼지 JSON으로 쓰고, 시뮬레이터가 그 계획을 실행한다. 협업 구조는 호출 한 번에 몇 대의 계획을 쓰느냐(블록 크기 $k$)로 나뉜다. 중앙 구조 CMAS는 $k=N$, 블록 구조 GROUP은 $1<k<N$, 로봇별 작성 OWN은 $k=1$이다. HYBRID는 CMAS로 돌다가 중앙 응답이 하트비트 $\tau_{\text{hb}}$ 안에 오지 않으면 OWN으로 한 번 전환한다.

구조 선택은 출력 한도를 넘을 확률을 제약으로 둔 조정 비용 최소화로 정리했다.

$$
\min_{k}\; \Big\lceil \tfrac{N}{k} \Big\rceil \tau_{\text{lat}} + \lambda_{\text{bnd}} E_{\text{cut}}(k)
\quad \text{s.t.} \quad
\mathbb{P}\big(L_{\text{out}}(k,\rho,H) > L_{\max}\big) \le \epsilon
$$

$L_{\text{out}}$은 작성자 한 명이 호출 한 번에 내는 출력 토큰(생각+답), $\rho$는 로봇당 상자 수, $H$는 한 번에 계획하는 걸음 수, $E_{\text{cut}}(k)$는 블록 경계를 가로지르는 문 자리 수다. $k$가 커지면 호출과 경계 비용은 줄고 출력 길이는 늘어난다. 출력 한도가 넉넉하면 $k=N$이 낫고, 한도가 줄면 제약을 만족하는 가장 큰 $k$로 내려간다. 중앙 응답이 끊길 수 있으면 $k=N$에 HYBRID 전환 규칙을 붙인다. 이 식은 결과를 정리하는 기준이고, $\lambda_{\text{bnd}}$와 $\epsilon$을 데이터에 맞춰 추정하지는 않았다.

## 주요 결과

층위를 섞지 않도록 2D, 3D, 실물을 따로 적었다. 2D 수치는 모두 목표 12판을 채운 실행이고, 전체 Holm $p$는 검정 79개 전체를 한 묶음으로 보정한 값이다. 79개 검정 가운데 18개가 전체 Holm $p<0.05$를 통과했다.

| 층위 | 조건 | 결과 | 근거 |
|---|---|---|---|
| 2D 격자 | Super 120B, 12대, 출력 한도 16k | CMAS 3/12 완주(실패는 모두 출력 절단), GROUP($k=3$)은 6–18대 모두 12/12 | 보고서 그림 4.1 |
| 2D 격자 | 같은 조건에서 생각만 8k로 제한 | CMAS 3–18대 모두 12/12 | 전체 Holm $p=0.022$ |
| 2D 격자 | Super 120B(NIM), 12대, 출력 한도 12k | GROUP 1/12, OWN 12/12 | 전체 Holm $p=7.1\times10^{-4}$ |
| 2D 격자 | Bolt 4B, 3대 비동기, 이동 4회 뒤 중앙 단절(`poffm4`) | CMAS 0/12, HYBRID 12/12 | 전체 Holm $p=5.8\times10^{-5}$ |
| 3D MuJoCo | 실시간 LLM 협업 파일럿(`f96x8`, Super 120B, 시드 3) | 6판 중 5판 완주. 완주한 CMAS 판은 OWN보다 호출이 4.5배 적음 | 보고서 표 5.1 |
| 3D MuJoCo | 넓은 시작점 40개, ACT 앞에 RGB 사전 정렬(`P5`) | 들기 38/40† | 보고서 그림 5.2 |
| 실물 MasterPi | `ugrp1` 벤치 → `ras1` 자율 들기 → 초록 아레나 `ras1`·`ras2` 릴레이 (12/30) | **온보드 손목 카메라 단독 2대 방 간 릴레이 풀 사이클(`ras2` 문 배치 → `ras1` 수거 → `AprilTag ID 1` 배치) 완주** + 실시간 NIM `CMAS/OWN` 키트(44/44 테스트, 12/12 드라이런) | 보고서 표 5.3, 그림 5.3 |

† 팀 논문 원고에 정리된 수치를 원 실행 기록으로 다시 계산하지 않고 옮긴 값이다. 실물 벤치 요약 수치(최소 전진 15.3 mm, 회전 이득 2–3배 등)도 같은 성격이다. 어느 값이 코드·실행 기록으로 확인됐고 어느 값이 원고에만 있는지는 [`docs/verified_robot_code_tasks.md`](docs/verified_robot_code_tasks.md)에 항목별로 적어 두었다.

79개 검정 전체와 대조별 $p$값은 [`analysis/EXPERIMENT_MATRIX.md`](analysis/EXPERIMENT_MATRIX.md), 하이퍼파라미터는 [`analysis/HYPERPARAMETERS.md`](analysis/HYPERPARAMETERS.md)에 있다. 두 파일은 13쪽으로 줄이면서 보고서에서 뺀 부록 A·B다.

## 저장소 구성

```
.
├── README.md
├── LICENSE                     MIT (예외는 THIRD_PARTY_NOTICES.md)
├── THIRD_PARTY_NOTICES.md      Chen 외 BoxNet(MIT), Nav2 AMCL 파생 파일 4개(LGPL-2.1+) 등
├── licenses/                   LGPL-2.1 전문
├── assets/                     구조도·실험 설계도 (PNG, SVG)
├── sim_2d/                     2D rooms-doors 격자 시뮬레이터와 LLM 협업 실행기
│   ├── run_chen2d.py           기본 진입점 (동기 라운드)
│   ├── async_launch.py         이산사건 비동기 실행 오버레이 (HYBRID 포함)
│   ├── fault_3r_launch.py      이동 기반 결함 주입 (poffm4, link1m, hw2m4)
│   ├── mix_launch.py           리더/멤버 역할별 모델 런처
│   ├── matched_protocol.py     구조 공통 지시문·보드·이력
│   ├── plan_parse.py           JSON 응답 파서
│   ├── rooms_doors.py          방–문 규칙 (문 자리 용량, 문 충돌)
│   ├── brain/llm.py            모델 호출 클라이언트 (키는 파일에서 읽음)
│   └── envs*/                  등록된 지도 (manifest와 sha256)
├── sim_3d_mujoco/              3D MuJoCo 장면과 조작 스택 소스
│   ├── rooms3/                 2D→3D 변환, 장면, 모터, 카메라, 시드 0/3/6 MJCF
│   ├── exec/harness/           SurveyApproach, seg5_v1, ACT 파지, ReleaseCodeV1
│   ├── exec/sim/, exec/scripts/  MasterPi 모델, 넘겨주기 장면·월드
│   └── handover/               넘겨주기 시행 기록·채점
├── real_masterpi/              실물 Hiwonder MasterPi 코드와 보정·벤치 기록
│   ├── real_robot/             노트북–Pi TCP 서버, 실행기, STM32 I2C 보드, 카메라 리맵
│   ├── green_room_kit/         12/23–30 초록 아레나 자율 파지·릴레이 스킬 및 CMAS/OWN 실물 실험 키트
│   ├── scripts/, solo_pipeline/  Pi 쪽 진입점과 위 모듈이 불러 쓰는 명령 계약·보드 제어
│   ├── configs/                로봇별 보정 (ugrp1, ras1, ras2)
│   └── bench/                  ugrp1 84회 벤치 원자료
├── analysis/
│   ├── HYPERPARAMETERS.md      보고서 부록 A
│   ├── EXPERIMENT_MATRIX.md    보고서 부록 B + 79개 검정 전체 표
│   ├── data_v5/                그림·검정 CSV 15개 (stats_v5_all.csv = 79개 검정 Holm 행렬)
│   ├── run_manifests/          그림·검정에 쓴 156개 2D 실행의 설정과 판별 결과
│   └── scripts/                그림 데이터·그림·표 생성 스크립트
└── docs/                       최종보고서 PDF, 포스터 PDF, 검증 레퍼런스
```

## 재현

필요한 것: Python 3.12. `sim_2d/`는 표준 라이브러리 외에 numpy만 쓴다(INTENT의 `--intent-tokenizer`를 쓸 때만 `tokenizers`). `analysis/`는 numpy, pandas, scipy, matplotlib, `sim_3d_mujoco/`는 MuJoCo 3.16.0, OpenCV, numpy, Pillow가 필요하다.

### 1. 2D, 모델 없이 동작 확인

가짜 모델(`--model fake`)은 정해진 정답 계획을 돌려주므로 API 키 없이 실행 경로 전체를 확인할 수 있다. 결과 폴더는 `sim_2d/` 안에 있어야 한다.

```bash
cd sim_2d
python3 -B run_chen2d.py --env rooms --protocol matched --sizes 1x3 --frameworks CMAS,OWN \
  --horizon 5 --map-set scaled:1 --envs 0-1 --model fake --out runs/smoke
```

### 2. 2D, 보고서 실행 설정

아래 두 명령은 `analysis/run_manifests/*/run.json`, `async.json`, `fault.json`에 기록된 설정으로 다시 짠 것이다. `--model fake`로 바꿔 돌리면 `fault.json`, `async.json`이 기록과 바이트 단위로 같고, `run.json`은 모델 클라이언트 항목만 다르다. 실제 모델로는 다시 돌리지 않았다. NIM 모델은 `~/.config/nvidia/api_key`에서 키를 읽는다.

```bash
cd sim_2d
COMMON="--env rooms --protocol matched --parse lenient --horizon 5 --dropoff event --dropoff-rule off \
  --state-position after --handoff-capacity 1 --plan-note continue --failed-writer idle --cut-answer prefix \
  --temperature 0.6 --retry-temperature 0.7 --max-output-tokens 16384 --history-window 100000"

# 규모 확장: Super 120B, 12대(4x3) CMAS, 16k  (실행 이름 rd1-super-4x3-CMAS)
python3 -B run_chen2d.py $COMMON --sizes 4x3 --frameworks CMAS --map-set scaled:1 \
  --max-planning-rounds 60 --max-env-steps 80 --episode-call-ceiling 1200 --envs 0-11 \
  --model nim/nvidia/nemotron-3.5-super-vl-120b-a12b --out runs/rd1-super-4x3-CMAS

# 중도 단절: Bolt 4B, 3대 비동기, 이동 4회 뒤 중앙 단절, HYBRID τ=120 s  (roi3v2-poffm4-bolt-1x3-HYBRID)
UGRP_ASYNC_EXEC=1 UGRP_ASYNC_STEP_S=3.0 UGRP_FAULT_MODE=planner_offline_moves:4 UGRP_HYBRID_HEARTBEAT_S=120 \
python3 -B fault_3r_launch.py $COMMON --sizes 1x3 --frameworks CMAS --map-set scaled:2 \
  --max-planning-rounds 30 --max-env-steps 40 --episode-call-ceiling 600 --envs 0-11 \
  --model nim/nvidia/nemotron-3.5-bolt-e4b --out runs/roi3v2-poffm4-bolt-1x3-HYBRID
```

HYBRID를 빼고 `UGRP_HYBRID_HEARTBEAT_S`를 주지 않으면 같은 명령이 CMAS 대조군이 되고, `--frameworks OWN`이면 OWN 대조군이 된다.

그림과 검정에 쓴 156개 실행의 `run.json`에 기록된 소스 해시 4,992개는 이 저장소의 `sim_2d/` 파일과 모두 일치한다(`code_version a445aebb191f`). 모델 클라이언트 `brain/llm.py`는 156개 중 151개 실행의 `real_client_sha256`과 같다. 나머지 5개(Nano의 `rd1-nano-4x3-*` 4개와 `rfd2-nano-1x3-CMAS`)는 그보다 앞선 클라이언트 판으로 돌았고, 그 판은 이 저장소에 없다.

### 3. 그림과 통계표

```bash
cd analysis
python3 scripts/make_v5_figs.py                         # data_v5/*.csv → figs_v5/ 그림 5개
python3 scripts/make_v5_holm_table.py holm_table.tex    # stats_v5_all.csv → 79개 검정 LaTeX 표
```

`build_v5_figdata.py`, `tally_new_runs.py`, `make_v4_3d_figs.py`는 원시 실행 기록(`episode.json`, 호출 로그, 3D·실물 이미지)을 읽는다. 원시 기록은 용량 때문에 이 저장소에 넣지 않았고, 경로는 `UGRP_RUNS`, `UGRP_ROOT` 환경변수로 준다.

### 4. 3D MuJoCo

```bash
cd sim_3d_mujoco
python3 -c "import mujoco; m = mujoco.MjModel.from_xml_path('rooms3/scenes/seed-0/scene.xml'); print(m.nu)"   # 30
```

시드 0, 3, 6 장면은 MuJoCo 3.16.0에서 불러와 한 스텝 돌아가는 것을 확인했다(액추에이터 30개 = 3대 × (바퀴 4 + 팔 4 + 손가락 2), equality 제약 0). 넘겨주기와 3-방 이송 전체를 다시 돌리려면 고정된 시뮬레이터 자산 묶음(바닥·벽 텍스처, 약 10 MB)과 ACT 체크포인트(`solo-act-model-gseg-step4000`)가 더 필요한데, 둘 다 용량 때문에 넣지 않았다. 그래서 3D 전체 재실행은 이 저장소만으로는 확인하지 않았다. 자세한 내용은 [`sim_3d_mujoco/README.md`](sim_3d_mujoco/README.md)에 있다.

### 5. 실물 MasterPi

하드웨어 없이 가짜 보드로 Pi 서버 명령 적용·범위 밖 거부를 검증하거나, 초록 아레나 릴레이·`CMAS/OWN` 실험 키트(`real_masterpi/green_room_kit/`)의 단위 테스트와 오프라인 드라이런을 실행할 수 있다. 자세한 절차와 검증 기록은 [`real_masterpi/README.md`](real_masterpi/README.md) 및 [`real_masterpi/green_room_kit/README.md`](real_masterpi/green_room_kit/README.md)에 있다.

## 인용과 라이선스

이 저장소의 코드와 데이터는 MIT 라이선스를 따른다. 예외는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 적었다. `sim_2d/`의 BoxNet1 원본 모듈(`env1-box-arrange.py`, `env1_create.py`, `prompt_env1.py`, `LLM.py`의 원본 부분)은 Chen 외(2024)의 MIT 코드이고, `sim_3d_mujoco/exec/harness/`의 Nav2 AMCL 파생 파일 4개는 LGPL-2.1-or-later를 따른다.

> Y. Chen, J. Arkin, Y. Zhang, N. Roy, C. Fan. "Scalable Multi-Robot Collaboration with Large Language Models: Centralized or Decentralized Systems?" ICRA 2024.

문의: ugrp@postech.ac.kr
