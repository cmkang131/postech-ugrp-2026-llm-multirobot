# LLM-based multi-robot coordination: 2D grid, 3D MuJoCo, and Hiwonder MasterPi

2026 POSTECH UGRP Track 1 (project `4.0033844.01`, `2026. 5. 21. ~ 2027. 1. 5.`). In real-world multi-robot fleets where repeated planning calls scale with team size, deploying unconstrained flagship cloud models is infeasible—requiring cost-, latency-, and output-budget-constrained lightweight/open-weight LLMs or budgeted reasoning APIs. This repository provides code, run manifests, statistical tables, centralized/decentralized/local-fallback deterministic BFS baselines, and real-robot kits for multi-robot LLM coordination (`CMAS`, `GROUP`, `OWN`, `HYBRID`) from 2D rooms-doors grids (3–18 robots) to 3D MuJoCo and 3 Hiwonder MasterPi mobile robots (`Real2Sim2Real`). Unlike prior studies that assumed non-reasoning LLMs with ample fault-free output budgets (Chen et al., ICRA 2024: HMAS-2 highest success/scalability, CMAS fewest calls/tokens), dialectic dialogue on industrial arms or abstracted skills (RoCo / SMART-LLM / COHERENT / CoELA), or single-agent reasoning control (Elastic Reasoning, ICLR 2026), we pinpoint how reasoning-model token exhaustion (`finish=length`), mid-task async central-server outages (`poffm4`, `hw2m4`), and onboard wrist-camera-only Sim2Real constraints shift the efficient planning unit under one shared NL–JSON protocol.

---

## LLM 기반 다중 로봇의 자연어 통신을 활용한 자율적 역할 분담 및 협력 이송 검증

| 항목 | 내용 |
|---|---|
| 과제 구분 | 2026 POSTECH UGRP Track 1 |
| 과제번호 | `4.0033844.01` |
| 연구기간 | 2026. 5. 21. ~ 2027. 1. 5. |
| 지도교수 | 한수희 (POSTECH 전자전기공학과) |
| 팀원 | 강창민(팀장), 김준오, 이현승, 공경빈 |
| 최종보고서 | [`docs/UGRP_최종보고서_4.0033844.01.docx`](docs/UGRP_최종보고서_4.0033844.01.docx) (공식 양식 Word, 29쪽) · [`docs/UGRP_최종보고서_4.0033844.01.pdf`](docs/UGRP_최종보고서_4.0033844.01.pdf) (26쪽, 본문 16쪽+참고문헌 1쪽(22편)+부록 A–D, 수식 5개·피겨 19종) |
| 연구 포스터 | [`docs/UGRP_연구포스터_A1_4.0033844.01.pdf`](docs/UGRP_연구포스터_A1_4.0033844.01.pdf) (A1) |
| 발표 슬라이드 | [`docs/UGRP_2026_최종발표_15장.pdf`](docs/UGRP_2026_최종발표_15장.pdf) (15장) |
| AprilTag 마커 | [`docs/apriltag36h11_id0_1_2_80mm_A4.pdf`](docs/apriltag36h11_id0_1_2_80mm_A4.pdf) (80 mm A4 인쇄용) |
| 실물 단독 저장소 | [`cmkang131/UGRP-Sim2Real-MultiRobot-Final`](https://github.com/cmkang131/UGRP-Sim2Real-MultiRobot-Final) (`commit 97648c6`, 실물 Sim2Real·3색 ACT·그린룸 키트·`130/130` 단위 테스트) |
| 검증 레퍼런스 | [`docs/verified_robot_code_tasks.md`](docs/verified_robot_code_tasks.md) |

![전체 시스템 통합 아키텍처](assets/fig_system_master_arch.png)

**그림 1.** 종단간 다중 로봇 협업 시스템 아키텍처. (a) 상위 LLM 협업 계획·비동기 실행 계층(공통 자연어–JSON 규약), (b) 2D–3D–실물 수직 검증 및 학습↔실물↔시뮬레이션(Real2Sim2Real) 폐루프.

![2D 4x3 블록 분할 및 경계 문 아키텍처](assets/fig_block_partition_arch.png)

**그림 2.** 2D `4×3` 격자의 블록 크기 $k\in\{1,2,3,6,12\}$별 분할과 블록 경계 문($E_{\text{cut}}$)·호출 횟수 비교.

![세 층위 실험 설계](assets/fig_task_design_v2.png)

**그림 3.** 동일한 방–문–표지 협력 이송 과제를 2D 격자, 3D MuJoCo, 실물 MasterPi 세 층위에서 검증한 실험 설계.

## 무엇을 했나

현실의 다중 로봇 협업 현장에서는 로봇 수에 비례해 반복 호출이 쌓이므로 무제한 클라우드 플래그십 모델 대신 호출 비용·지연·출력 한도가 묶인 저가형·경량·오픈웨이트 LLM이나 고정 예산 추론형 API를 운용해야 한다. 본 연구는 기존 LLM 다중 로봇 연구의 3대 암묵 전제—(1) 비추론형 LLM·여유 출력·동기 무장애(Chen et al., ICRA 2024), (2) 고가 산업용 암·추상화 스킬(RoCo·SMART-LLM·COHERENT), (3) 단일 에이전트 추론 제어(Elastic Reasoning, ICLR 2026)—가 깨지는 경계를 검증했다.

로봇마다 방이 하나씩 있고, 다른 방의 목표로 가야 하는 상자는 용량 1짜리 문 자리를 거쳐 넘긴다. 하네스가 생성한 자연어 상태와 선행 작성자 계획을 바탕으로 언어 모델이 누가 어느 상자를 언제 문으로 보낼지 JSON으로 쓰고, 시뮬레이터나 하위 제어기가 그 계획을 실행한다. 협업 구조는 호출 한 번에 몇 대의 계획을 쓰느냐(블록 크기 $k$)로 나뉜다. 중앙 구조 `CMAS`는 $k=N$, 블록 구조 `GROUP`은 $1<k<N$, 로봇별 작성 `OWN`은 $k=1$이다. `HYBRID`는 `CMAS`로 돌다가 중앙 응답이 하트비트 $\tau_{\text{hb}}$(`120 s` Bolt, `600 s` Ultra·GLM) 안에 오지 않으면 `OWN`으로 한 번 전환한다.

구조 선택은 출력 한도를 넘을 확률을 제약으로 둔 조정 비용 최소화로 정리했다.

$$
\min_{k}\; \Big\lceil \tfrac{N}{k} \Big\rceil \tau_{\text{lat}} + \lambda_{\text{bnd}} E_{\text{cut}}(k)
\quad \text{s.t.} \quad
\mathbb{P}\big(L_{\text{out}}(k,\rho,H) > L_{\max}\big) \le \epsilon
\iff Q_{1-\epsilon}(k) \le L_{\max}
$$

$L_{\text{out}}$은 작성자 한 명이 호출 한 번에 내는 출력 토큰(추론+답), $\rho$는 로봇당 상자 수, $H$는 한 번에 계획하는 걸음 수, $E_{\text{cut}}(k)$는 블록 경계를 가로지르는 문 자리 수, $Q_{1-\epsilon}(k)$는 단일 호출 출력의 상위 분위수다. $k$가 커지면 호출과 경계 비용은 줄고 출력 길이는 늘어난다. 출력 한도가 넉넉하면 $k=N$이 낫고, 한도가 줄면 제약을 만족하는 가장 큰 $k$로 내려간다(단, 식은 단일 호출 안전 조건이며 에피소드 단위 완주는 `GROUP`의 작성자 격리·2회 재호출·후속 부하 감소로 단일 호출 초과율 0.480에서도 달성됐다). 중앙 응답이 끊길 수 있으면 $k=N$에 `HYBRID` 전환 규칙을 붙인다. 이 식은 결과를 정리하는 기준이며, $\lambda_{\text{bnd}}$와 $\epsilon$을 데이터에 맞춰 추정하지는 않았다.

## 주요 결과

층위를 섞지 않도록 2D, 3D, 실물을 분리해 적었다. 2D 결과는 총 156개 실행 매니페스트(`analysis/run_manifests/`)에 기반하며 기본 조건은 12판 완주율 기준이다. 사전 지정 79개 비교 전체에 Holm 보정을 적용했고(18개 $p<0.05$), 동일 지도 12개를 공유하는 핵심 대조에는 양측 정확 McNemar 검정으로 대응 민감도를 함께 확인했다.

| 층위 | 조건 | 결과 | 통계·근거 |
|---|---|---|---|
| 2D 격자 | Super 120B, 12대, 출력 한도 16k | `CMAS` 3/12(실패 전원 출력 절단), `GROUP`($k=3$) 6–18대 모두 12/12 (`OWN` 대비 호출 **47.3%** 절감) | 보고서 제3장 |
| 2D 격자 | 12대 16k에서 추론만 8k로 제한 (`think8k`, 동일 $1{\times}16\text{k}$·2회 수정 인과 통제) | `CMAS` 3–18대 모두 12/12 회복 | Holm $p=0.0222$, McNemar $p=0.00391$ (9쌍) |
| 2D 격자 | Super 120B(NIM), 12대, 출력 한도 12k | `GROUP`($k=3$) 1/12, `OWN` 12/12 | Holm $p=7.11\times 10^{-4}$, McNemar $p=0.000977$ (11쌍) |
| 2D 격자 | 3대 비동기, 이동 4회 뒤 중앙 단절 (`poffm4`, $\tau_{\text{hb}}=120\text{ s}$ Bolt · $600\text{ s}$ Ultra·GLM) | `CMAS` 0/12, `HYBRID` 3모델 모두 12/12(실제 단절 복구 Bolt·Ultra 12/12, GLM 11/11), `OWN` 11–12/12 | Holm $p=5.77\times 10^{-5}$, McNemar $p=0.000488$ (12쌍) |
| 2D 격자 | 3대 비동기, 담당 로봇 영구 물리 고장 (`hw2m4`, Bolt 4B) | `CMAS`·`OWN`·`HYBRID` **3구조 모두 0/12** (통신 구조 전환만으로 해결 불가, 동적 구역 재할당 필요) | 보고서 제3·5장 (`stats_v5_all.csv`) |
| 2D 격자 | 결정론적 규칙/BFS 기준선 (`envs-rooms/r1` 3–18대, `r2/1x3` `poffm4`) | 정적 중앙·분산 BFS 전 규모 `12/12` (`0.42–7.14 ms`, 0토큰); `poffm4` 무폴백 중앙 BFS `0/12` 대 **분산·국소 폴백 BFS `12/12` (`0.75–0.82 ms`, 0토큰)** | `analysis/scripts/rule_bfs_and_token_audit.py`, 표 A.4 |
| 3D MuJoCo | 실시간 LLM 협업 예비 실험 (`f96x8`, Super 120B, `seed=3`, 구조당 $n=2$) | 6판 중 5판 완주(`CMAS` 1/2, `OWN` 2/2, `INTENT` 2/2); 완주한 `CMAS` 1판($n=1$ 단일 완주 실행 관찰, 동일 완주 비교 아님)은 `OWN` 대비 호출 약 77.8% 감소(2회 vs 9회) | 보고서 제4장 표 C.3 |
| 3D MuJoCo | 넓은 시작점 40개, ACT 앞 손목 RGB 사전 정렬 (`P5`) | 들기 38/40† (기본 ACT 2/40 → `P5` 38/40, Wilson 95% CI 83.5–98.6%) | 보고서 제4장 표 C.2 |
| 3D MuJoCo (1:1 트윈) | 3색 단일 블록 `CMAS` vs `OWN` 실시간 NIM·ACT (`none`, `drop_r2`, `order_change`) | **`10/10`** 완주(동등 100% 완주 `none` $n=3$에서 `CMAS` 호출 **-74.1%**·프롬프트 토큰 **-76.2%**), 실시간 3D **`order_change` `2/2`**(토큰 **-68.7%**) | 보고서 §4.4·그림 4.9(b)·표 C.5 (`commit 97648c6`) |
| 3D MuJoCo (1:1 트윈) | 2대 랜덤 시드 10종 물리 스트레스 (`Upgrades A/B/C` + 힐클라임 패치) | **1차 주 결과 `7/10` (70.0%, 1차 파지 17/20, 무접촉 9/10, 중앙 오차 6.28 cm)** · 패치 후 실패 시드(`5,6,7`)+대조(`1`) **사후 회귀 확인 `4/4` (파지 8/8, 접촉력 `0.0 N`, 5.46 cm; 주 결과와 분리 보고)** | 보고서 §4.4·그림 4.8·표 C.5 |
| 3D MuJoCo (1:1 트윈) | 3블록 순환 치환 `(G,B,R)→(R,G,B)` `v5_fair` 18회 교차 실험 (`none`, `drop_r2_persistent`) | **`54/54` 벽 접촉력 `0.0 N`**·방 침범 `0/54`; 평시(`none`) `OWN` `3/3 (100%)` vs `CMAS` `1/3 (Box% 77.8%)`·`HYBRID` `1/3 (Box% 55.6%)`(완주율 비동등으로 평시 토큰 미비교); 지속 단절(`drop_r2_persistent`) **`CMAS` `0/3` vs `OWN`·`HYBRID` `3/3 (100%)`**(`HYBRID` R1 폴백 `3/3`, `637.1 s`, 동등 완주 토큰 유사) | 보고서 §4.4·그림 4.9(a)·표 5.1·표 C.5 |
| 실물 MasterPi | 녹색 벽면 실험장 온보드 손목 카메라 단독 (12/30–1/1, Zero-Shot 3색 ACT `step8000`) | **3대 개별 AprilTag 배치**(`ugrp1`→ID 0, `ras1`→ID 1, `ras2`→ID 2), **2대 릴레이 풀 사이클**(`ras2`→`ras1` 94.7 s→`ID 1` 89.1 s), **Zero-Shot 3색×3대 Real ACT `step8000`**(`ras2` 빨강 `1.58/0.50 px`, `ugrp1` 초록 `1.50 px`, `ras1` 파랑 `1.41 px`), **18번째 시도(Take 18) 2대 파랑 REAL ACT 릴레이**(`ugrp1`→문 `0\|1`→`ras2` 1차 파지 `11,434 px`·`shift_px=1.80 px`→`ID 1`, 문틀 패치 후 중간 1회 재개) | 보고서 §4.4·그림 4.10·표 C.4·표 C.5 |
| 실물·트윈 통합 키트 | `run_real_comm_exp.py` (`CMAS/OWN`, `--check-nim` 비추론 단문 점검 `0.255 s`) | 단위 테스트 **`130/130`**(핵심 스킬·통신·장애·트윈 97건 + 3색 ACT 33건, `UGRP-Sim2Real-MultiRobot-Final` `commit 97648c6`; 본 저장소 스냅샷 `44/44`), `CMAS/OWN` 드라이런 **`12/12`** 통과(전체 3D 추론 계획 지연 `10.8–23.2 s`와 구분) | `real_masterpi/green_room_kit/`, `commit 97648c6` |

> **검증 범위 명시:** 위 표의 실물 수치는 구역 고정 순차 릴레이의 개별 기체 배치, 2대 문 앞 릴레이, Zero-Shot 3색×3대 Real ACT `step8000` 파지, 18번째 시도(Take 18) 2대 파랑 REAL ACT 릴레이(문틀 진동 패치 적용을 위한 중간 1회 재개 포함), 오프라인·드라이런 통신 키트 검증을 구분해 적었다. 1:1 초록 3방 트윈 역검증(`10/10` 3색+`order_change` `2/2`, 10시드 1차 `7/10` 및 사후 회귀 `4/4` `0.0 N`, `v5_fair` 18회 `54/54 0.0 N` 교차 실험)과 실물 결과를 보고서 §4.4(그림 4.8–4.10) 및 부록 C 표 C.5에 반영했으며, 2–3대 실물 동시 실시간 NIM+ACT 무중단 원테이크는 아직 수행하지 않은 범위로 구분해 두었다(10개 세부 과업 동일 가중치 기준 달성도 95%, 과업 10 부분 완료 50%).

† 선행 팀 원고·요약 기록에서 인용한 수치로, 원 실행 로그를 재집계하지 않고 표기했다. 코드·실행 기록으로 직접 확인된 수치와 원고 인용 수치의 구분은 [`docs/verified_robot_code_tasks.md`](docs/verified_robot_code_tasks.md)에 정리해 두었다.

![실물 MasterPi 2대 녹색 실험장 릴레이](assets/fig_real_green_relay.png)

**그림 4.** 녹색 벽면 실물 실험장에서 온보드 손목 카메라만으로 수행한 `ras1`·`ras2` 2대 방 간 릴레이(12월 30일).

전체 79개 통계 검정 행렬과 대조별 $p$값은 [`analysis/EXPERIMENT_MATRIX.md`](analysis/EXPERIMENT_MATRIX.md) 및 [`analysis/data_v5/stats_v5_all.csv`](analysis/data_v5/stats_v5_all.csv)에, 세부 하이퍼파라미터는 [`analysis/HYPERPARAMETERS.md`](analysis/HYPERPARAMETERS.md)에 있다.

## 저장소 구성

```text
.
├── README.md
├── LICENSE                     MIT (예외는 THIRD_PARTY_NOTICES.md)
├── THIRD_PARTY_NOTICES.md      Chen 외 BoxNet(MIT), Nav2 AMCL 파생 파일 4개(LGPL-2.1+) 등
├── licenses/                   LGPL-2.1 전문
├── assets/                     보고서·포스터 최종 19개 순수 학술 그림 및 PNG 미리보기 (PDF, PNG)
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
│   ├── exec/harness/           SurveyApproach, seg5_v1, grasp_act_contract.py, ACT 파지, ReleaseCodeV1
│   ├── exec/sim/, exec/scripts/  MasterPi 모델, 넘겨주기 장면·월드
│   └── handover/               넘겨주기 시행 기록·채점
├── real_masterpi/              실물 Hiwonder MasterPi 코드와 보정·벤치 기록
│   ├── real_robot/             노트북–Pi TCP 서버, 실행기, STM32 I2C 보드, 카메라 리맵
│   ├── green_room_kit/         초록 아레나 자율 스킬(green_room_skill.py), CMAS/OWN 실물 키트(run_real_comm_exp.py), 단위 테스트
│   ├── scripts/, solo_pipeline/  Pi 쪽 진입점과 명령 계약·보드 제어
│   ├── configs/                로봇별 보정 (ugrp1, ras1, ras2)
│   └── bench/                  ugrp1 84회 벤치 원자료
├── analysis/
│   ├── HYPERPARAMETERS.md      실험 설정 및 하이퍼파라미터 보충표
│   ├── EXPERIMENT_MATRIX.md    전체 실험 매트릭스 및 79개 Holm 검정 전체 표
│   ├── data_v5/                그림·검정 CSV 15개 (stats_v5_all.csv = 79개 검정 Holm 행렬)
│   ├── run_manifests/          그림·검정에 쓴 156개 2D 실행의 설정과 판별 결과
│   └── scripts/                그림 데이터·그림·표 생성 스크립트
└── docs/                       최종보고서 공식 양식 Word(.docx, 29쪽) · PDF(26쪽, 본문 16쪽+참고문헌 1쪽(22편)+부록 A–D) · LaTeX, A1 포스터 PDF, 발표 슬라이드 PDF(15장), AprilTag A4 PDF, 검증 레퍼런스
```

## 재현

필요한 환경: Python 3.10+ (개발·검증은 Python 3.12). `sim_2d/`는 표준 라이브러리 외에 `numpy`만 쓴다(`INTENT`의 `--intent-tokenizer`를 쓸 때만 `tokenizers`). `analysis/`는 `numpy`, `pandas`, `scipy`, `matplotlib`, `sim_3d_mujoco/`는 MuJoCo 3.16.0, OpenCV, `numpy`, `Pillow`가 필요하다.

### 1. 2D, 모델 없이 동작 확인

가짜 모델(`--model fake`)은 정해진 정답 계획을 돌려주므로 API 키 없이 실행 경로 전체를 확인할 수 있다. 결과 폴더는 `sim_2d/` 안에 있어야 한다.

```bash
cd sim_2d
python3 -B run_chen2d.py --env rooms --protocol matched --sizes 1x3 --frameworks CMAS,OWN \
  --horizon 5 --map-set scaled:1 --envs 0-1 --model fake --out runs/smoke
```

### 2. 2D, 보고서 실행 설정

아래 두 명령은 `analysis/run_manifests/*/run.json`, `async.json`, `fault.json`에 기록된 설정을 그대로 옮긴 것이다. `--model fake`로 바꿔 돌리면 `fault.json`, `async.json`이 기록과 바이트 단위로 같고, `run.json`은 모델 클라이언트 항목만 다르다. NIM 모델은 `~/.config/nvidia/api_key`에서 키를 읽는다.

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

`UGRP_HYBRID_HEARTBEAT_S`를 주지 않으면 같은 명령이 `CMAS` 대조군이 되고, `--frameworks OWN`이면 `OWN` 대조군이 된다(하트비트 임계값 $\tau_{\text{hb}}$는 Bolt 4B `120 s`, Ultra 550B·GLM-5.3-Flash `600 s`).

그림과 검정에 쓴 156개 실행의 `run.json`에 기록된 소스 해시 4,992개는 이 저장소의 `sim_2d/` 파일과 모두 일치한다(`code_version a445aebb191f`). 모델 클라이언트 `brain/llm.py`는 156개 중 151개 실행의 `real_client_sha256`과 같다(나머지 Nano 5개 실행은 직전 클라이언트 판으로 수행).

### 3. 그림과 통계표

```bash
cd analysis
python3 scripts/make_v5_figs.py                         # data_v5/*.csv → figs_v5/ 그림 5개
python3 scripts/make_v5_holm_table.py holm_table.tex    # stats_v5_all.csv → 79개 검정 LaTeX 표
```

`build_v5_figdata.py`, `tally_new_runs.py`, `make_v4_3d_figs.py`는 원시 실행 기록(`episode.json`, 호출 로그, 3D·실물 이미지)을 읽는다. 원시 로그는 용량 때문에 저장소에 넣지 않았으며, 경로는 `UGRP_RUNS`, `UGRP_ROOT` 환경변수로 지정한다.

### 4. 3D MuJoCo

```bash
cd sim_3d_mujoco
python3 -c "import mujoco; m = mujoco.MjModel.from_xml_path('rooms3/scenes/seed-0/scene.xml'); print(m.nu)"   # 30
```

시드 0, 3, 6 장면은 MuJoCo 3.16.0에서 불러와 한 스텝 구동됨을 확인했다(액추에이터 30개 = 3대 × (바퀴 4 + 팔 4 + 손가락 2), equality 제약 0). 넘겨주기와 3-방 이송 전체를 처음부터 다시 돌리려면 별도 시뮬레이터 텍스처 자산 묶음(약 10 MB)과 ACT 가중치 체크포인트(`solo-act-model-gseg-step4000`)가 필요하며, 용량상 이 저장소에는 포함하지 않았다. 자세한 내용은 [`sim_3d_mujoco/README.md`](sim_3d_mujoco/README.md)에 있다.

### 5. 실물 MasterPi

하드웨어 없이 가짜 보드로 Pi 서버 명령 적용·범위 밖 거부를 검증하거나, 초록 아레나 릴레이·`CMAS/OWN` 실험 키트(`real_masterpi/green_room_kit/`)의 단위 테스트(본 저장소 스냅샷 44/44; 최신 실물·트윈 통합 키트 [`UGRP-Sim2Real-MultiRobot-Final`](https://github.com/cmkang131/UGRP-Sim2Real-MultiRobot-Final) `commit 97648c6` 기준 **130/130**)와 오프라인 드라이런을 실행할 수 있다. 자세한 절차와 검증 기록은 [`real_masterpi/README.md`](real_masterpi/README.md) 및 [`real_masterpi/green_room_kit/README.md`](real_masterpi/green_room_kit/README.md)에 있다.

## 인용과 라이선스

이 저장소의 코드와 데이터는 MIT 라이선스를 따른다. 예외는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 적었다. `sim_2d/`의 BoxNet1 원본 모듈(`env1-box-arrange.py`, `env1_create.py`, `prompt_env1.py`, `LLM.py`의 원본 부분)은 Chen 외(2024)의 MIT 코드이고, `sim_3d_mujoco/exec/harness/`의 Nav2 AMCL 파생 파일 4개는 LGPL-2.1-or-later를 따른다.

> Y. Chen, J. Arkin, Y. Zhang, N. Roy, C. Fan. "Scalable Multi-Robot Collaboration with Large Language Models: Centralized or Decentralized Systems?" ICRA 2024.

문의 및 재현 이슈: [GitHub Issues](https://github.com/cmkang131/postech-ugrp-2026-llm-multirobot/issues) (POSTECH UGRP `4.0033844.01` 연구팀 · 팀장 강창민 외)
