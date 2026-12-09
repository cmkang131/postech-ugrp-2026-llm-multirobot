# sim_2d: 2D rooms-doors 격자와 LLM 협업 실행기

Chen 외(ICRA 2024)의 BoxNet1 원본 모듈을 바이트 그대로 불러온 뒤, 방–문 규칙과 `matched` 프로토콜, 협업 구조(CMAS, GROUP, OWN, HYBRID, HMAS-2, DMAS, INTENT)를 덧붙인 코드다. 보고서 2D 결과는 모두 이 폴더의 코드로 돌렸다. 그림과 검정에 쓴 156개 실행의 `run.json`에 기록된 소스 해시 4,992개가 이 폴더의 파일과 모두 같다. 모델 클라이언트 `brain/llm.py`는 156개 중 151개 실행과 같고, Nano 실행 5개는 그보다 앞선 클라이언트 판으로 돌았다.

## 주요 파일

| 파일 | 하는 일 |
|---|---|
| `run_chen2d.py` | 기본 진입점. `--env rooms --protocol matched`로 방–문 과제를 동기 라운드로 돌린다 |
| `async_launch.py` | 프로토콜 파일을 건드리지 않고 라운드 루프를 이산사건 시계로 바꿔 끼운다. `UGRP_HYBRID_HEARTBEAT_S`를 주면 HYBRID가 켜진다 |
| `fault_3r_launch.py` | 이동 횟수 기준 결함 주입. `UGRP_FAULT_MODE=planner_offline_moves:4`(poffm4), `robot_link_moves:...`(link1m), `robot_hw_moves:...`(hw2m4) |
| `mix_launch.py`, `role_models.py`, `or_route.py` | 리더/멤버 역할별 모델 배정, OpenRouter 경로 |
| `matched_protocol.py` | 모든 구조에 공통인 지시문·보드 분할·이력. 작성자당 수리 2회, 정체 판정 3라운드 |
| `plan_parse.py` | JSON 응답 파서. 잘린 응답 처리(`--cut-answer`) 포함 |
| `horizon.py`, `episode.py` | H걸음 계획과 동기 라운드 실행 |
| `rooms_doors.py`, `rooms_doors_planning.py` | 문 자리 용량, 문 충돌 규칙, 오라클 계획 |
| `map_sets.py`, `rooms_far.py`, `far_launch.py` | `scaled:R`, `far<R>` 지도 묶음 |
| `sensitivity_launch.py`, `intent_launch.py`, `dmas_launch.py`, `obs_launch.py`, `think_launch.py`, `cap_launch.py` | 민감도, INTENT, DMAS, 관측 범위, 생각 예산, 출력 한도 변형 |
| `brain/llm.py` | 모델 호출 클라이언트 |
| `bigger_n_checks/check_planner.py` | INTENT 실행이 불러 쓰는 계획 검사기 |
| `envs/`, `envs-scaled/`, `envs-rooms/` | 등록된 지도. manifest의 sha256으로 고정 |
| `env1-box-arrange.py`, `env1_create.py`, `prompt_env1.py` | Chen 외 원본 BoxNet1 모듈 (`LICENSE-Chen2024-BoxNet`) |

## 실행

Python 3.12와 numpy가 필요하다. `intent_launch.py`의 `--intent-tokenizer`를 쓸 때만 `tokenizers`가 더 필요하다. 결과 폴더(`--out`)는 이 폴더 안이어야 한다.

```bash
# 모델 없이 동작 확인
python3 -B run_chen2d.py --env rooms --protocol matched --sizes 1x3 --frameworks CMAS,OWN \
  --horizon 5 --map-set scaled:1 --envs 0-1 --model fake --out runs/smoke
```

보고서 실행 설정은 저장소 최상위 `README.md`의 재현 절에 있다. 실제 모델을 부르면 키는 파일에서 읽는다. NIM은 `~/.config/nvidia/api_key`, OpenRouter는 `~/.config/openrouter/api_key`이며 키를 출력하거나 기록하지 않는다.
