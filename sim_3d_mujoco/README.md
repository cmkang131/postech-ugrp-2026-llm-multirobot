# sim_3d_mujoco: 3D MuJoCo 3-방 장면과 조작 스택

2D 지도를 MuJoCo 장면으로 옮기고, MasterPi 3대가 천장 ArUco 위치 추정, 손목 카메라 접근(`SurveyApproach`), ACT 파지, `ReleaseCodeV1` 놓기로 상자를 넘겨주는 스택의 소스다. 아래 핵심 파일에서 import로 이어지는 파일을 모두 넣었기 때문에 파일 수가 많다(파이썬 416개).

## 핵심 파일

| 파일 | 하는 일 |
|---|---|
| `rooms3/convert.py`, `rooms3/maps.py` | 등록된 2D `1x3` `scaled:1` 보드를 매니페스트와 바이트 대조해 3D 지도로 변환 |
| `rooms3/scene.py`, `rooms3/board.py` | 방 3개(각 2.65×2.70 m), 문 2개(폭 1.10 m), 넘김 자리, 상자, ArUco 표지 배치 |
| `rooms3/steps.py`, `rooms3/runtime.py`, `rooms3/motors.py` | 계획 걸음 실행, 시뮬레이터 자산 선택, 바퀴·팔 구동 |
| `rooms3/camera_rig.py`, `rooms3/check_camera.py` | 천장 카메라 2대 배치와 위치 추정 검사 |
| `rooms3/scenes/seed-{0,3,6}/scene.xml` | 변환된 MJCF 장면. 액추에이터 30개(3대 × 바퀴 4 + 팔 4 + 손가락 2), equality 제약 0 |
| `exec/harness/approach_survey_v1.py` | 색 지정 상자 선택·접근·면 정렬 |
| `exec/harness/seg_frontend_v1.py` | `seg5_v1` 고정 색 분류 전처리(학습 없음) |
| `exec/harness/grasp_act_policy.py` | ACT 파지 정책 실행(`GraspActor`, `ChunkExecutor`) |
| `exec/harness/release_code_v1.py` | 87행 배치 재생표로 놓기 |
| `exec/harness/handover_policy.py`, `exec/sim/handover_scene.py`, `exec/scripts/handover_world.py` | 2-방 넘겨주기 실행기 |
| `handover/` | 넘겨주기 시행 실행·기록·채점 |

모든 3D 기록에는 `STRUCTURAL_ONLY_DYNAMICS_UNCALIBRATED`가 붙는다. 동역학은 실물로 보정하지 않은 구조 모델이다.

## 확인한 것과 하지 않은 것

MuJoCo 3.16.0에서 시드 0, 3, 6 장면을 불러와 한 스텝 돌렸다.

```bash
python3 -c "import mujoco; m = mujoco.MjModel.from_xml_path('rooms3/scenes/seed-0/scene.xml'); print(m.nu, m.neq)"   # 30 0
```

`rooms3.convert`, `rooms3.steps`, `rooms3.runtime`, `rooms3.scene`과 `exec/harness`의 접근·분할·ACT·놓기 모듈은 `PYTHONPATH=.:exec`에서 import된다.

넘겨주기 게이트와 3-방 이송을 처음부터 다시 돌리는 것은 이 저장소만으로는 확인하지 않았다. 두 가지가 빠져 있다.

- `rooms3/runtime.py`가 `HANDOVER_SCENE_ROOT`로 찾는 고정 시뮬레이터 자산 묶음(바닥·벽 텍스처와 마찰 모델 자료, 약 10 MB). `rooms3.motors`, `rooms3.camera_rig`, `scripts.handover_world`는 이 자산이 있어야 import된다.
- ACT 체크포인트 `solo-act-model-gseg-step4000`. 가중치 파일은 저장소에 넣지 않았다.
