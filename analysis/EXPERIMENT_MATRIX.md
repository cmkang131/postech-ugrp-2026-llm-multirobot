# 부록 B. 전체 실험 매트릭스와 확증 대조

이 문서는 2026 POSTECH UGRP 4.0033844.01 최종보고서의 부록 B 내용이며, 보고서를 13쪽으로 줄이면서 여기로 옮겼다.

표 B.1. 실험 매트릭스 요약(2D는 시드당 1판, 목표 12판).

| 실험군 | 변수 | 고정 조건 | 실행 이름 |
|---|---|---|---|
| 규모 확장 | $N=3$–18, CMAS/GROUP/OWN | Super 120B, 16k, `scaled:1` | `rd1`, `rdx`, `sw16`, `big16-super-*` |
| 생각·지평 통제 | `think8k`, $H{=}1$, 블록 격리 | 12대, 16k | `swtb8k*`, `rlh1*`, `ctn-*` |
| 출력 예산 | 8k, 12k, 16k, 20k, 24k, 32k | 12대, NIM / OR 분리 | `rdo8`, `rdo24`, `rd1o32`, `bd12k-*`, `bd20k-*` |
| 블록 크기 | $k=1,2,3,6,12$ | 12대, 16k | `rdg{2,2b,6,6b}-*` |
| 고밀도 | CMAS/GROUP/OWN, `-dp` | 12대, 상자 24개 | `h12*` |
| 3대 비동기·결함 | `none`, `link1m`, `poffm4`, `hw2m4` | `scaled:2`, `step_s`=3.0 | `roi3-*`, `roi3v2-*` |
| 소형 모델 | 4B 이하, 30B-A3B, Laguna | 3대 `scaled:2` / `far2` | `sm1x3-*`, `rfd2-*`, `r3-bolt-*` |
| 추가 실행 | Muse Ember 1.1, 15대 20k, Ultra 12k | 제4.7절 | `me11-*`, `bd20k-super-5x3-*` |
| 3D 파일럿 | leader / per_robot / mission | Super 120B, `seed=3` | `f96x8` |
| ACT 넓은 시작점 | ACT, `P0`, `P5`, 이득 변화 | 40개 시작점 | `sim2real-work` |
| 실물 벤치 | 방향, 속도, 펄스 | `ugrp1`, 84회 | `T03-ugrp1` |

표 B.2. 전체 Holm 보정($m{=}79$)을 통과한 18개 대조. A, B는 성공 수(Fisher) 또는 중앙값(MWU)이다.

| 묶음 | 대조 | A | B | 전체 Holm $p$ |
|---|---|---|---|---|
| 출력 예산 | NIM GROUP 12k 대 16k | 1/12 | 12/12 | $7.1\times 10^{-4}$ |
| | NIM CMAS 24k 대 16k | 12/12 | 3/12 | 0.022 |
| | NIM CMAS 32k 대 16k (고유 42) | 42/42 | 11/42 | $7.2\times 10^{-12}$ |
| | NIM OWN 대 GROUP 12k | 12/12 | 1/12 | $7.1\times 10^{-4}$ |
| 통제 | CMAS `think8k` 대 기본 | 12/12 | 3/12 | 0.022 |
| 블록 크기 | $k{=}1$, $2$, $3$ 각각 대 $k{=}12$ (3개) | 12/12 | 3/12 | 0.022 |
| | 호출 $k{=}1$ 대 $k{=}2$ (MWU) | 118.5 | 70 | 0.0052 |
| | 호출 $k{=}6$ 대 $k{=}12$ (MWU) | 31 | 12.5 | 0.0125 |
| 고밀도 `h12` | CMAS 대 OWN / CMAS 대 OWN-dp (2개) | 0/12 | 11/12 | $7.1\times 10^{-4}$ |
| 3대 중도 단절 | Bolt CMAS 대 OWN | 0/12 | 11/12 | $7.1\times 10^{-4}$ |
| | Bolt CMAS 대 HYBRID | 0/12 | 12/12 | $5.8\times 10^{-5}$ |
| | Ultra / GLM CMAS 대 OWN (2개) | 0/12 | 12/12 | $5.8\times 10^{-5}$ |
| | Bolt DR CMAS 대 HYBRID / OWN (MWU, 2개) | 0.33 | 1 | $7.0\times 10^{-4}$ / 0.0010 |

표 B.3. 2D 격자 시뮬레이션에서 평가한 모델 13종(추가 실행의 Muse Ember 1.1 제외).

| 분류 | 모델 | 파라미터 | 제공 경로 |
|---|---|---|---|
| 초대형 추론 | Nemotron-3 Ultra | 550B (A55B) | NVIDIA NIM |
| 대형 추론 | Nemotron-3.5 Super VL | 120B (A12B) | NIM / OpenRouter 무료 |
| 중형 | Gemma-4 31B / 26B-A4B | 31B / 26B (A4B) | Google AI Studio |
| 중형 | GLM-5.3-Flash | 비공개 | NVIDIA NIM |
| 중소형 MoE 추론 | Nemotron-3 Nano / Lightning | 30B (A3B) | NVIDIA NIM |
| 소형 엣지 추론 | Nemotron-3.5 Bolt E4B | 4B | NVIDIA NIM |
| 비공개 | Poolside Laguna-XS-2.1 | 비공개 | NVIDIA NIM |
| 소형 비추론 | Gemma-3 4B / Ministral 3B / Llama-3.2 3B | 3–4B | OpenRouter 유료 |
| 초소형 추론 | Liquid LFM-3 1.7B | 1.7B | OpenRouter 무료 |

**재현 경로.** 2D 원시 로그 전체는 용량 때문에 저장소에 넣지 않았다. 그림과 검정에 쓴 156개 실행의 설정과 판별 결과(`run.json`, `async.json`, `fault.json`, `sensitivity.json`, `episodes.csv`)는 `analysis/run_manifests/`에 있다. 그림 4.1–4.5는 `analysis/scripts/build_v5_figdata.py`와 `make_v5_figs.py`, 그림 5.1–5.2는 `make_v4_3d_figs.py`, 그림 2.1–3.1은 `make_arch_svg.py`가 SVG로 그린 뒤 Inkscape로 PDF로 바꾼다. 제4.7절 표는 `analysis/scripts/tally_new_runs.py`가 원시 `episode.json`을 읽어 만든 `analysis/data_v5/new_runs_tally.csv`에서 옮겼다. 3D 코드는 `sim_3d_mujoco/`, 실물 코드와 벤치 기록은 `real_masterpi/`에 있다. (이 문단만 원래 부록의 작업 폴더 경로를 이 저장소의 경로로 바꿨다.)

## 전체 79개 검정 (stats_v5_all.csv)

`stats_v5_all.csv`의 79개 행 전체를 스크립트로 옮긴 표이다. 열 `raw p`, `Holm(family) p`, `Holm(global, m=79) p`는 CSV의 `raw_p`, `holm_family_p`, `holm_global_p` 값을 그대로 옮겼다. 마지막 열은 `holm_global_p < 0.05`이면 `예`이다.

CSV에서 계산한 `holm_global_p < 0.05` 행 수는 18개(전체 79개 중)이다. 보고서 표 B.2가 말하는 18개와 같다.

| family | contrast | test | a | b | raw p | Holm(family) p | Holm(global, m=79) p | holm_global_p<0.05 |
|---|---|---|---|---|---|---|---|---|
| F_PHASE | N12 NIM GROUP 12k vs 16k (0-11) | Fisher | 1/12 | 12/12 | 9.61483e-06 | 6.730381e-05 | 0.0007114974 | 예 |
| F_PHASE | N12 NIM CMAS 24k vs 16k (0-11) | Fisher | 12/12 | 3/12 | 0.000336519 | 0.001682595 | 0.02221026 | 예 |
| F_PHASE | N12 NIM CMAS 32k vs 16k (unique 42) | Fisher | 42/42 | 11/42 | 9.080145e-14 | 7.264116e-13 | 7.173315e-12 | 예 |
| F_PHASE | N12 OR 20k CMAS vs NIM 16k CMAS (0-11) | Fisher | 9/12 | 3/12 | 0.0391257 | 0.07585139 | 1.0 |  |
| F_PHASE | N12 PROVIDER DRIFT: OR 12k GROUP vs NIM 12k GROUP | Fisher | 4/7 | 1/12 | 0.0379257 | 0.07585139 | 1.0 |  |
| F_PHASE | N12 NIM CMAS 20k vs 16k (0-11) | Fisher | 10/12 | 3/12 | 0.01227814 | 0.04911255 | 0.6139069 |  |
| F_PHASE | N12 NIM OWN vs GROUP 12k (0-11) | Fisher | 12/12 | 1/12 | 9.61483e-06 | 6.730381e-05 | 0.0007114974 | 예 |
| F_PHASE | N3 far2 Super 12k CMAS vs OWN | Fisher | 6/12 | 12/12 | 0.01372998 | 0.04911255 | 0.6727689 |  |
| F_CTRL | N12 16k Super CMAS think8k vs default | Fisher | 12/12 | 3/12 | 0.000336519 | 0.001009557 | 0.02221026 | 예 |
| F_CTRL | N12 16k Super H=1 CMAS vs OWN | Fisher | 12/12 | 4/12 | 0.001346076 | 0.002692152 | 0.08199232 |  |
| F_CTRL | N12 16k Super contain natural local-idle vs all-idle | Fisher | 12/12 | 6/12 | 0.01372998 | 0.01372998 | 0.6727689 |  |
| F_KSWEEP | Super 12-robot k=1 (OWN) vs k=2 (GROUP) | Fisher | 12/12 | 12/12 | 1.0 | 1.0 | 1.0 |  |
| F_KSWEEP | Super 12-robot k=1 (OWN) vs k=3 (GROUP) | Fisher | 12/12 | 12/12 | 1.0 | 1.0 | 1.0 |  |
| F_KSWEEP | Super 12-robot k=1 (OWN) vs k=6 (GROUP) | Fisher | 12/12 | 9/12 | 0.2173913 | 1.0 | 1.0 |  |
| F_KSWEEP | Super 12-robot k=1 (OWN) vs k=12 (CMAS) | Fisher | 12/12 | 3/12 | 0.000336519 | 0.00336519 | 0.02221026 | 예 |
| F_KSWEEP | Super 12-robot k=2 (GROUP) vs k=3 (GROUP) | Fisher | 12/12 | 12/12 | 1.0 | 1.0 | 1.0 |  |
| F_KSWEEP | Super 12-robot k=2 (GROUP) vs k=6 (GROUP) | Fisher | 12/12 | 9/12 | 0.2173913 | 1.0 | 1.0 |  |
| F_KSWEEP | Super 12-robot k=2 (GROUP) vs k=12 (CMAS) | Fisher | 12/12 | 3/12 | 0.000336519 | 0.00336519 | 0.02221026 | 예 |
| F_KSWEEP | Super 12-robot k=3 (GROUP) vs k=6 (GROUP) | Fisher | 12/12 | 9/12 | 0.2173913 | 1.0 | 1.0 |  |
| F_KSWEEP | Super 12-robot k=3 (GROUP) vs k=12 (CMAS) | Fisher | 12/12 | 3/12 | 0.000336519 | 0.00336519 | 0.02221026 | 예 |
| F_KSWEEP | Super 12-robot k=6 (GROUP) vs k=12 (CMAS) | Fisher | 9/12 | 3/12 | 0.0391257 | 0.2738799 | 1.0 |  |
| F_KSWEEP_CALLS | Calls k=1 (OWN) vs k=2 (GROUP) | MWU | med=118.50(n=12) | med=70.00(n=12) | 7.630788e-05 | 0.0003052315 | 0.005188936 | 예 |
| F_KSWEEP_CALLS | Calls k=2 (GROUP) vs k=3 (GROUP) | MWU | med=70.00(n=12) | med=62.50(n=12) | 0.6440231 | 0.6440231 | 1.0 |  |
| F_KSWEEP_CALLS | Calls k=3 (GROUP) vs k=6 (GROUP) | MWU | med=62.50(n=12) | med=31.00(n=12) | 0.001344136 | 0.002688273 | 0.08199232 |  |
| F_KSWEEP_CALLS | Calls k=6 (GROUP) vs k=12 (CMAS) | MWU | med=31.00(n=12) | med=12.50(n=12) | 0.0001868874 | 0.0005606621 | 0.01252145 | 예 |
| F_H12 | Bolt h12 CMAS vs GROUP | Fisher | 0/12 | 8/12 | 0.001346076 | 0.01076861 | 0.08199232 |  |
| F_H12 | Bolt h12 CMAS vs OWN | Fisher | 0/12 | 11/12 | 9.61483e-06 | 9.61483e-05 | 0.0007114974 | 예 |
| F_H12 | Bolt h12 CMAS vs GROUP-dp | Fisher | 0/12 | 5/12 | 0.03726708 | 0.1903352 | 1.0 |  |
| F_H12 | Bolt h12 CMAS vs OWN-dp | Fisher | 0/12 | 11/12 | 9.61483e-06 | 9.61483e-05 | 0.0007114974 | 예 |
| F_H12 | Bolt h12 GROUP vs OWN | Fisher | 8/12 | 11/12 | 0.3167702 | 1.0 | 1.0 |  |
| F_H12 | Bolt h12 GROUP vs GROUP-dp | Fisher | 8/12 | 5/12 | 0.4136492 | 1.0 | 1.0 |  |
| F_H12 | Bolt h12 GROUP vs OWN-dp | Fisher | 8/12 | 11/12 | 0.3167702 | 1.0 | 1.0 |  |
| F_H12 | Bolt h12 OWN vs GROUP-dp | Fisher | 11/12 | 5/12 | 0.02719074 | 0.1903352 | 1.0 |  |
| F_H12 | Bolt h12 OWN vs OWN-dp | Fisher | 11/12 | 11/12 | 1.0 | 1.0 | 1.0 |  |
| F_H12 | Bolt h12 GROUP-dp vs OWN-dp | Fisher | 5/12 | 11/12 | 0.02719074 | 0.1903352 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 none CMAS vs OWN | Fisher | 11/12 | 12/12 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 none CMAS vs HYBRID | Fisher | 11/12 | 10/12 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 none OWN vs HYBRID | Fisher | 12/12 | 10/12 | 0.4782609 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 link1m CMAS vs OWN | Fisher | 10/12 | 12/12 | 0.4782609 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 link1m CMAS vs HYBRID | Fisher | 10/12 | 12/12 | 0.4782609 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 link1m OWN vs HYBRID | Fisher | 12/12 | 12/12 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 poffm4 CMAS vs OWN | Fisher | 0/12 | 11/12 | 9.61483e-06 | 0.0001057631 | 0.0007114974 | 예 |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 poffm4 CMAS vs HYBRID | Fisher | 0/12 | 12/12 | 7.396023e-07 | 1.035443e-05 | 5.768898e-05 | 예 |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 poffm4 OWN vs HYBRID | Fisher | 11/12 | 12/12 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 hw2m4 CMAS vs OWN | Fisher | 0/12 | 0/12 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 hw2m4 CMAS vs HYBRID | Fisher | 0/12 | 0/12 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Bolt 4B roi3v2 hw2m4 OWN vs HYBRID | Fisher | 0/12 | 0/12 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3V2_SUCC | Ultra 550B roi3v2 poffm4 CMAS vs OWN | Fisher | 0/12 | 12/12 | 7.396023e-07 | 1.035443e-05 | 5.768898e-05 | 예 |
| F_ROI3V2_SUCC | GLM-5.3-Flash roi3v2 poffm4 CMAS vs OWN | Fisher | 0/12 | 12/12 | 7.396023e-07 | 1.035443e-05 | 5.768898e-05 | 예 |
| F_ROI3V2_DR | Bolt 4B roi3v2 poffm4 DR CMAS vs HYBRID | MWU | med=0.33(n=12) | med=1.00(n=12) | 9.367593e-06 | 1.873519e-05 | 0.0007025694 | 예 |
| F_ROI3V2_DR | Bolt 4B roi3v2 poffm4 DR CMAS vs OWN | MWU | med=0.33(n=12) | med=1.00(n=12) | 1.488749e-05 | 1.873519e-05 | 0.001027237 | 예 |
| F_ROI3_SUCC_V1 | Bolt 4B none CMAS vs OWN | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Bolt 4B none CMAS vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Bolt 4B none OWN vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Bolt 4B poff:15s CMAS vs OWN | Fisher | 0/6 | 6/6 | 0.002164502 | 0.04545455 | 0.1255411 |  |
| F_ROI3_SUCC_V1 | Bolt 4B poff:15s CMAS vs HYB(120) | Fisher | 0/6 | 6/6 | 0.002164502 | 0.04545455 | 0.1255411 |  |
| F_ROI3_SUCC_V1 | Bolt 4B poff:15s OWN vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Bolt 4B hw2:15s CMAS vs OWN | Fisher | 0/6 | 0/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Bolt 4B hw2:15s CMAS vs HYB(120) | Fisher | 0/6 | 0/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Bolt 4B hw2:15s OWN vs HYB(120) | Fisher | 0/6 | 0/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Ultra 550B none CMAS vs OWN | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Ultra 550B none CMAS vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Ultra 550B none OWN vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | Ultra 550B poff:15s CMAS vs OWN | Fisher | 0/6 | 6/6 | 0.002164502 | 0.04545455 | 0.1255411 |  |
| F_ROI3_SUCC_V1 | Ultra 550B poff:15s CMAS vs HYB(120) | Fisher | 0/6 | 6/6 | 0.002164502 | 0.04545455 | 0.1255411 |  |
| F_ROI3_SUCC_V1 | Ultra 550B poff:15s OWN vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | GLM-5.3-Flash none CMAS vs OWN | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | GLM-5.3-Flash none CMAS vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | GLM-5.3-Flash none OWN vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_SUCC_V1 | GLM-5.3-Flash poff:15s CMAS vs OWN | Fisher | 0/6 | 6/6 | 0.002164502 | 0.04545455 | 0.1255411 |  |
| F_ROI3_SUCC_V1 | GLM-5.3-Flash poff:15s CMAS vs HYB(120) | Fisher | 0/6 | 6/6 | 0.002164502 | 0.04545455 | 0.1255411 |  |
| F_ROI3_SUCC_V1 | GLM-5.3-Flash poff:15s OWN vs HYB(120) | Fisher | 6/6 | 6/6 | 1.0 | 1.0 | 1.0 |  |
| F_ROI3_MAKESPAN | Bolt 4B none makespan CMAS vs OWN | MWU | med=213.31(n=6) | med=188.95(n=6) | 0.9372294 | 0.9372294 | 1.0 |  |
| F_ROI3_MAKESPAN | Ultra 550B none makespan CMAS vs OWN | MWU | med=525.44(n=6) | med=1725.70(n=6) | 0.002164502 | 0.006493506 | 0.1255411 |  |
| F_ROI3_MAKESPAN | GLM-5.3-Flash none makespan CMAS vs OWN | MWU | med=525.28(n=6) | med=4055.32(n=6) | 0.06493506 | 0.1298701 | 1.0 |  |
| F_HB_POSTHOC | Bolt none false-switch hb=30 vs hb=120 | Fisher | 5/6 | 0/6 | 0.01515152 | 0.04545455 | 0.7121212 |  |
| F_HB_POSTHOC | Bolt none calls HYB(120) vs OWN | MWU | med=5.50(n=6) | med=15.50(n=6) | 0.004998125 | 0.0199925 | 0.2549044 |  |
| F_HB_POSTHOC | Bolt none calls HYB(120) vs CMAS | MWU | med=5.50(n=6) | med=6.50(n=6) | 0.8707478 | 0.8707478 | 1.0 |  |
| F_HB_POSTHOC | Bolt none calls HYB(30) vs HYB(120) | MWU | med=17.00(n=6) | med=5.50(n=6) | 0.05339706 | 0.1067941 | 1.0 |  |
