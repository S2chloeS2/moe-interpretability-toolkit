# 팀 가이드 (한국어) — toolkit에 뭐가 있고, 언제 쓰고, 어떤 표가 나오나

repo: https://github.com/S2chloeS2/moe-interpretability-toolkit (public, branch master). 영어 요약은 [`../README.md`](../README.md), 지표 정의는 [`methodology.md`](methodology.md).

---

## 0. 설치 (5분)

```bash
git clone --recurse-submodules https://github.com/S2chloeS2/moe-interpretability-toolkit
cd moe-interpretability-toolkit
uv venv .venv --python 3.13 && uv pip install -p .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m spacy download en_core_web_sm
bash scripts/smoke_test.sh      # CPU로 전체 파이프라인 도는지 확인 (COCO 없이)
```

필요한 데이터 (지호 pipeline 출력 그대로):
- `feats/val.npy`, `feats/val_ids.json` — DINO val feature
- `coco/annotations/captions_val2017.json`
- `vocab.json`
- `runs/<name>/ckpt.pt` — 학습된 모델 (지호 `train.py` 출력)

→ 이 repo의 `data_cache/` 구조와 같음. feats·vocab·control run 9개는 프로젝트 bucket에 있음 (`gcp_runbook.md`); 팀 12개 모델은 HF `nndl-team-moe` 조직.

---

## 1. 모델 하나 분석 — 세 명령

### ① routing 추출  `scripts/export_records.py`
```bash
python scripts/export_records.py runs/<name> --coco coco --feats feats --vocab vocab.json \
    --out records --n-images 1000
```
- **언제**: 학습된 모델이 생기면 제일 먼저. 모든 분석의 입력.
- **뭐 하나**: held-out 1,000장 × 5캡션을 모델에 넣고(생성 안 함, 정답 캡션 teacher-forcing), **위치마다 한 줄** 저장.
- **나오는 표**: `records/<name>.parquet` — 컬럼: sample_id, position, token_text, modality(image/text), word_index, **pos**(spaCy 품사 8묶음), target_pos(다음 단어 품사), **expert_id**, router_probs(8개 확률), patch_row/col, **loss**(단어 위치만).
- 옵션 `--image-condition zero|shuffled`: 모델이 그 조건으로 학습됐으면 같은 조건으로 분석 (이름이 zero_*/shuf_*면 자동).
- **Exp A에 쓰려면**: 이 스크립트가 "사진 바꿔 넣고 expert 다시 뽑기"의 기본형. adapter의 `image_condition="shuffled"`가 이미 "다른 사진 feature 넣기"를 하니까, 유사/무관 사진 선택 규칙만 바꾸면 됨.

### ② 분석  `scripts/run_analysis.py`
```bash
python scripts/run_analysis.py records/<name>.parquet --out results/<name> --n-perm 200
```
- **언제**: ①이 끝나면. CPU 5~10분.
- **나오는 표** (`results/<name>/<name>/`):

| 파일 | 내용 | 어디 쓰나 |
|---|---|---|
| `pos_given_expert_input.csv` | 행=expert, 열=품사. 각 expert가 받는 품사 비율 | "expert N은 명사 86%" 같은 문장 |
| `expert_given_pos_input.csv` | 열 기준. 각 품사가 어느 expert로 가나 | "전치사의 93%는 E7" |
| `*_target.csv` | 같은 표를 **다음 단어** 품사로 | 예측 대상 기준 분화 |
| `lift_input.csv` | P(e\|pos)/P(e). 1보다 크면 그 품사를 평균보다 많이 받음 | heatmap |
| `expert_utilization_text.csv` | expert별 사용 비율 | balance 확인 |
| `routing_entropy_by_pos.csv` | 품사별로 expert가 얼마나 확실히 정해지나 | "전치사는 거의 결정적, 명사는 흩어짐" |
| `linguistic_summary.json` | MI, A, **token-type baseline z**, shuffle z | 리포트 핵심 숫자 |
| `modality_summary.json`, `modality_expert_table.csv` | 이미지 vs 단어 expert 사용, JSD, 공유 수 | v1 모델만 의미 있음 (v2는 이미지가 router 안 거침) |
| `quality_summary.json` | CE, PPL, 품사별 loss | 캡션 품질 |
| `fig_expert_pos_input_col.png` 등 6개 | 위 표들 그림 | 리포트 figure |

- 모델 여러 개를 한 번에 넣으면 `results/<out>/summary_by_model.csv`에 **모델당 한 줄** (MI, z, A, JSD, PPL…). 12개 모델 표가 이거.
- λ가 다른 모델이 섞여 있으면 `fig_lambda_*.png` 자동 생성 (제안서 Q3).

### ③ ablation  `scripts/run_ablation.py`
```bash
python scripts/run_ablation.py runs/<name> --coco coco --feats feats --vocab vocab.json \
    --out results/ablation_<name> --n-images 300
```
- **언제**: ②에서 분화가 보이면 "그 expert가 진짜 일을 하나" 확인할 때. GPU 권장 (CPU 20분).
- **뭐 하나**: router는 고정하고 expert 하나씩 끄기 / 다른 expert로 바꿔치기 → loss 변화.
- **나오는 표**:

| 파일 | 내용 |
|---|---|
| `ablation_per_expert_text.csv` | expert별로 끄면 loss 얼마나 오르나 |
| `ablation_expert_pos_text.csv` | expert × 품사: 끄면 **어느 품사**에서 오르나 |
| `swap_matrix_text.csv` | 8×8: A 단어를 B로 보내면 얼마나 나빠지나 |
| `ablation_summary_text.json` | S 점수 + 신뢰 여부(mean disable cost ≥ 0.005 nats) |
| `fig_ablation_expert_pos_text.png`, `fig_swap_matrix_text.png` | 그림 |

### 한 번에: `scripts/fetch_and_analyze.sh <run>`
VM에서 ckpt 가져오기 → ① → ② → ③. 내 VM 경로 기준이라 경로만 바꾸면 됨.

---

## 2. 여러 모델 비교  `scripts/aggregate_conditions.py`

```bash
python scripts/aggregate_conditions.py --results results/real
```
- **언제**: seed 여러 개 × 조건 여러 개가 다 분석된 뒤. 10초.
- **입력**: `results/<dir>/analysis*/summary_by_model.csv` + `ablation*/*/ablation_summary_text.json`. run 이름 앞부분(real/shuf/zero)으로 조건 묶음.
- **나오는 표**:

| 파일 | 내용 |
|---|---|
| `conditions_runs.csv` | run마다 한 줄 (전체 지표) |
| `conditions_summary.csv` | 조건별 mean / sd / 95% CI |
| `conditions_tests.csv` | 조건 쌍마다 Welch t-test p |
| `figures/conditions_by_seed.png` | 지표마다 조건 3개, seed별 점 |

- **12개 모델에 쓰려면**: run 이름을 `l1_split_s0`, `l2_none_s1`처럼 짓고, 스크립트 22번째 줄 근처의 조건 매핑(`real/shuf/zero`)만 새 이름으로 바꾸면 됨 (5줄). 또는 나한테 run 목록 주면 내가 돌림.
- **Exp A / B 결과에 쓰려면**: 모델별 CSV 한 줄(예: `changed_frac`, `loss_increase`, `d`, `c`)을 `summary_by_model.csv` 형식으로 만들어 주면 그대로 평균·CI·t-test·그림 나옴.

---

## 3. 학습 쪽

### `scripts/train_control.py` — 사진 조건 바꿔서 학습
```bash
python scripts/train_control.py --image-condition shuffled --seed 1 --name shuf_lam0.01_s1 \
    --coco ~/coco --feats feats --lam 0.01 --moe-layer 1
```
- 지호 `train.py`를 import해서 batch 함수만 바꿈. `--lam`, `--moe-layer`, `--epochs` 등 train.py 옵션 전부 그대로 통과.
- epoch마다 `ckpt_ep{N}.pt` 저장 (아래 epoch 분석용).
- **언제**: "사진 없이/엉뚱하게 학습하면?" 조건이 더 필요할 때 (예: λ=0 또는 block 1에서도 control 보고 싶을 때).

### `scripts/run_control_all.sh` — 조건 × seed 반복, 실패 기록, 재시작 시 이어서.
### `scripts/vm_bootstrap.sh` — GCP VM 초기 세팅. `docs/gcp_runbook.md`에 전체 절차.

---

## 4. 새로 추가한 분석 (12/14)

### `scripts/noun_context.py` — 명사 expert들은 뭐로 갈리나
```bash
python scripts/noun_context.py records/*.parquet --out results/noun_context
```
- **질문**: 명사 expert가 3~4개인데, 실내/야외 같은 **그림 기준**인가, 주어/전치사 뒤/복합어 같은 **문장 자리** 기준인가?
- **뭐 하나**: 명사 위치만 골라 문장 역할 4종(subject = 캡션 첫 명사, prep_object = 전치사 뒤, compound_tail = 명사 뒤 명사, other) 라벨 → expert × 역할 MI → token-type baseline z (단어 암기 제거).
- **나오는 표**: 모델별 `context_given_expert.csv`(expert가 받는 역할 비율), `noun_context_summary.json`; 전체 `noun_context_by_model.csv`, `noun_context_by_condition.csv`; 그림 heatmap + z 점.
- **언제**: ② 끝난 뒤 아무 때나. 1분.

### `scripts/epoch_specialization.py` — 분화가 학습 중 언제 생기나
```bash
python scripts/epoch_specialization.py runs/real_lam0.01_s0 runs/zero_lam0.01_s0 \
    --coco coco --feats feats --vocab vocab.json --epochs 1 2 3 4 --n-images 500 --out results/epochs
```
- **질문**: 품사 분화(z)가 epoch 1에 벌써 있나, 4까지 올라가나? 사진 조건에 따라 속도가 다른가?
- **입력**: `ckpt_ep{N}.pt` (train_control.py가 저장. 지호 train.py 기본은 최종만 저장하므로 `keep_epoch_checkpoints` 필요).
- **나오는 표**: `epoch_specialization.csv` (run, epoch, MI, z, A, CE, PPL), `fig_epoch_z.png`, `fig_epoch_ce.png`, `fig_epoch_mi.png`.
- **언제**: 학습이 끝나고 epoch ckpt가 있을 때. 모델·epoch당 3~5분 (CPU).

---

## 5. 지호 모델 v2(이미지 위치 router 제외)로 바뀌면

- `moe_interp/adapters/nndl_project.py`에서 이미지 위치의 `expert_id`를 -1 또는 NaN으로 넣도록 몇 줄 수정 필요 (내가 함).
- 품사·ablation·품질·집계는 그대로. **modality(JSD) 분석만 의미 없어짐** (v1 결과로 남김).

---

## 6. 뭘 쓸지 빠른 표

| 하고 싶은 것 | 쓸 것 |
|---|---|
| 새 모델의 expert×품사 표·그림 | ① → ② |
| 12개 모델 한 표에 | ① → ② 한 번에 (`run_analysis.py records/*.parquet`) → `summary_by_model.csv` |
| 조건별 평균·CI·p값·그림 | `aggregate_conditions.py` |
| expert가 진짜 일하나 (끄기/바꾸기) | ③ |
| Exp A: 사진 바꿔서 expert 다시 뽑기 | ①의 adapter (`image_condition`) 변형 또는 지호 `eval_models.py` swap |
| Exp A/B 결과 통계 | 모델별 한 줄 CSV → `aggregate_conditions.py` |
| 사진 조건 바꿔 학습 | `train_control.py` |
| 명사 expert가 뭐로 갈리나 | `noun_context.py` |
| 분화가 언제 생기나 | `epoch_specialization.py` |

막히면 Chloe에게 (adapter·집계 쪽).

---

## 7. 이 toolkit으로 너희가 할 수 있는 것 — 확인 · 가져다 쓰기 · 고쳐 쓰기

### 확인 (모델 학습 끝나면, 실험 전에)
```bash
python scripts/export_records.py runs/<name> --coco coco --feats feats --vocab vocab.json --out records
python scripts/run_analysis.py records/<name>.parquet --out results/<name>
```
- 학습 잘 됐나 → `quality_summary.json` PPL (real 사진, λ=0.01이면 8~9)
- balance loss 작동했나 → `expert_utilization_text.csv` (λ=0은 한 expert에 몰림, λ=0.01은 ~1/8씩)
- 너희 설정(예: MoE block 1)에서도 품사 분화 있나 → `linguistic_summary.json` → `baselines.token_type_input.z`
- seed 간 구조가 반복되나 → seed 3개의 `pos_given_expert_input.csv` 나란히 (번호는 바뀌고 역할은 반복)

### 가져다 쓰기 (조각만)
- `moe_interp.analysis.metrics.token_type_baseline(expert, category, token_id, mi_stat)` — expert vs 라벨 MI에 **단어 암기 통제**. 지호 eval의 품사 MI에 import 한 줄로 붙음. 없으면 "단어 외운 거 아니냐"에 답 못 함.
- `scripts/aggregate_conditions.py` — 모델당 한 줄만 주면 평균·sd·CI·t-test·seed 점 그림. Exp A/B 결과에도 그대로.
- `moe_interp.data.schema` — 위치당 한 줄 형식. Exp A/B 출력을 이 형식으로 저장하면 표·그림 전부 그대로 돌아감.
- `moe_interp.visualization.plots` — `expert_pos_heatmap`, `expert_linguistic_bars`, `lambda_comparison`. 리포트 그림 양식 통일.

### 고쳐 쓰기
- 다른 MoE 모델: `adapters/base.py`의 `RoutingSource.routing_records()` 하나 구현하면 Experiment 1·2·4가 돌고, `InterventionCapable` 추가하면 3도. `adapters/nndl_project.py`가 예시 (지호 코드 수정 없이 checkpoint만 로드).
- 새 학습 조건: `scripts/train_control.py`가 "train.py 안 건드리고 batch 함수만 바꿔치기"하는 방법 + epoch별 checkpoint 저장 예시. Exp A의 유사/무관 사진을 학습 때도 넣고 싶으면 이 패턴.
- 텍스트만 라우팅하는 v2 모델: adapter에서 이미지 행의 `expert_id = -1`로 표시하면 Experiment 2만 건너뛰고 나머지 전부 적용.

### 카톡용 한 줄씩
- 신지호: "네 eval 품사 MI에 `token_type_baseline` 하나 붙이면 단어 암기 방어 됨. import만 하면 돼."
- 김지호: "12개 나오면 세 명령으로 PPL·expert 사용률·품사 z부터 뽑아서 학습 확인하자. L1에서 z 나오면 내 결과가 L1에서도 성립한다는 거."
- 둘 다: "Exp A/B 결과 모델당 CSV 한 줄로 주면 집계·t-test·그림은 내가 돌릴게."
