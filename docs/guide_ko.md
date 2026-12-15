# 팀원용 실행 가이드

이 문서는 **하려는 작업** 기준으로 명령, 입력, 출력을 찾는 곳이다.
연구 결과는 [control_results.md](control_results.md), 지표 해석은
[methodology.md](methodology.md), 버전 범위는
[compatibility.md](compatibility.md)에 분리했다.

별도 표시가 없으면 모든 명령은 toolkit repo root에서 실행한다.

## 0. 설치와 입력 확인

```bash
git clone --recurse-submodules https://github.com/S2chloeS2/moe-interpretability-toolkit
cd moe-interpretability-toolkit
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
.venv/bin/python -m spacy download en_core_web_sm
bash scripts/smoke_test.sh
```

- 지원 Python은 `>=3.10`이다.
- smoke test는 CPU만 사용하며 COCO/checkpoint가 필요 없다.
- `results/synthetic/`은 실행 검증용이지 연구 결과가 아니다.
- submodule 없이 clone했다면 `git submodule update --init --recursive`를
  실행한다. 재현 중에는 `--remote`를 붙이지 않는다.

실제 checkpoint 분석에 필요한 파일:

```text
runs/<name>/ckpt.pt
vocab.json
feats/val.npy
feats/val_ids.json
<coco>/annotations/captions_val2017.json
```

control 학습에는 train feature/ids와 COCO train annotations도 필요하다.
`--vocab`은 명시하는 편이 안전하다.

## Task 1. 새 checkpoint 기본 분석

### 1A. Routing record 추출

```bash
.venv/bin/python scripts/export_records.py runs/<name> \
  --coco <coco> --feats feats --vocab vocab.json \
  --out records --n-images 1000
```

teacher forcing으로 평가하며 caption 생성은 하지 않는다. 기본 출력은
`records/<name>.parquet`이고 한 행은 decoder position 하나다.

| 옵션 | 기본값 | 의미 |
|---|---:|---|
| `--n-images` | 1000 | val 이미지 수; 0이면 전체 5,000장 |
| `--image-condition` | auto | `zero_*`, `shuf_*` 이름으로 조건 추론 |
| `--format` | parquet | parquet/jsonl/csv |
| `--device` | 자동 | CUDA가 있으면 CUDA, 없으면 CPU |

### 1B. POS·modality·quality 분석

```bash
.venv/bin/python scripts/run_analysis.py records/<name>.parquet \
  --out results/<name> --n-perm 200
```

이 단계는 records만 읽으므로 checkpoint나 GPU가 필요 없다.

| 질문 | 출력 |
|---|---|
| expert가 어떤 POS를 받나? | `pos_given_expert_*.csv` |
| 각 POS는 어디로 가나? | `expert_given_pos_*.csv` |
| word identity 통제 후에도 분화되나? | `linguistic_summary.json`의 `baselines.token_type_*` |
| balance가 작동했나? | `expert_utilization_text.csv` |
| image/text routing이 다른가? | `modality_summary.json` |
| teacher-forced CE/PPL은? | `quality_summary.json` |
| 여러 모델 한 줄 요약은? | 상위 폴더의 `summary_by_model.csv` |

학습이 잘 됐는지 보는 기준: real 사진·λ=0.01이면 PPL 8~9,
`expert_utilization_text.csv`는 expert당 약 1/8. λ=0이면 한 expert에 몰린다.

image position이 router를 우회하는 v2 모델에는 modality/JSD를 해석하지 않는다
([compatibility.md](compatibility.md)).

## Task 2. 여러 run 비교와 조건별 집계

```bash
.venv/bin/python scripts/run_analysis.py records/*.parquet \
  --out results/team --n-perm 500
```

`results/team/summary_by_model.csv`에 모델당 한 행이 생긴다. λ가 둘 이상이면
λ figure도 생성된다. seed 사이에서는 expert 번호가 바뀔 수 있으므로 index를
직접 평균내지 않는다.

`aggregate_conditions.py`는 정확히 아래 output tree를 기대한다.

```text
results/<tag>/analysis*/summary_by_model.csv
results/<tag>/ablation*/*/ablation_summary_text.json
```

```bash
.venv/bin/python scripts/aggregate_conditions.py --results results/control
```

출력은 `conditions_runs.csv`, `conditions_summary.csv`,
`conditions_tests.csv`, `figures/conditions_by_seed.png`이다. 조건 이름은
model id의 `real_*`, `shuf_*`, `zero_*` prefix로 판별한다. 모델당 한 줄 CSV만
있으면 image-swap(RQ1)이나 occlusion(RQ3) 결과에도 같은 집계를 쓸 수 있다.

## Task 3. Expert disable / swap ablation

```bash
.venv/bin/python scripts/run_ablation.py runs/<name> \
  --coco <coco> --feats feats --vocab vocab.json \
  --out results/ablation_<name> --n-images 300
```

router 선택과 gate 값은 유지하고 expert computation만 끄거나 교체한다.
반복 forward가 많아 GPU를 권장한다.

| 출력 | 내용 |
|---|---|
| `ablation_per_expert_text.csv` | expert별 disable cost |
| `ablation_expert_pos_text.csv` | expert×target POS disable cost |
| `swap_matrix_text.csv` | source→replacement cost |
| `ablation_summary_text.json` | S와 reliability flag |

`--no-swap`은 disable만 실행한다. 기본 `--min-share 0.02` 때문에 text
share 2% 미만인 expert는 intervention 대상에서 제외된다.

## Task 4. Control condition 학습

이 명령만 **팀 working directory**에서 실행한다. 그곳에 `feats/`가 있어야
하며 `runs/`와 `vocab.json`도 그곳에 생성된다.

```bash
python <toolkit>/scripts/train_control.py \
  --image-condition shuffled --name shuf_lam0.01_s0 \
  --lam 0.01 --seed 0 --coco <coco>

python <toolkit>/scripts/train_control.py \
  --image-condition zero --name zero_lam0.01_s0 \
  --lam 0.01 --seed 0 --coco <coco>
```

wrapper가 처리하는 인자는 `--image-condition`, `--team-code`, `--seed`이고
나머지는 고정 submodule의 `train.py`로 전달한다. 확인된 인자는
`--name --coco --feats --lam --moe-layer --epochs --batch --lr --balance`다.

출력은 팀 코드와 같은 `runs/<name>/ckpt.pt`, `log.jsonl`이며 wrapper가
`ckpt_ep<N>.pt`도 보존한다. 한 run은 L4에서 약 26분(4 epoch)이다.

```bash
cd <team-working-dir>
COCO=<coco> bash <toolkit>/scripts/run_control_all.sh
```

기본 grid는 real seed 0, shuffled/zero seed 0·1·2, λ=0.01이다. `LAM`,
`REAL_SEEDS`, `COCO`로 바꿀 수 있다. 실패 후에도 다음 run을 계속하므로
`ALL DONE`만 믿지 말고 `logs/failed.txt`와 checkpoint를 확인한다.

## Task 5. 후속 분석

```bash
# 명사 expert가 sentence role로 갈리는지
.venv/bin/python scripts/noun_context.py records/*.parquet \
  --out results/noun_context --n-perm 200

# 학습 epoch별 specialization
.venv/bin/python scripts/epoch_specialization.py \
  runs/real_lam0.01_s0 runs/zero_lam0.01_s0 \
  --coco <coco> --feats feats --vocab vocab.json \
  --epochs 1 2 3 4 --n-images 500 --out results/epochs
```

epoch 분석에는 `ckpt_ep<N>.pt`가 필요하다. 지정한 마지막 epoch에만
`ckpt.pt` fallback이 있다.

## Ownership과 중복

| 작업 | 정본 | 보고 원칙 |
|---|---|---|
| 모델/DINO/CIDEr/object·patch 분석 | 팀 repo | 팀 구현 사용 |
| POS MI | 양쪽에 유사 분석 가능 | toolkit token-type baseline이 추가점; 두 contribution으로 세지 않음 |
| image/text routing | toolkit v1 분석 | text-only v2에는 적용 안 함 |
| disable/swap | toolkit + 팀 hook | 하나의 intervention 실험으로 보고 |
| shuffled/zero controls | toolkit wrapper | 팀 recipe에서 image feature만 변경 |
| 조건/seed 통계 | toolkit | 모델당 한 줄 CSV가 입력 계약 |

## 가져다 쓸 함수

- `metrics.token_type_baseline(expert, category, token_id, stat)`: word identity
  통제. 팀 eval의 POS MI에 붙이면 "단어 암기" 반론을 막는다.
- `metrics.shuffle_baseline(expert, category, stat)`, `metrics.mi_stat`: permutation
  null. 입력 텍스트가 동일한 비교(RQ2의 `<bos> a`)에는 이것으로 충분하다.
- `schema.save_records/load_records`: routing record 검증과 I/O
- `pipeline.analyze_records(...)`: DataFrame 전체 분석
- `visualization.plots.expert_pos_heatmap(counts)`: expert × 라벨 heatmap. 열이
  POS가 아니라 COCO object group이어도 그대로 쓴다.

다른 모델 연결법은 [integration guide](integration_guide.md) 참고.

## 개인 환경에 묶인 스크립트

- `fetch_and_analyze.sh`: 기본 GCP VM/zone과 `data_cache/`를 가정하는
  convenience script다. 공용 명령으로 실행하기 전에 경로를 확인한다.
- `vm_bootstrap.sh`: COCO 다운로드, feature 생성, 학습까지 수행하며 내부에서
  repo pull/submodule init도 한다. 엄밀한 재현 시 먼저 동작과 checkout을 검토한다.
