# CatBoost Failure Prediction — Borg 2019 Cluster Data

Google Borg 클러스터 2019 trace 데이터를 활용한 **CatBoost 기반 태스크 장애 예측** 모델.
15 / 30 / 45 / 60분 후 장애 발생 여부를 예측하고, Precision@k / Recall@k로 평가합니다.

## 방법론

### 데이터
- **소스**: Google Cluster Usage Traces v3 (2019년 5월, 8개 cell)
- **다운로드**: GCS에서 `gsutil`로 raw NDJSON.gz 직접 다운로드 (~50GB)
- **테이블**: `instance_events`, `instance_usage`, `machine_events`

### 전처리 파이프라인
1. **Flatten**: Raw NDJSON → Parquet (nested struct 추출)
2. **Join**: usage × events × machines (collection_id, instance_index, machine_id 기준)
3. **Feature Engineering**: utilization ratio, temporal features (lag, delta, rolling mean)
4. **Label Generation**: 각 horizon별 binary failure label

### Failure 정의
- **EVICT(4)**: 스케줄러에 의한 강제 제거
- **FAIL(5)**: 프로그램 오류 (segfault, OOM 등)
- **KILL(7)**: 사용자/드라이버 취소
- **LOST(8)**: 종료 원인 불명

환경변수 `BORG_FAILURE_TYPES`로 조정 가능 (기본값: `4,5,7,8`)

### 모델: CatBoost
- **auto_class_weights="Balanced"**: 극심한 클래스 불균형 자동 처리
- **Categorical features**: `priority`, `scheduling_class`를 ordered target encoding으로 처리
- **Early stopping**: validation loss 기준 100 라운드
- **Standardization 불필요**: tree-based 모델은 scale-invariant
- **CPU/GPU 전환 가능**: `CATBOOST_TASK_TYPE=CPU|GPU`, `CATBOOST_GPU_DEVICES=0`

### Feature 목록 (37개)
| 카테고리 | Features |
|---------|----------|
| Resource Usage | avg_cpu, max_cpu, avg_mem, max_mem |
| Utilization | avg/max_cpu_utilization, avg/max_mem_utilization |
| Request | req_cpu, req_mem |
| Scheduling | priority, scheduling_class |
| Activity | event_count |
| Temporal (×8) | lag_1, delta_1, roll3_mean |

### 평가
- **Precision@k / Recall@k** (k = 0.1%, 0.5%, 1%, 5%)
- **Average Precision (AP)**
- **ROC-AUC**
- **PR Curve** 시각화
- **Per-cluster** 메트릭 분해

## 사용법

### 1. 환경 설정
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 데이터 다운로드
```bash
# gsutil 설치 필요 (Google Cloud SDK)
bash scripts/download_data.sh

# 특정 cell만 다운로드
BORG_CELLS="b,c" bash scripts/download_data.sh
```

### 3. 전체 파이프라인 실행
```bash
python run_pipeline.py
```

### 4. 옵션
```bash
# 특정 cell/horizon만
python run_pipeline.py --cells b,c --horizons 15m,30m

# 데이터 전처리 건너뛰기 (이미 처리된 경우)
python run_pipeline.py --skip-prep

# 개별 단계 실행
python -m src.data_flattener     # Raw → Parquet
python -m src.make_dataset       # JOIN
python -m src.make_labels        # Labels + Temporal features
```

### 5. Seraph 배치 실행
Seraph에서는 코드/환경은 `/data/<user>` 에 두고, 학습 중 대용량 입출력은 `/local_datasets/<user>` 를 사용합니다.

권장 디렉터리:
```bash
/data/<user>/capstone/catboost_prediction
/data/<user>/capstone/borg_raw
/data/<user>/capstone/outputs
/local_datasets/<user>/borg_raw
/local_datasets/<user>/catboost_processed
```

초기 준비:
```bash
cd /data/<user>/capstone/catboost_prediction
bash scripts/seraph_bootstrap_env.sh
bash scripts/seraph_preflight.sh
```

CPU 전체 파이프라인:
```bash
sbatch scripts/seraph_train_cpu.sh
```

CPU 학습/평가만:
```bash
SKIP_PREP=1 BORG_CELLS=b HORIZONS=15m,30m sbatch scripts/seraph_train_cpu.sh
```

전처리만:
```bash
sbatch scripts/seraph_prep.sh
```

GPU 학습/평가:
```bash
SKIP_PREP=1 BORG_CELLS=b HORIZONS=15m,30m CATBOOST_GPU_DEVICES=0 sbatch scripts/seraph_train_gpu.sh
```

환경 부트스트랩 스크립트:
```bash
bash scripts/seraph_bootstrap_env.sh
```

사전 점검 스크립트:
```bash
bash scripts/seraph_preflight.sh
```

기본 `#SBATCH -p batch_ce_ugrad` 는 예시입니다. 본인 계정의 실제 partition으로 바꿔서 사용하세요.

## 출력 구조
```
outputs/
├── 15m/
│   ├── model.cbm                      # CatBoost 모델
│   ├── metrics.json                   # 전체 메트릭
│   ├── cluster_metrics.json           # Cell별 메트릭
│   ├── feature_importance.json        # Feature importance
│   ├── 15m_evaluation.png             # 시각화 (6-panel)
│   ├── top_risk_alerts.parquet        # Top 10k 고위험 인스턴스
│   └── validation_predictions.parquet # Validation 예측값
├── 30m/ ... 45m/ ... 60m/
└── comparison_summary.json            # Horizon 간 비교
```

## 환경변수
| 변수 | 설명 | 기본값 |
|------|------|--------|
| `BORG_RAW_DIR` | Raw 데이터 경로 | `~/Documents/borg_data` |
| `CATBOOST_PROCESSED_DIR` | 처리된 데이터 경로 | `~/Documents/catboost_processed` |
| `CATBOOST_OUTPUT_DIR` | 출력 경로 | `./outputs` |
| `BORG_CELLS` | 사용할 cell (쉼표 구분) | `b,c,d` |
| `BORG_FAILURE_TYPES` | Failure event types | `4,5,7,8` |
| `CATBOOST_VALID_FRACTION` | Validation 비율 | `0.2` |
| `CATBOOST_TASK_TYPE` | CatBoost 실행 장치 | `CPU` |
| `CATBOOST_GPU_DEVICES` | GPU device id | unset |

## 참고자료
- [Google Cluster Usage Traces v3](https://github.com/google/cluster-data) — 데이터 공식 문서
- [CatBoost Documentation](https://catboost.ai/docs/) — 모델 공식 문서
