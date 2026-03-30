# GAN-VFLS Proof-of-Concept (PoC)

MNIST 기반 최소 DCGAN 실험 코드입니다. 핵심 아이디어는 생성자 업데이트 경로에서만 판별자 로짓을 동적으로 스케일링하는 **VFLS(Variance-Feedback Logit Scaling)** 입니다.

---

## 1. 환경 준비

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r CODE/requirements.txt
```

---

## 2. 단일 학습 실행

```bash
python CODE/gan_vfls.py --epochs 20 --seed 42
```

기본 출력 경로:

- `CODE/runs_vfls/epoch_<N>.png`: 에폭별 샘플 그리드
- `CODE/runs_vfls/fid_samples/`: FID 계산용 10,000장 PNG
- `CODE/runs_vfls/training_log.json`: 스케일 계수/분산/손실 로그
- `CODE/runs_vfls/checkpoint.pt`: 체크포인트

비교용 베이스라인(스케일 제어 비활성):

```bash
python CODE/gan_vfls.py \
  --epochs 20 \
  --seed 42 \
  --no_vfls \
  --out_dir CODE/runs_baseline
```

Fashion-MNIST 실행:

```bash
python CODE/gan_vfls.py \
  --epochs 20 \
  --seed 42 \
  --dataset fashion \
  --out_dir CODE/runs_vfls_fashion
```

---

## 3. FID 계산

```bash
python CODE/eval_fid.py \
  --gen_dir CODE/runs_vfls/fid_samples \
  --limit 10000
```

첫 실행 시 테스트 이미지 캐시를 자동 생성합니다.

---

## 4. 보조 지표

```bash
python CODE/metrics_simple.py --gen_dir CODE/runs_vfls/fid_samples
```

생성 샘플 간 평균 pairwise L2 다양성 값을 출력합니다.

---

## 5. 학습 로그 시각화

```bash
# 단일 실행
python CODE/plot_beta.py --log_path CODE/runs_vfls/training_log.json

# 비교 실행
python CODE/plot_beta.py \
  --log_path CODE/runs_vfls/training_log.json \
  --compare CODE/runs_baseline/training_log.json
```

---

## 6. 실험 스위트

`CODE/run_experiments.py`를 통해 다중 시드/다중 데이터셋 실행 및 결과 집계를 자동화할 수 있습니다.

---

## 7. 구현 핵심

- **고정 기준선 (Fixed Baseline)**: 훈련 초기 `baseline_steps` (기본 50) 동안 분산을 수집하여 고정된 기준점($\bar{S}$)을 설정합니다. 이는 판별자의 서서히 진행되는 과확신을 정확히 감지하기 위함입니다.
- **비대칭 감쇠 (Asymmetric Decay)**: 분산 신호가 확실히 안전 구역(`safe_zone`)에 진입했을 때만 $T$를 감소시킵니다. 불안정한 구간에서는 $T$를 유지하여 생성자를 보호합니다.
- **비상 브레이크 (Emergency Brake)**: 판별자 손실(D loss)이 EMA 대비 급락할 경우, 즉시 $T$를 $T_{max}$로 상향하여 판별자의 독주를 차단합니다.
- **구현 방식**: 판별자 출력은 sigmoid 이전의 raw logit이며, 생성자 업데이트 경로에서만 로직 스케일링($\ell/T$)과 기울기 보정 세기를 함께 조절합니다.

---

## 8. 문서 안내

- `docs/Final.md`: 제출용 원고
- `docs/math_foundations.md`: 수학적 정리
- `docs/explain.md`: 직관 중심 설명
- `docs/간소화_발표용.md`: 발표용 축약본

---

## 9. 샘플 정리 명령

FID 샘플만 지우고 로그는 유지하려면 아래 명령을 사용합니다.

```bash
find CODE -type d -name fid_samples -prune -exec rm -rf {} +
```

RUNPOD_SUITE 실행 결과에서 샘플만 정리하려면:

```bash
find RUNPOD_SUITE -type d -name fid_samples -prune -exec rm -rf {} +
```
