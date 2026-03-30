# GAN-VFLS: Variance-Feedback Adaptive Logit Scaling

본 연구는 GAN(Generative Adversarial Networks)의 학습 안정성과 모드 붕괴(Mode Collapse) 문제를 해결하기 위해, 생성자 경로의 로짓 스케일을 동적으로 제어하는 **VFLS(Variance-Feedback Logit Scaling) V2** 기법을 제안합니다.

---

## 📁 프로젝트 구조 및 폴더별 역할

- **`CODE/`**: VFLS V2의 핵심 알고리즘을 담은 **PoC(Proof-of-Concept)** 실험 공간입니다.
    - `gan_vfls.py`: VFLS V2 제어기가 내장된 단일 GAN 학습 메인 스크립트입니다.
    - `run_experiments.py`: baseline, fixed, warmup의 3-arm 실험을 자동화하고 결과를 집계합니다.
    - `eval_fid.py` / `plot_beta.py`: 실험 결과 시각화 및 FID 정량 지표 측정 도구입니다.
- **`RUNPOD_SUITE/`**: 대규모 GPU 환경(RunPod)을 위한 **벤치마크 스위트**입니다.
    - 다중 시드, 다중 데이터셋, 다양한 GAN 베이스라인(SNGAN, WGAN 등)과의 결합 비교를 수행합니다.
- **`docs/`**: 기술 문서 및 학술 원고가 포함된 **지식 베이스**입니다.
    - 수학적 증명, 파라미터 가이드, 발표용 축약본 등이 수록되어 있습니다.
- **Root**: 프로젝트 전체 설정 파일(`.gitignore`, `requirements.txt`) 및 배포용 `zip` 파일을 포함합니다.

---

## 🛠️ [CODE/] 사용 가이드

`CODE/` 폴더는 로컬 환경에서의 빠른 실험과 로직 검증을 위해 설계되었습니다.

### 1. 단일 학습 (`gan_vfls.py`)
가장 기본적인 학습 실행 방식입니다. V2 제어기의 모든 파라미터를 직접 조정할 수 있습니다.
```bash
# MNIST에서 VFLS V2로 학습 세션 시작
python CODE/gan_vfls.py --dataset mnist --epochs 20 --seed 42

# Baseline(VFLS 비활성화)으로 학습
python CODE/gan_vfls.py --dataset mnist --no_vfls --out_dir CODE/runs_baseline
```

- **주요 V2 파라미터**:
    - `--vfls_baseline_steps`: 훈련 초기 기준선 추출 스텝 수 (기본 50)
    - `--vfls_tau`: 모드 붕괴 감지 임계값 (0.8 권장)
    - `--vfls_emergency_ratio`: D loss 급락 시 비상 개입 비율 (0.3 권장)

### 2. 3-Arm 실험 자동화 (`run_experiments.py`)
baseline, fixed, warmup 세 가지 설정을 한 번에 실행하고 FID 비교표를 출력합니다.
```bash
python CODE/run_experiments.py --datasets mnist fashion --epochs 20 --seeds 42 123
```

### 3. 결과 시각화 및 평가
학습된 로그(`training_log.json`)를 통해 손실과 온도($T$)의 변화를 확인합니다.
```bash
# 학습 로그 시각화
python CODE/plot_beta.py --log_path CODE/runs_vfls/training_log.json

# 생성된 샘플의 FID 측정
python CODE/eval_fid.py --gen_dir CODE/runs_vfls/fid_samples --dataset mnist
```

---

## 🚀 RunPod 스마트 가이드
대규모 벤치마크를 원하신다면 `RUNPOD_SUITE/README.md`를 참고하세요. SSH 연결, `tmux`를 이용한 무중단 학습, 결과물 벌크 압축 및 회수 방법이 상세히 설명되어 있습니다.

---

## 🛡️ 구현 핵심 (VFLS V2)
- **고정 기준점**: 훈련 초기에 각 아키텍처/데이터셋별 고유한 분산 기준선을 산출합니다.
- **비대칭 제어**: 안정 구간(Safe Zone)에서만 온도를 낮추어 학습 정밀도를 높입니다.
- **비상 개입**: 판별자의 갑작스러운 독주가 감지되면 즉시 최대 온도로 상향하여 붕괴를 방어합니다.
