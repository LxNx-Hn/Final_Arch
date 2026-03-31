# RUNPOD_SUITE (GAN-VFLS Benchmark)

본 저장소는 RunPod GPU 환경에서 GAN 계열 모델의 안정성을 평가하기 위한 **VFLS(Variance-Feedback Logit Scaling)** 벤치마크 스위트입니다. 

---

## 🚀 RunPod 빠른 시작 가이드 (Deployment Guide)

### 1단계: 인스턴스 생성
1.  **GPU Select:** RTX 3090 또는 A6000 이상 추천 (VRAM 24GB 이상 권장).
2.  **Template:** `PyTorch` 공식 템플릿 선택.
3.  **Disk:** `Container Disk` 10GB, `Volume Disk` 40GB 이상 설정.

### 2단계: 코드 및 데이터 업로드 (로컬 -> RunPod)
로컬 터미널에서 아래 명령어로 프로젝트를 업로드합니다.
```bash
# 압축 파일 전송 예시
scp -P <PORT> RUNPOD_SUITE.zip root@<IP_ADDRESS>:/workspace/
# 또는 rsync 추천
rsync -avz -e 'ssh -p <PORT>' ./RUNPOD_SUITE root@<IP_ADDRESS>:/workspace/
```

### 3단계: 환경 설정
RunPod 터미널(Jupyter Lab 또는 SSH) 접속 후:
```bash
cd /workspace/RUNPOD_SUITE
pip install -r requirements.txt
```

### 4단계: 데이터셋 다운로드
```bash
bash scripts/download_data.sh ./data
```
- MNIST, FashionMNIST, CIFAR-10, SVHN: 자동 다운로드
- Tiny ImageNet: 자동 wget (~237MB)
- CelebA: Google Drive 제한으로 실패 시 수동 다운로드 안내 출력

### 5단계: 백그라운드 실행 (SSH 연결이 끊겨도 유지)
GAN 학습은 시간이 오래 걸리므로 반드시 `tmux`를 사용하세요.
```bash
# 새 세션 만들기
tmux new -s gan_train

# 세션 나오기 (학습은 계속됨): Ctrl + B 누른 후 D
# 다시 세션 들어가기: tmux attach -t gan_train
```

---

## 🔄 실험 워크플로우 (Baseline / VFLS 분리)

Baseline 모델은 VFLS 코드와 무관하므로 **1회만 실행 후 결과를 보관**합니다.
VFLS 코드 수정 시에는 VFLS 모델만 재실행하면 됩니다.

```
┌──────────────────────────────────┐
│  1. Baseline 1회 실행 (결과 보관)  │
│     bash scripts/runpod_start.sh baseline │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  2. VFLS 반복 실험               │
│     bash scripts/runpod_start.sh vfls     │
│     (코드 수정 → 재실행 반복)      │
└──────────────────────────────────┘
```

또는 원하는 config를 직접 지정:
```bash
# Baseline 코어 (3 데이터셋, 1회)
python scripts/run_suite.py --config configs/suite_config_baseline.json

# Baseline 풀 (6 데이터셋, 풀 실험 시)
python scripts/run_suite.py --config configs/suite_config_baseline_full.json

# VFLS: 코어 실험 (CIFAR-10, DCGAN/SNGAN)
python scripts/run_suite.py --config configs/suite_config_priority.json

# VFLS: 중간 범위 (3 데이터셋)
python scripts/run_suite.py --config configs/suite_config_budget20.json

# VFLS: 전체 벤치마크 (6 데이터셋)
python scripts/run_suite.py --config configs/suite_config.json
```

---

## 🛠️ 포함 모델 및 설정

| 베이스 모델 | VFLS 모드 | 설명 |
|------|------|------|
| `dcgan` | `dcgan_fixed`, `dcgan_warmup` | 기본 구조 |
| `sngan` | `sngan_fixed`, `sngan_warmup` | Spectral Normalization 적용 |
| `wgan_gp` | `wgan_gp_fixed`, `wgan_gp_warmup` | Wasserstein + Gradient Penalty |
| `diffusion_gan` | `diffusion_gan_fixed`, `diffusion_gan_warmup` | Diffusion-GAN 영감의 입력 노이즈 스케줄(단순화) |
| `improvedteq` | (부록 전용) | Improved Techniques baseline (one-sided label smoothing + feature matching) |
| `dyngan` | (부록 전용) | DynGAN 영감의 동적 스케일 제어 proxy |

---

## 설정 파일

| 파일 | 용도 | 모델 | 데이터셋 | 조합 수 |
|------|------|------|------|------:|
| `suite_config_baseline.json` | **Baseline 코어 (1회)** | 6 base models | mnist, fashion, cifar10 | 54 |
| `suite_config_baseline_full.json` | **Baseline 풀 (1회)** | 6 base models | 6개 전체 | 108 |
| `suite_config_priority.json` | **코어 VFLS 검증** | dcgan/sngan `_fixed`, `_warmup` | cifar10 | 12 |
| `suite_config_budget20.json` | **중간 VFLS 검증** | 4종 × `_fixed`, `_warmup` | mnist, fashion_mnist, cifar10 | 72 |
| `suite_config.json` | **전체 VFLS 벤치마크** | 4종 × `_fixed`, `_warmup` | 6개 전체 | 144 |

> **핵심**: Baseline은 시드 고정이므로 1회만 돌리면 됩니다. VFLS 코드 수정 시 baseline은 재실행 불필요.

---

## 평가 지표

| 지표 | 의미 | 방향 |
|------|------|------|
| FID | Fréchet Inception Distance | 낮을수록 좋음 |
| IS | Inception Score | 높을수록 좋음 |
| KID | Kernel Inception Distance | 낮을수록 좋음 |
| Pixel Precision/Recall | 픽셀 공간 k-NN 기반 품질/커버리지 | 높을수록 좋음 |
| Diversity L2 | 생성 이미지 간 L2 다양성 | 높을수록 좋음 |

---

## 출력 구조

```text
outputs/
├── manifest.json
├── final_log.json
├── final_montage.png
├── RESULTS_SUMMARY.md
└── runs/
    └── <model>__<dataset>__seed<N>/
```

---

## 주요 파라미터

```jsonc
{
  "epochs": 100,
  "batch_size": 128,
  "image_size": 64,
  "seeds": [42, 123, 456],

  "wgan_gp_lambda": 10.0,
  "wgan_n_critic": 5,

  "label_smoothing": {
    "enabled": false,
    "real": 0.9,
    "fake": 0.0
  },

  "vfls_tau": 0.8,
  "vfls_k": 5,
  "vfls_cooldown": 20,
  "vfls_scale_down_factor": 0.995,
  "vfls_scale_up_factor": 1.3,
  "vfls_warmup_epochs": 5,
  "vfls_baseline_steps": 50,

  "diffusion_noise_start": 0.2,
  "diffusion_noise_end": 0.0,

  "fid_n_samples": 10000
}
```

VFLS 키 설명:

- `vfls_tau`: RS-VFLS에서 auto-tuning 시 초기값 (초기 50 step의 P75로 자동 설정)
- `vfls_k`, `vfls_cooldown`: 레거시 파라미터 (RS-VFLS에서는 미사용)
- `vfls_scale_down_factor`, `vfls_scale_up_factor`: 레거시 파라미터 (RS-VFLS에서는 미사용)
- `vfls_warmup_epochs`: warmup 모드에서 VFLS 활성화 지연 구간
- `vfls_baseline_steps`: 초기 ratio 분포 수집 step 수 (tau auto-tuning용)
- `label_smoothing`: 메인 3-arm 비교에서는 비활성화하여 VFLS 효과를 분리함

---

## 단일 실행 예시

```bash
python trainers/train_gan_family.py \
  --config configs/suite_config_budget20.json \
  --dataset mnist \
  --model dcgan_fixed \
  --seed 42 \
  --out_dir ./outputs/runs/dcgan_fixed__mnist__seed42
```

---

## 📊 결과 회수 및 관리

### 결과물 압축 (RunPod에서)
```bash
zip -r outputs.zip /workspace/RUNPOD_SUITE/outputs
```

### 로컬로 다운로드 (로컬 터미널에서)
```bash
scp -P <PORT> root@<IP_ADDRESS>:/workspace/outputs.zip ./
```

---

## 🧹 의존성

- Python 3.8+
- PyTorch
- torchvision
- Pillow
- numpy
- torch-fidelity
- scipy

---

## 샘플 정리 명령

실험 로그를 유지하고 FID 샘플(`fid_samples`)만 정리하려면 아래 명령을 사용합니다.

```bash
find /workspace/RUNPOD_SUITE -type d -name fid_samples -prune -exec rm -rf {} +
```

폴더는 유지하고 샘플 파일만 삭제하려면:

```bash
find /workspace/RUNPOD_SUITE -type f -path '*/fid_samples/*' -delete
```
