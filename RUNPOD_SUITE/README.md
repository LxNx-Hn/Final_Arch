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

### 4단계: 백그라운드 실행 (SSH 연결이 끊겨도 유지)
GAN 학습은 시간이 오래 걸리므로 반드시 `tmux`를 사용하세요.
```bash
# 새 세션 만들기
tmux new -s gan_train

# 학습 실행 (예: 코어 실험)
python scripts/run_suite.py --config configs/suite_config_priority.json

# 세션 나오기 (학습은 계속됨): Ctrl + B 누른 후 D
# 다시 세션 들어가기: tmux attach -t gan_train
```

---

## 🛠️ 포함 모델 및 설정

| 베이스 모델 | 모드 조합 예시 | 설명 |
|------|------|------|
| `dcgan` | `dcgan`, `dcgan_fixed`, `dcgan_warmup` | 기본 구조 |
| `sngan` | `sngan`, `sngan_fixed`, `sngan_warmup` | Spectral Normalization 적용 |
| `wgan_gp` | `wgan_gp`, `wgan_gp_fixed`, `wgan_gp_warmup` | Wasserstein + Gradient Penalty |
| `diffusion_gan` | `diffusion_gan`, `diffusion_gan_fixed`, `diffusion_gan_warmup` | Diffusion-GAN 영감의 입력 노이즈 스케줄(단순화) |
| `improvedteq` | `improvedteq` | Improved Techniques 핵심 2요소 baseline (one-sided label smoothing + feature matching) |
| `dyngan` | `dyngan` | DynGAN 영감의 동적 스케일 제어 proxy (클러스터링 미포함) |

탐색용 결합 실행(부록 전용): `improvedteq_fixed`, `improvedteq_warmup`, `dyngan_fixed`, `dyngan_warmup`.
메인 비교용 3개 설정 파일에는 포함하지 않으며, `configs/suite_config_appendix.json`에서만 실행한다.

---

## 설정 파일

| 파일 | 데이터셋 | 모델군 | 시드 | 전수 조합 수 | 출력 경로 | 용도 |
|------|------|------|------|------:|------|------|
| `configs/suite_config_priority.json` | cifar10 | DCGAN/SNGAN 3-arm (6개) | 3 | 18 | `outputs_priority` | 코어 성능 빠른 확인 |
| `configs/suite_config_budget20.json` | mnist, fashion_mnist, cifar10 | 메인 모델군 (14개) | 3 | 126 | `outputs_budget20` | 중간 비용 검증 |
| `configs/suite_config.json` | mnist, fashion_mnist, cifar10, svhn, celeba, tiny_imagenet | 메인 모델군 (14개) | 3 | 252 | `outputs` | 전체 벤치마크 |
| `configs/suite_config_appendix.json` | cifar10 | 부록 결합군 (ImprovedTeq/DynGAN baseline+VFLS, 6개) | 3 | 18 | `outputs_appendix` | 부록/탐색 전용 |

참고:
- `run_suite.py`는 `dataset × model × seed` 전수 조합으로 실행한다.
- `suite_config_appendix.json` 결과는 메인 기여 표가 아니라 부록 표/분석에 사용한다.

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

## 빠른 시작

### 1) 설치

```bash
cd /workspace/RUNPOD_SUITE
pip install -r requirements.txt
```

### 2) 우선 실험 (코어)

```bash
python scripts/run_suite.py --config configs/suite_config_priority.json
```

### 3) 중간 범위 실험

```bash
python scripts/run_suite.py --config configs/suite_config_budget20.json
```

### 4) 전체 실험

```bash
python scripts/run_suite.py --config configs/suite_config.json
```

### 5) 부록 전용 결합 실험

```bash
python scripts/run_suite.py --config configs/suite_config_appendix.json
```

---

## 데이터셋 준비 주의사항

- MNIST/Fashion-MNIST/CIFAR-10은 자동 다운로드됩니다.
- Tiny-ImageNet은 수동 다운로드가 필요할 수 있습니다.
- CelebA는 원본 호스팅 제한으로 다운로드 실패가 발생할 수 있습니다.

예시(필요 시):

```bash
cd /workspace/RUNPOD_SUITE/data
wget http://cs231n.stanford.edu/tiny-imagenet-200.zip
unzip tiny-imagenet-200.zip && rm tiny-imagenet-200.zip
```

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
  "vfls_safe_zone": 1.2,
  "vfls_emergency_ratio": 0.3,

  "diffusion_noise_start": 0.2,
  "diffusion_noise_end": 0.0,

  "fid_n_samples": 10000
}
```

VFLS 키 설명:

- `vfls_tau`, `vfls_k`, `vfls_cooldown`: 분산 저하 감지/반응 조건
- `vfls_scale_down_factor`, `vfls_scale_up_factor`: 스케일 조정 강도
- `vfls_warmup_epochs`: warmup 모드에서 VFLS 활성화 지연 구간
- `vfls_baseline_steps`: 초기 분산 기준선 수집 step 수
- `vfls_safe_zone`: T decay 허용 s_norm 임계값 (비대칭 감쇠)
- `vfls_emergency_ratio`: D loss 급락 비상 브레이크 비율
- 구현 신호: 로그-분산 기반 정규화 신호를 사용해 배치 이상치 민감도를 완화함
- 구현 손실: 생성자 경로에서 로짓 스케일링과 기울기 크기 보정 항을 함께 사용함
- `label_smoothing`: 메인 3-arm 비교에서는 비활성화하여 VFLS 효과를 분리함
- `improvedteq`: Improved Techniques의 일부 핵심 설정(one-sided label smoothing + feature matching)을 사용함
- `dyngan`: DynGAN의 동적 개입 아이디어를 반영한 proxy 구현으로, 원 논문의 클러스터링 파이프라인은 포함하지 않음

---

## 단일 실행 예시

```bash
python trainers/train_gan_family.py \
  --config configs/suite_config_budget20.json \
  --dataset mnist \
  --model dcgan_warmup \
  --seed 42 \
  --out_dir ./outputs_test/dcgan_warmup__mnist__seed42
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

## 🧹 데이터셋 준비 주의사항

- Python 3.8+
- PyTorch
- torchvision
- Pillow
- numpy
- torch-fidelity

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
