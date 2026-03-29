# RUNPOD_SUITE

RunPod GPU 환경에서 실행하는 **GAN 모델 패밀리 벤치마크 스위트**.  
9개 모델 × 최대 6개 데이터셋 × 다중 시드로 학습 후, FID/IS/KID/Precision/Recall/Diversity 등 **7가지 평가 지표**를 자동 산출합니다.

---

## 포함 모델 (9개)

| 모델 | 논문 | 핵심 특징 |
|------|------|-----------|
| `tdan_baseline` | (자체) | 순수 기본 GAN (= DCGAN), ATS 없음 |
| `tdan_fixed` | (자체) | label smoothing + **ATS** (cooldown 포함) |
| `tdan_warmup` | (자체) | label smoothing + ATS (warmup 후 활성화) |
| `dcgan` | Radford et al. 2015 | 순수 BCE, label smoothing 없음 |
| `wgan_gp` | Gulrajani et al. 2017 | Wasserstein + GP, LayerNorm D, n_critic=5 |
| `sngan` | Miyato et al. 2018 | Spectral Normalization (D에서 BN 제거) |
| `diffusion_gan` | Wang et al. 2023 | Instance noise injection (sigma 선형 감소) |
| `dyngan` | DynGAN (TPAMI 2024) | 붕괴 감지 기반 dynamic temperature (T_max=3.0) |
| `improvedteq` | Salimans et al. 2016 | **Feature Matching** G loss + one-sided label smoothing |

## 포함 데이터셋

| 설정 | 데이터셋 |
|------|----------|
| budget20 (저비용) | MNIST, Fashion-MNIST, CIFAR-10 |
| full (전체) | MNIST, Fashion-MNIST, CIFAR-10, SVHN, CelebA, Tiny-ImageNet |

## 평가 지표

| 지표 | 설명 | 방향 |
|------|------|------|
| FID | Fréchet Inception Distance | ↓ lower = better |
| IS | Inception Score | ↑ higher = better |
| KID | Kernel Inception Distance | ↓ lower = better |
| Precision | 생성 품질 (fidelity) | ↑ higher = better |
| Recall | 생성 다양성 (coverage) | ↑ higher = better |
| Diversity L2 | Mean pairwise L2 distance | ↑ higher = more diverse |
| D/G Loss | Discriminator/Generator 최종 loss | — |

---

## 빠른 시작

### 1. RunPod 환경 설정

```bash
# RunPod 터미널에서
cd /workspace
git clone <repo_url> Final_Arch   # 또는 파일 업로드
cd Final_Arch/RUNPOD_SUITE
pip install -r requirements.txt
```

### 2. 저비용 초안 실행 (권장 — 약 20분)

20 epoch, seed 1개, 데이터셋 3개만 실행합니다.

```bash
python scripts/run_suite.py --config configs/suite_config_budget20.json
```

### 3. 전체 벤치마크 실행 (약 3~6시간)

40 epoch, seed 3개, 데이터셋 6개 전체 실행합니다.

```bash
python scripts/run_suite.py --config configs/suite_config.json
```

### 4. 빠른 테스트 실행 (디버깅용)

첫 번째 데이터셋/모델/시드만 실행합니다.

```bash
python scripts/run_suite.py --config configs/suite_config_budget20.json --quick
```

### 5. 자동 실행 스크립트 (RunPod 시작 시 자동 실행)

```bash
bash scripts/runpod_start.sh
```

---

## 디렉토리 구조

```
RUNPOD_SUITE/
├── configs/
│   ├── suite_config.json            # 전체 벤치마크 설정
│   └── suite_config_budget20.json   # 저비용 초안 설정
├── trainers/
│   └── train_gan_family.py          # 9개 모델 학습 + 메트릭 계산
├── scripts/
│   ├── run_suite.py                 # 전체 스위트 실행 오케스트레이터
│   ├── aggregate_outputs.py         # 결과 집계 + 리포트 생성
│   └── runpod_start.sh              # RunPod 자동 실행 스크립트
├── requirements.txt
└── README.md
```

## 실행 결과물

실행 완료 후 아래 구조로 결과가 생성됩니다:

```
outputs_budget20/                       # (또는 outputs/)
├── manifest.json                       # 전체 실행 목록
├── final_log.json                      # 전체 로그 (runs + aggregate)
├── final_montage.png                   # 모든 rep.png 합본 이미지
├── RESULTS_SUMMARY.md                  # 마크다운 결과 테이블 ★
└── runs/
    └── <model>__<dataset>__seed<N>/    # 각 실행별 폴더
        ├── rep.png                     # 8×8 생성 이미지 그리드
        ├── run_log.json                # 최종 loss + 전체 메트릭
        ├── training_steps.json         # 매 step D/G loss, T, S_ema
        └── fid_samples/                # FID 계산용 10,000장 PNG
            ├── gen_00000.png
            ├── ...
            └── gen_09999.png
```

### RESULTS_SUMMARY.md 예시

```
| Model | Dataset | n | D loss | G loss | FID↓ | IS↑ | KID↓ | Prec↑ | Recall↑ | Diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tdan_warmup | mnist | 1 | 0.6519 | 1.0763 | 85.23 | 2.31 | 0.0412 | 0.7123 | 0.4521 | 1532.10 |
| ...
```

---

## 설정 파일 주요 파라미터

```jsonc
{
  // 기본 설정
  "epochs": 20,              // 학습 에폭 수
  "batch_size": 128,
  "image_size": 64,
  "seeds": [42],             // 반복 실험용 시드 목록

  // WGAN-GP (Gulrajani 2017)
  "wgan_gp_lambda": 10.0,    // Gradient Penalty 계수
  "wgan_n_critic": 5,        // critic 업데이트 횟수/generator step

  // Label Smoothing
  "label_smoothing": {
    "enabled": true,
    "real": 0.9,              // tdan_baseline/fixed/warmup에 적용
    "fake": 0.1
  },

  // ATS (Adaptive Temperature Scaling)
  "ats_tau": 0.8,             // 분산 임계값 (S_norm < τ → reheat)
  "ats_k": 5,                 // 연속 low-variance step 수
  "ats_cooldown": 20,         // reheat 간 최소 간격
  "ats_anneal_factor": 0.995, // 냉각 계수
  "ats_reheat_factor": 1.3,   // 가열 배수
  "ats_warmup_epochs": 5,     // tdan_warmup 전용 워밍업 에폭

  // Diffusion GAN
  "diffusion_noise_start": 0.2,
  "diffusion_noise_end": 0.0,

  // DynGAN
  "dyngan_init_temperature": 1.0,

  // FID 계산
  "fid_n_samples": 10000     // FID/IS/KID 계산용 샘플 수
}
```

---

## 개별 모델 단독 실행

특정 모델/데이터셋만 학습하려면:

```bash
python trainers/train_gan_family.py \
  --config configs/suite_config_budget20.json \
  --dataset mnist \
  --model tdan_warmup \
  --seed 42 \
  --out_dir ./outputs_test/tdan_warmup__mnist__seed42
```

---

## 결과 재집계 (학습 없이)

이미 학습된 결과만 다시 집계하려면:

```bash
python scripts/aggregate_outputs.py \
  --config configs/suite_config_budget20.json \
  --manifest outputs_budget20/manifest.json
```

---

## 의존성

- Python 3.8+
- PyTorch (GPU 권장)
- torchvision
- Pillow
- numpy
- **torch-fidelity** (FID/IS/KID/Precision/Recall 계산)

```bash
pip install -r requirements.txt
```

---

## 논문 참조

| 모델 | 논문 |
|------|------|
| DCGAN | Radford et al., "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks", 2015 |
| WGAN-GP | Gulrajani et al., "Improved Training of Wasserstein GANs", NeurIPS 2017 |
| SNGAN | Miyato et al., "Spectral Normalization for Generative Adversarial Networks", ICLR 2018 |
| Diffusion-GAN | Wang et al., "Diffusion-GAN: Training GANs with Diffusion", ICLR 2023 |
| DynGAN | "DynGAN: Solving Mode Collapse with Dynamic Clustering", IEEE TPAMI 2024 |
| Improved Techniques | Salimans et al., "Improved Techniques for Training GANs", NeurIPS 2016 |
