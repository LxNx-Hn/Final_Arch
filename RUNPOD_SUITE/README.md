# RUNPOD_SUITE (GAN-ATS Benchmark)

RunPod GPU 환경에서 실행하는 **GAN-ATS 모델 패밀리 벤치마크 스위트**.  
4개 베이스 모델(DCGAN, SNGAN, WGAN-GP, Diffusion-GAN)에 범용 ATS(적응형 온도 스케일링)를 결합한 **총 14개 모델 조합**을 다중 데이터셋 및 멀티 시드로 학습하고, FID/IS/KID 및 픽셀 공간 단위의 Precision/Recall/Diversity 등 **7가지 평가 지표**를 자동 산출합니다.

---

## 포함 모델 (총 14 조합)

모든 아키텍처는 ATS 플러그인과 결합 가능하며, `base_model` + `ats_mode` (fixed/warmup/None) 조합으로 설정됩니다.

| 베이스 모델 | ATS 모드 조합 | 특징 |
|------|------|-----------|
| `dcgan` | `dcgan` (기본), `dcgan_fixed`, `dcgan_warmup` | Radford et al. 2015 기본 구조 |
| `sngan` | `sngan` (기본), `sngan_fixed`, `sngan_warmup` | Spectral Normalization 적용 (Miyato et al.) |
| `wgan_gp` | `wgan_gp` (기본), `wgan_gp_fixed`, `wgan_gp_warmup` | Wasserstein + Gradient Penalty 적용 |
| `diffusion_gan` | `diffusion_gan` (기본), `diffusion_gan_fixed`, `diffusion_gan_warmup` | Instance noise injection 적용 |
| `baseline` | `baseline`, `ats_fixed` | (레거시 호환용) 기본 MLP 계열 |

## 포함 데이터셋

| 설정 | 데이터셋 및 목적 |
|------|----------|
| `suite_config_priority.json` | **우선 실행용**: CIFAR-10 기반 DCGAN / SNGAN 코어 성능 입증 |
| `suite_config_budget20.json` | **저비용 빠른 테스트**: MNIST, Fashion-MNIST 중심 20에폭 |
| `suite_config.json` | **Full 논문 벤치마크**: 전체 모델 및 데이터셋 장기 학습 |

## 평가 지표
| 지표 | 설명 | 방향 |
|------|------|------|
| FID | Fréchet Inception Distance | ↓ 낮을수록 좋음 |
| IS | Inception Score | ↑ 높을수록 좋음 |
| KID | Kernel Inception Distance | ↓ 낮을수록 좋음 |
| Pixel P/R | 픽셀 공간 k-NN 기반 Precision/Recall | ↑ 품질 및 다양성 직관적 평가 |
| Diversity L2 | 생성 이미지 간 L2 픽셀 다양성 | ↑ 높을수록 다양함 |
| D/G Loss | Discriminator/Generator loss | — |

---

## 빠른 시작 (RunPod 가이드)

### 1. 런팟 환경 설정 (터미널)

```bash
cd /workspace
# 로컬에서 압축한 RUNPOD_SUITE.zip 업로드 후 압축 해제
unzip RUNPOD_SUITE.zip
cd RUNPOD_SUITE
pip install -r requirements.txt
```

### 2. 우선 타겟 실험 실행 (권장 — CIFAR-10 코어 증명용)

가장 핵심이 되는 논문 테이블 작성을 위해 DCGAN/SNGAN 기반 ATS 성능을 확인합니다.

```bash
python scripts/run_suite.py --config configs/suite_config_priority.json
```

### 3. 전체 벤치마크 실행 (장시간 소요)

```bash
python scripts/run_suite.py --config configs/suite_config.json
```

---

## 실행 결과물

실행이 완료되면 아래 구조로 결과가 자동 집계됩니다:

```
outputs/
├── manifest.json                       # 전체 실행 목록
├── final_log.json                      # 전체 로그 (runs + aggregate)
├── final_montage.png                   # 모든 생성 이미지(rep.png) 합본
├── RESULTS_SUMMARY.md                  # 최종 마크다운 결과 테이블 ★ (이걸 논문에 사용)
└── runs/
    └── <model>__<dataset>__seed<N>/    # 각 실행별 폴더 (체크포인트, fid_samples 포함)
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
