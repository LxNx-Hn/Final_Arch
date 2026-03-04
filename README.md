# TDAN Proof-of-Concept (PoC)

Minimal DCGAN on MNIST with an **Adaptive Temperature Scaling (ATS)** controller.  
Trains a generator / discriminator pair and exports 10,000 PNG samples for FID evaluation.

---

## Prerequisites

- Windows 10 / 11 with **Python 3.10+** installed and on PATH.
- An internet connection (first run downloads MNIST automatically).

---

## 1 – Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 2 – Install dependencies

```powershell
pip install -r Soommang_TDAN_PoC\requirements.txt
```

---

## 3 – Train and export samples

```powershell
python Soommang_TDAN_PoC\tgan_ats.py --epochs 20 --seed 42
```

After training you will find:

| Path | Contents |
|------|----------|
| `Soommang_TDAN_PoC\runs_ats\` | Grid PNG images saved every epoch |
| `Soommang_TDAN_PoC\runs_ats\fid_samples\` | 10,000 individual PNGs `gen_00000.png` … `gen_09999.png` |
| `Soommang_TDAN_PoC\runs_ats\training_log.json` | Step-by-step T(t), S(t), losses |
| `Soommang_TDAN_PoC\runs_ats\checkpoint.pt` | Model checkpoint |

Additional flags:

```powershell
python Soommang_TDAN_PoC\tgan_ats.py --help
```

### 3b – Train Baseline (no ATS) for comparison

```powershell
python Soommang_TDAN_PoC\tgan_ats.py --epochs 20 --seed 42 --no_ats `
    --out_dir Soommang_TDAN_PoC\runs_baseline
```

### 3c – Train on Fashion-MNIST

```powershell
python Soommang_TDAN_PoC\tgan_ats.py --epochs 20 --seed 42 --dataset fashion `
    --out_dir Soommang_TDAN_PoC\runs_ats_fashion
```

---

## 4 – Evaluate FID

```powershell
python Soommang_TDAN_PoC\eval_fid.py `
    --gen_dir Soommang_TDAN_PoC\runs_ats\fid_samples `
    --limit 10000
```

The script caches the 10,000 MNIST test images under  
`Soommang_TDAN_PoC\runs_ats\mnist_test_cache\` on first run, then prints the FID score.

---

## 5 – Optional diversity metric

```powershell
python Soommang_TDAN_PoC\metrics_simple.py `
    --gen_dir Soommang_TDAN_PoC\runs_ats\fid_samples
```

Prints mean pairwise L2 diversity over a random subset of generated images.

---

## 6 – Visualise β(t) training dynamics

```powershell
# Single run
python Soommang_TDAN_PoC\plot_beta.py `
    --log_path Soommang_TDAN_PoC\runs_ats\training_log.json

# ATS vs Baseline comparison
python Soommang_TDAN_PoC\plot_beta.py `
    --log_path Soommang_TDAN_PoC\runs_ats\training_log.json `
    --compare Soommang_TDAN_PoC\runs_baseline\training_log.json
```

---

## 7 – Run full experiment suite

```powershell
# Full: 3 seeds × 2 datasets × {baseline, ATS} + τ×k sensitivity grid
python Soommang_TDAN_PoC\run_experiments.py --epochs 20

# Quick test (1 seed, no sensitivity):
python Soommang_TDAN_PoC\run_experiments.py --epochs 5 --quick

# Collect results only (after experiments have finished):
python Soommang_TDAN_PoC\run_experiments.py --collect_only
```

This produces a `results/` folder with FID scores, training logs, and an aggregated
summary table reporting mean ± std across seeds.

---

## Notes

- The discriminator outputs raw **logits** (no sigmoid); loss uses `BCEWithLogitsLoss`.
- The ATS controller monitors `S(t) = Var(D(G(z)))` and either anneals temperature or reheats it (with cooldown) to keep the training signal stable.
- See `thesis.md` for a short write-up.


참고용 답변
제대로 찾아볼게요.정리해드릴게요.

---

## 유사 논문 + Diffusion 정리

### 1. WGAN / WGAN-GP (2017) — Arjovsky et al.
**가장 고전적인 선행연구**

GAN의 학습 안정성 향상, 모드 붕괴 제거, 의미 있는 학습 곡선 제공을 목표로 2017년 제안된 GAN 변형으로, 핵심 아이디어는 손실함수를 바꾸는 것입니다. 기존 GAN의 BCE 손실 대신 Earth Mover's Distance(Wasserstein loss)를 사용해 판별자의 그래디언트 소실 문제와 모드 붕괴를 개선했고, 이후 WGAN-GP는 가중치 클리핑 대신 그래디언트 페널티로 Lipschitz 제약을 걸어 더 안정적인 학습을 이끌어냈습니다.

**TDAN과의 차이:** 손실함수 자체를 바꾸는 구조적 접근 vs TDAN은 기존 BCE 유지하면서 β(t)로 동적 제어

---

### 2. Diffusion-GAN (ICLR 2023) — Wang et al.
**Diffusion을 GAN에 결합한 대표 논문**

판별자 입력에 인스턴스 노이즈를 주입하는 방식으로 GAN 학습을 안정화하는 프레임워크로, 적응형 확산 프로세스 / 타임스텝 의존 판별자 / 생성자의 3가지 구성요소로 이루어짐. 각 확산 타임스텝에서 실제 데이터와 생성 데이터를 동일한 확산 프로세스로 노이즈 처리하고, 판별자가 각 타임스텝에서 이 둘을 구별하도록 학습합니다.

**TDAN과의 차이:** Diffusion-GAN은 데이터에 노이즈를 추가하는 방식 / TDAN은 판별자 logit 자체를 β(t)로 스케일링하는 방식 — 개입 지점이 다름

---

### 3. Denoising Diffusion GAN / DDGAN (ICLR 2022) — Xiao, Kreis, Vahdat (NVIDIA)
**Diffusion의 느린 속도를 GAN으로 보완한 논문**

Diffusion 모델의 각 디노이징 스텝을 멀티모달 조건부 GAN으로 모델링해서, 기존 Diffusion 모델 대비 CIFAR-10 기준 2000배 빠른 샘플링을 달성한 논문으로, 방향이 반대입니다 (Diffusion → 빠르게 / TDAN은 GAN → 안정적으로).

**TDAN과의 차이:** 목표 자체가 다름. 속도 개선 vs 모드붕괴 개선

---

### 4. DynGAN (IEEE TPAMI, 2024) — Luo & Yang (USTC)
**가장 직접적으로 겹치는 논문 ⚠️**

판별자 출력에 임계값을 설정해 생성자가 생성하지 못하는 붕괴 샘플을 탐지하고, 이 붕괴 샘플 기반으로 훈련 세트를 분할해 동적 조건부 모델을 학습시키는 방식입니다.

**TDAN과의 차이:**

| | DynGAN | TDAN (본 논문) |
|---|---|---|
| 감지 방법 | 고정 임계값 기반 | `Var(D(G(z)))` 실시간 분산 |
| 개입 방식 | 데이터셋 분할 후 재학습 | β(t) 동적 조절 (재가열/냉각) |
| 구조 변화 | 조건부 모델로 교체 | 기존 DCGAN 구조 유지 |

---

## 종합 지도

```
GAN 모드붕괴 해결 계보
│
├── 손실함수 교체계열
│     └── WGAN(2017) → WGAN-GP(2017)
│
├── Diffusion 결합 계열
│     ├── DDGAN (ICLR 2022) : Diffusion을 GAN으로 가속
│     └── Diffusion-GAN (ICLR 2023) : GAN 학습에 Diffusion 노이즈 주입
│
└── 판별자 출력 모니터링 계열
      ├── DynGAN (IEEE 2024) : 임계값 감지 → 데이터셋 분할
      └── TDAN [본 논문] : Var 감지 → β(t) 재가열/냉각 ← 여기
```

**결론적으로 DynGAN이 가장 가깝지만, 개입 방식이 근본적으로 다릅니다.** Related Work 섹션에서 "DynGAN은 구조적 재학습이 필요한 반면, 본 연구는 기존 구조를 유지하면서 ATS로 실시간 제어한다"고 포지셔닝하면 충분히 차별화됩니다.


1. pip install -r requirements.txt          # matplotlib 추가됨
2. python tgan_ats.py --epochs 20           # ATS 학습
3. python tgan_ats.py --epochs 20 --no_ats  # Baseline 비교
4. python plot_beta.py --log_path ... --compare ...  # 시각화
5. python run_experiments.py --epochs 20    # 전체 실험 자동화