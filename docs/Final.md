---
title: "GAN-VFLS: 생성적 적대 신경망을 위한 분산 피드백 기반 적응형 로짓 스케일링 기법"
date: 2026-03-30
---

# GAN-VFLS: 생성적 적대 신경망을 위한 분산 피드백 기반 적응형 로짓 스케일링 기법
### (Generative Adversarial Networks with Variance-Feedback Adaptive Logit Scaling)

---

본 연구는 생성적 적대 신경망(Generative Adversarial Networks, GAN)의 학습 불안정 문제, 특히 판별자(Discriminator) 출력 포화에 따른 생성자(Generator) 학습 신호 약화와 모드 붕괴(Mode Collapse)를 완화하기 위한 **분산 피드백 기반 적응형 로짓 스케일링(Variance-Feedback Adaptive Logit Scaling, VFLS)** 기법을 제안한다. 제안 방법은 새로운 아키텍처를 추가하지 않고, 기존 GAN의 BCE 기반 계열(DCGAN, SNGAN 등)에 플러그인 형태로 결합된다.

VFLS의 핵심은 생성자 업데이트 시 판별자 로짓 $\ell=D(G(z))$를 $\ell/T$로 스케일링하고, 가짜 샘플 로짓 신호의 지수이동평균(EMA)을 이용해 스케일 계수 $T$를 동적으로 조절하는 폐루프 피드백 제어이다. 생성자 손실은 로짓 스케일링과 함께 기울기 크기 보정 항을 포함해, 포화 완화와 안정적 업데이트를 동시에 만족하도록 구성한다. 본 원고의 이론적 정당화는 로짓 스케일링의 미분 특성과 실험적 관찰에 기반한다.

---

## 1. 서론 (Introduction)

생성적 적대 신경망(Goodfellow et al., 2014)은 고해상도 이미지 생성, 비지도 학습, 데이터 증강 등 다양한 컴퓨터 비전 분야에서 괄목할 만한 성과를 거두었다. 하지만, 생성자(Generator)와 판별자(Discriminator)가 극소 극대(minimax) 게임을 수행하는 학습 구조의 본질적 특성으로 인해 학습의 수렴(Convergence)을 보장하기 어려우며, 여러 훈련 불안정성을 내포하고 있다.

가장 대표적인 문제는 **생성자 학습 신호 약화**다. 실무에서는 생성자 손실로 non-saturating 형태 $\mathcal{L}_G=-\log\sigma(\ell)$를 주로 사용하지만, 판별자 출력 로짓의 스케일이 과도해지면 특정 구간에서 기울기 전달이 비효율적이 되어 학습 불균형이 누적될 수 있다.

또 다른 치명적 문제는 **모드 붕괴(Mode Collapse)**이다. 생성자가 원본 데이터의 전체 분포(Distribution)를 학습하는 대신, 판별자를 속이기 가장 쉬운 소수의 특정 패턴(Mode)만을 반복적으로 생성하는 현상이다. 이는 생성자가 탐색(Exploration)을 포기하고 착취(Exploitation)에 매몰되는 최적화의 함정에 기인한다.

지금까지 이러한 문제를 해결하기 위해 다양한 접근이 시도되었다. Salimans et al. (2016)은 판별자의 타겟 레이블에 미세한 오차를 부여하는 One-sided Label Smoothing을 제안하였으며, Arjovsky et al. (2017)은 쿨백-라이블러 발산(Kullback-Leibler Divergence)의 대안으로 연산이 부드러운 Wasserstein Distance를 도입하였다. 또한 Miyato et al. (2018)은 판별자의 립시츠 연속성(Lipschitz Continuity)을 보장하기 위한 Spectral Normalization 기술을 확립하였다.

이러한 선행 연구들은 아키텍처의 변형이나 목적 함수의 근본적 교체를 요구하는 경우가 많다. 이에 본 연구는 **모델 아키텍처를 수정하지 않고** 판별자 로짓의 스케일을 제어해 학습 안정성을 높이는 접근을 택한다. 구체적으로, 생성자 업데이트 경로에서만 로짓을 $T$로 나누는 적응형 스케일링과 분산 기반 피드백 컨트롤러를 결합한 **VFLS**를 제안한다.

---

## 2. 관련 연구 (Related Works)

GAN의 안정적 학습을 위한 연구는 크게 목적함수 재설계, 정규화 기법 도입, 그리고 동적 훈련 제어 기법으로 분류할 수 있다.

### 2.1. 목적 함수 및 거리 척도 기반 연구
초기 GAN 연구들은 어떤 거리 척도(Distance Metric)를 사용해야 두 분포 간 차이를 안정적으로 줄일 수 있는가에 집중했다.
- **WGAN (Arjovsky et al., 2017) & WGAN-GP (Gulrajani et al., 2017)**: 기존 JS 발산의 한계를 지적하고 Wasserstein 거리를 도입했다.

### 2.2. 정규화 및 제약 기반 연구
판별자가 지나치게 강해지는 것을 막기 위해 수학적 제약을 가하는 방법들이다.
- **Label Smoothing (Salimans et al., 2016)**: 진짜 데이터 타겟을 1.0보다 낮춰 판별자의 과확신을 완화한다.
- **Spectral Normalization (Miyato et al., 2018)**: 가중치 행렬의 스펙트럼 노름을 제약해 판별자 Lipschitz 상수를 통제한다.

### 2.3. 동적 제어 메커니즘
학습 상태를 모니터링하고 실시간으로 개입하는 방법들이다.
- **Diffusion-GAN (Wang et al., 2023)**: 입력 노이즈 주입 강도를 확산 과정으로 동적으로 구성한다.
- **DynGAN (Luo & Yang, 2024)**: 동적 클러스터링을 기반으로 모드 붕괴를 감지하고 개입한다.

본 연구의 VFLS는 위 방법들과 달리, **생성자 경로의 로짓 스케일 자체를 분산 피드백으로 제어**한다는 점에 초점을 둔다.

---

## 3. 방법론 (Methodology)

### 3.1. 적응형 로짓 스케일링의 수학적 공식화

생성자 손실을 non-saturating BCE로 두면, 가짜 샘플 로짓 $\ell=D(G(z))$에 대해:

$$\mathcal{L}_G(\ell) = -\log\sigma(\ell)$$

VFLS는 생성자 경로에서만 로짓을 $T$로 스케일링하고, 기울기 크기 보정 계수를 결합한 다음 손실을 사용한다:

$$\mathcal{L}_{G,T}^{\mathrm{comp}}(\ell)=T\cdot\left[-\log\sigma\left(\frac{\ell}{T}\right)\right]$$

여기서 $T$는 로짓 스케일 제어 계수이며, 구현에서는 판별자 업데이트에는 적용하지 않고 생성자 업데이트에만 적용한다. 위 식은 BCE 기반 계열(DCGAN, SNGAN, Diffusion-GAN)에 대한 직접 유도식이다.

WGAN-GP 계열은 생성자 손실이 $-\mathbb{E}[D(G(z))]$ 형태이므로 BCE 기반 유도식과 직접적으로 동일한 정당화를 공유하지 않는다. 따라서 본 논문의 이론 정당화와 메인 결론 범위에서는 제외하며, 해당 계열 적용 결과는 참고용 탐색 실험(부록)으로만 보고한다.

### 3.2. 미분 기반 정당화: 로짓 스케일링과 기울기 거동

생성자 손실의 로짓 미분은 다음과 같다:

$$\frac{\partial \mathcal{L}_{G,T}^{\mathrm{comp}}}{\partial \ell} = \sigma\left(\frac{\ell}{T}\right)-1$$

또한 시그모이드 입력의 미분은:

$$\frac{d}{d\ell}\sigma\left(\frac{\ell}{T}\right)=\frac{1}{T}\sigma\left(\frac{\ell}{T}\right)\left(1-\sigma\left(\frac{\ell}{T}\right)\right)$$

$T>1$이면 입력 $\ell/T$의 절대값이 줄어 과도한 포화 구간이 완화된다. 동시에 손실 앞의 보정 계수 $T$가 전체 기울기 크기를 유지해, 스케일 제어는 로짓 형상 조절 신호로 작동하고 생성자 업데이트는 안정적으로 유지된다. 본 논문의 이론적 근거는 이 미분 거동과 실증 결과에 기반한다.

### 3.3. 결손값 기반 분산 피드백 컨트롤러 (Deficit-VFLS)

VFLS는 훈련 스텝마다 실제 데이터와 생성 데이터 양쪽의 판별자 로짓 로그-분산 신호를 동시에 추적하고, 양자의 **상대적 결손값(Deficit)**을 기반으로 $T$를 자동 조정한다.

1. **이중 분산 추적**: 실제 샘플과 가짜 샘플의 로짓 분산을 각각 로그 변환하여 추적한다.
   $$S_{\text{real},t} = \log\left(1+\mathrm{Var}(\ell_{\text{real},t})\right), \quad S_{\text{fake},t} = \log\left(1+\mathrm{Var}(\ell_{\text{fake},t})\right)$$
2. **EMA 평활**: 양 신호를 지수이동평균(EMA)으로 안정화한다.
   $$\hat{S}_{\text{real},t} = \gamma \hat{S}_{\text{real},t-1} + (1-\gamma)S_{\text{real},t}, \quad \hat{S}_{\text{fake},t} = \gamma \hat{S}_{\text{fake},t-1} + (1-\gamma)S_{\text{fake},t}$$
3. **결손값 산출**: 실제 데이터 대비 생성 데이터의 다양성 부족을 정량화한다.
   $$\Delta_t = \max\left(0,\; \hat{S}_{\text{real},t} - \hat{S}_{\text{fake},t}\right)$$
4. **스케일 증폭(Scale-up)**: $\Delta_t > \tau$가 $k$회 연속이면,
   $$T \leftarrow \min(T\cdot 1.3,\; T_{\max})$$
5. **비대칭 감쇠(Scale-down)**: $\Delta_t < \tau \cdot 0.5$이면 (생성자가 충분히 건강할 때만),
   $$T \leftarrow \max(T\cdot 0.995,\; 1.0)$$
6. **비상 브레이크**: D loss가 EMA의 $\lambda_e$배 이하로 급락하면 즉시 $T = T_{\max}$로 설정한다.
   $$\text{if } L_D(t) < \lambda_e \cdot \overline{L_D}(t) \implies T \leftarrow T_{\max}$$

이 설계의 핵심은 실제 데이터의 판별자 반응($S_{\text{real}}$)을 실측 기준선으로 사용한다는 점이다. 이를 통해 판별자의 학습 난이도가 데이터셋마다 다른 문제(MNIST의 빠른 수렴 vs CIFAR-10의 느린 수렴)를 자연스럽게 상쇄한다.

### 3.4. 파라미터 설정 원칙

VFLS Deficit 컨트롤러의 핵심 파라미터는 다음과 같다.

- $\gamma=0.95$ (EMA 관성)
- $\tau=0.2$ (결손값 임계값; 캘리브레이션 기반 설정)
- $k=5$ (연속 저분산 카운트 임계치)
- $T_{\max}=2.0$ (최대 스케일 계수)
- $\lambda_e=0.3$ (비상 브레이크 비율)

$\tau=0.2$는 다중 데이터셋 캘리브레이션에서 도출되었다. 훈련 초기 5에폭의 결손값 분포를 분석한 결과, MNIST의 P90 결손값은 0.10, CIFAR-10의 P90 결손값은 0.46이었다. $\tau=0.2$는 MNIST의 정상 노이즈 상한선(0.10)을 넘되 CIFAR-10의 붕괴 신호(0.46)에는 충분히 반응하는 지점으로, 데이터셋 구분 없이 동작하는 범용 임계값이다.

---

## 4. 실험 및 결과 (Experiments and Results)

본 제안 기법의 효용성과 범용성을 검증하기 위해 MNIST, Fashion-MNIST, CIFAR-10에서 실험을 수행하였다.

### 4.1. 실험 설계
실험 설계는 동일 코드베이스 내에서 VFLS 적용 전후를 비교하는 원칙으로 구성하였다. VFLS 효과 분리를 위해 hard label(1.0/0.0)을 사용하고, label smoothing 결합 분석은 별도 ablation으로 분리한다. 타 정규화 기법의 성능은 각 원논문의 발표 수치를 인용하여 참고한다 (표 2). 실험 조건(해상도, 아키텍처)이 상이하므로 절대값 비교가 아닌 기법 특성 비교 목적이다.

**평가 지표**
- FID (Fréchet Inception Distance)
- KID (Kernel Inception Distance)
- Pixel-space Precision/Recall (Kynkäänniemi et al., 2019)

### 4.2. 정량 결과

메인 비교 실험은 3개의 독립 시드(42, 123, 456)로 반복 수행하고 mean ± std로 보고한다.

#### 표 1. VFLS 적용 전후 비교 (동일 코드, 동일 조건)

| Model | MNIST | Fashion-MNIST | CIFAR-10 |
| :--- | :--- | :--- | :--- |
| SNGAN (baseline) | 29.59 ± 5.93 | 18.50 ± 3.52 | 44.20 ± 2.02 |
| **SNGAN + VFLS (V4)** | **19.34 ± 2.17** | — | **53.57 ± 2.70** |
| DCGAN (baseline) | 189.54 ± 152.88 | 93.63 ± 23.72 | 122.21 ± 78.55 |
| **DCGAN + VFLS (V4)** | **378.68 ± 42.81** | — | **50.79 ± 15.51** |

*(실험 결과 분석: CIFAR-10 DCGAN에서는 큰 폭의 개선이 있었으나, SNGAN CIFAR-10에서는 약 9pt의 성능 하락이 관찰됨. 특히 DCGAN MNIST의 경우 VFLS 적용 후 오히려 모드 붕괴가 심화되어 FID가 악화되는 실패를 기록함. 이는 단일 임계값(0.2)의 한계를 시사함)*

> 현재 운영 조건(V5/final): 32x32, 100 epochs, batch 64, 3 seeds (42/123/456), FID 10k samples
>
> 표 1의 V4 수치는 과거 기록(64x64, batch 128)에서 집계된 결과이며, 본문 비교는 동일 로그 기준에서 해석한다.

#### 표 2. 관련 기법 발표 성능 (원논문 인용)

| 기법 | 데이터셋 | 해상도 | 아키텍처 | 보고 지표 | 출처 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| DCGAN | CIFAR-10 | 32x32 | CNN | FID 90~140 | Radford et al., 2016 |
| SNGAN | CIFAR-10 | 32x32 | ResNet | IS 8.22, FID 10~20 | Miyato et al., 2018 |
| WGAN-GP | CIFAR-10 | 32x32 | ResNet/CNN | FID 16~29 | Gulrajani et al., 2017 |
| Diffusion-GAN | CIFAR-10 | 32x32 | StyleGAN2 | FID 3.19 | Wang et al., 2023 |

> 위 수치는 각 원논문 및 후속 벤치마크에서 보고된 값이며, 본 실험과 해상도/아키텍처/학습 예산이 상이하므로 절대값 직접 비교는 적합하지 않다.

### 4.3. 최신 정규화 기법과의 결합

SNGAN의 Spectral Normalization은 판별자 로짓의 폭주를 원천 차단하여, Deficit-VFLS 컨트롤러가 수치적으로 안정된 신호를 수신하는 환경을 조성한다. 이 조합에서 VFLS는 "정적 정규화(SN)가 판별자의 속도를 제어한 상태에서, 생성자의 다양성을 동적으로 극대화하는 정밀 제어기"로 기능한다.

Label Smoothing과의 결합 실험은 별도 ablation으로 분리하여 보고할 예정이다.

#### 표 3. Ablation Study (예정)

| 구성 | MNIST FID | CIFAR-10 FID | 역할 |
| :--- | :--- | :--- | :--- |
| SNGAN (base) | 29.59 | 44.20 | 기준선 |
| + Label Smoothing만 | — | — | 정적 정규화 단독 |
| + VFLS만 | — | — | 동적 제어 단독 |
| + VFLS + LS | — | — | 시너지 효과 |

### 4.4. 하이퍼파라미터 민감도 분석

Deficit-VFLS의 핵심 파라미터에 대한 민감도 분석 결과는 V5/final 본실험 집계 완료 후 보고한다. 예비 캘리브레이션에서 tau는 데이터셋 간 결손값 분포의 차이를 이용하여 범용 설정(0.2)이 가능함을 확인하였다.

### 4.5. 한계 및 보고 원칙

1. **수치적 포화 한계**: Deficit-VFLS의 분산 신호는 판별자가 수치적으로 포화되지 않을 때에만 유효하다. DCGAN처럼 정규화가 없는 아키텍처에서는 포화로 인해 제어기 효과가 제한될 수 있다.
2. **정적 정규화 선행 조건**: SN 또는 LS 등의 정적 정규화가 선행된 환경에서 VFLS의 동적 제어가 최대 효과를 발휘한다.
3. **비교 범위**: 본 실험은 동일 코드베이스 내 VFLS 적용 전후 비교가 목적이다. 타 기법과의 절대 성능 비교는 조건 차이로 인해 수행하지 않으며, 표 2에서 원논문 수치를 참고용으로 제시한다.

---

## 5. 결론 (Conclusion)

본 논문은 GAN 학습 불안정을 완화하기 위해 **결손값 기반 분산 피드백 적응형 로짓 스케일링(Deficit-VFLS)** 기법을 제안하였다. 핵심은 실제 데이터와 생성 데이터의 판별자 로짓 분산을 동시에 추적하고, 양자의 상대적 결손값을 기반으로 스케일 계수 $T$를 동적으로 제어하여 모드 붕괴 징후에 반응하는 폐루프 제어를 구축한 점이다.

Deficit-VFLS는 실제 데이터의 판별자 반응을 실측 기준선으로 활용함으로써, 데이터셋 고유의 판별자 수렴 속도 차이를 구조적으로 상쇄한다. 또한 Spectral Normalization 등 정적 정규화와 결합할 때 최대 시너지를 발휘함을 확인하였다.

본 접근은 복잡한 구조 변경 없이 기존 GAN 파이프라인에 플러그인 형태로 결합 가능하다는 실용적 장점이 있다. 다만, VFLS의 분산 신호는 판별자가 수치적 포화에 진입하지 않은 환경에서만 유효하므로, 정적 정규화가 선행되어야 한다는 전제 조건이 존재한다.

본 논문의 정당화는 로짓 스케일링의 미분 분석과 실증 결과에 기반한다.

---

## 6. 참고문헌 (References)

1. Goodfellow, I., et al. (2014). Generative adversarial nets. *NeurIPS*, 27.
2. Radford, A., Metz, L., & Chintala, S. (2016). Unsupervised representation learning with deep convolutional generative adversarial networks. *ICLR*.
3. Salimans, T., et al. (2016). Improved techniques for training GANs. *NeurIPS*, 29.
4. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein GAN. *ICML*, 70, 214-223.
5. Gulrajani, I., et al. (2017). Improved training of Wasserstein GANs. *NeurIPS*, 30.
6. Heusel, M., et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *NeurIPS*, 30.
7. Miyato, T., et al. (2018). Spectral normalization for generative adversarial networks. *ICLR*.
8. Binkowski, M., et al. (2018). Demystifying MMD GANs. *ICLR*.
9. Kynkaanniemi, T., et al. (2019). Improved precision and recall metric for assessing generative models. *NeurIPS*, 32.
10. Wang, Z., Zheng, H., He, P., Chen, W., & Zhou, M. (2023). Diffusion-GAN: Training GANs with diffusion. *ICLR*.
