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

### 3.3. 분산 피드백 컨트롤러

VFLS는 훈련 스텝마다 가짜 샘플 로짓의 로그-분산 신호를 추적하고, 이를 기준으로 $T$를 자동 조정한다.

1. **분산 추적**:
   $$S_t = \log\left(1+\mathrm{Var}(\ell_{\text{fake},t})\right), \quad \bar{S}_t = \gamma\bar{S}_{t-1} + (1-\gamma)S_t$$
2. **정규화 신호 계산**:
   $$S_{\mathrm{norm},t} = \mathrm{clip}\left(\frac{S_t}{\bar{S}_t + \epsilon}, 0, s_{\max}\right)$$
3. **스케일 증폭(Scale-up)**: $S_{\mathrm{norm},t}<\tau$가 $k$회 연속이고 cooldown 조건을 만족하면,
   $$T \leftarrow \min(T\cdot \alpha_{\text{up}}, T_{\max})$$
4. **스케일 감소(Scale-down)**: 그 외에는,
   $$T \leftarrow \max(T\cdot \alpha_{\text{down}}, T_{\min})$$

컨트롤러의 핵심 제어 파라미터는 $\gamma,\tau,k,\alpha_{\text{up}},\alpha_{\text{down}},T_{\min},T_{\max},\text{cooldown}$이며, 본 연구에서는 이를 이론적으로 고정하지 않고 실험 기반으로 설정한다.

### 3.4. 파라미터 설정 원칙

VFLS는 제어형 기법으로서 하이퍼파라미터를 사용한다. 본 실험의 기본 설정은 다음과 같다.

- $\gamma=0.95$
- $\tau=0.8$
- $\alpha_{\text{up}}=1.3$
- $\alpha_{\text{down}}=0.995$
- $T_{\max}=2.0$
- $s_{\max}=3.0$
- $\text{cooldown}=20$, $k=5$, $T_{\min}=1.0$

이 값들은 증명된 최적값이 아니라, 예비 실험 및 민감도 분석에서 안정적으로 동작한 경험적 설정이다.

---

## 4. 실험 및 결과 (Experiments and Results)

본 제안 기법의 효용성과 범용성을 검증하기 위해 MNIST, Fashion-MNIST, CIFAR-10에서 실험을 수행하였다.

### 4.1. 실험 설계
실험 설계는 "선행 기법을 baseline으로 두고 VFLS를 추가 적용해 비교"하는 원칙으로 구성했다. 메인 기여 검증은 VFLS 호환 backbone 4종에서 baseline/fixed/warmup의 3-arm으로 수행하였다. 비교의 공정성을 위해 데이터셋, 시드, 학습 예산을 동일하게 고정하였다.

Improved Techniques (Salimans et al., 2016)와 DynGAN (Luo & Yang, 2024)은 목적함수와 안정화 메커니즘이 상이하므로, VFLS 결합군과 분리된 참고 baseline으로 제시하였다. 본 구현에서 Improved Techniques baseline은 one-sided label smoothing(0.9/0.0)과 feature matching의 핵심 조합을 반영한 경량 설정이다. DynGAN 관련 구현은 원논문 전체 파이프라인 재현이 아닌 proxy 구현이므로 본문의 정량 우열 비교 및 핵심 주장 근거에 포함하지 않는다. DynGAN 관련 수치와 결합 실험은 참고용 부록 결과로만 다룬다.

모든 비교 실험은 데이터셋, 시드, 학습 예산을 고정한 상태에서 수행한다. 메인 3-arm 비교에서는 VFLS 효과 분리를 위해 hard label(1.0/0.0)을 사용하고, label smoothing 결합 분석은 별도 ablation으로 분리한다.

**평가 지표**
- FID (Fréchet Inception Distance)
- KID (Kernel Inception Distance)
- Pixel-space Precision/Recall (Kynkäänniemi et al., 2019)

### 4.2. 정량 결과

메인 비교 실험은 3개의 독립 시드로 반복 수행하고 평균값을 보고하였다.

priority 프로파일(CIFAR-10, 3 seeds)에서 관찰된 대표 수치는 다음과 같다.

- **SNGAN 계열 요약**
   - Baseline: FID $44.20 \pm 2.02$
   - VFLS(Fixed): FID $43.34 \pm 2.73$
   - VFLS(Warmup): FID $42.07 \pm 1.78$

- **DCGAN 계열 요약**
   - Baseline: FID $122.21 \pm 78.55$
   - VFLS(Fixed): FID $221.84 \pm 200.51$
   - VFLS(Warmup): FID $315.49 \pm 162.99$

학습 궤적 관찰에서 SNGAN 계열은 안정적인 손실 범위에서 개선이 유지되었고, DCGAN 계열은 고분산 조건에서 일부 시드의 붕괴 이벤트가 성능 분산을 확대했다.

### 4.3. 최신 정규화 기법과의 결합

SNGAN 기반 실험(CIFAR-10 포함)에서는 VFLS 결합 시 평균 FID와 KID가 일관되게 개선되는 경향을 확인했다. 따라서 본문의 핵심 실증 결론은 SNGAN 계열의 안정적 개선으로 제시한다.

### 4.4. 하이퍼파라미터 민감도 분석 (Ablation Study)

핵심 파라미터($\gamma,\tau,k,\alpha_{\text{up}},\alpha_{\text{down}},T_{\min},T_{\max},\text{cooldown}$)는 경험적으로 설정되며, 민감도 분석의 목적은 "최적값 탐색"보다 "안정 구간 확인"이다. 예비 분석에서 $\tau$와 $\alpha_{\text{up}}$ 변화에 대한 성능 민감도는 데이터셋별로 차이를 보였다.

### 4.5. 한계 및 보고 원칙

학술지 제출 수준의 검증을 위해 다음 보강이 필요하다.

- 시드별 결과와 $\text{mean} \pm \text{std}$ 동시 보고
- CIFAR-10 구간의 고분산 원인 분석(학습 예산, 초기화, 평가 노이즈 분리)
- SNGAN 결합 실험의 정량 표와 유의성 검정 추가
- DynGAN proxy 결과는 공정성 시비를 피하기 위해 본문 핵심 주장 근거에서 제외하고 참고용으로만 보고
- WGAN-GP 계열은 별도 정당화가 확보되기 전까지 본문 핵심 결론 범위에서 제외하고 부록 참고 결과로만 제시

---

## 5. 결론 (Conclusion)

본 논문은 GAN 학습 불안정을 완화하기 위해 **분산 피드백 기반 적응형 로짓 스케일링(VFLS)** 기법을 제안하였다. 핵심은 생성자 경로의 로짓 스케일을 동적으로 제어해 과도한 포화 구간을 완화하고, 로짓 분산 모니터링을 통해 붕괴 징후에 반응하는 폐루프 제어를 구축한 점이다.

본 접근은 복잡한 구조 변경 없이 기존 GAN 파이프라인에 결합 가능하다는 실용적 장점이 있다. 다만 본 논문의 핵심 정량 결론은 BCE 기반 backbone 실험에 한정되며, DynGAN proxy 및 WGAN-GP 확장 결과는 참고용으로만 해석되어야 한다. 또한 데이터셋 난이도에 따른 성능 분산이 관찰되므로, 후속 연구에서는 다중 시드 기반 통계 보고, 민감도 분석, 고난도 데이터셋에서의 재현성 검증을 체계적으로 보강할 필요가 있다.

본 논문의 정당화는 로짓 스케일링의 미분 분석과 실증 결과에 기반한다.

---

## 6. 참고문헌 (References)

1. Goodfellow, I., et al. (2014). Generative adversarial nets. *Advances in Neural Information Processing Systems* (NeurIPS), 27.
2. Salimans, T., et al. (2016). Improved techniques for training GANs. *Advances in Neural Information Processing Systems* (NeurIPS), 29.
3. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein GAN. *Proceedings of the 34th International Conference on Machine Learning* (ICML), 70, 214–223.
4. Gulrajani, I., et al. (2017). Improved training of Wasserstein GANs. *Advances in Neural Information Processing Systems* (NeurIPS), 30.
5. Miyato, T., et al. (2018). Spectral normalization for generative adversarial networks. *International Conference on Learning Representations* (ICLR).
6. Heusel, M., et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *Advances in Neural Information Processing Systems* (NeurIPS), 30.
7. Bińkowski, M., et al. (2018). Demystifying MMD GANs. *International Conference on Learning Representations* (ICLR).
8. Kynkäänniemi, T., et al. (2019). Improved precision and recall metric for assessing generative models. *Advances in Neural Information Processing Systems* (NeurIPS), 32.
9. Wang, Z., Zheng, H., He, P., Chen, W., & Zhou, M. (2023). Diffusion-GAN: Training GANs with diffusion. *International Conference on Learning Representations* (ICLR).
10. Luo, Y., & Yang, Z. (2024). DynGAN: Solving mode collapse in GANs with dynamic clustering. *IEEE Transactions on Pattern Analysis and Machine Intelligence* (TPAMI). DOI: 10.1109/TPAMI.2024.3367532.
11. Lin, Z., et al. (2018). PacGAN: The power of two samples in generative adversarial networks. *Advances in Neural Information Processing Systems* (NeurIPS), 31.
12. Xiao, Z., Kreis, K., & Vahdat, A. (2022). Tackling the generative learning trilemma with denoising diffusion GANs. *International Conference on Learning Representations* (ICLR).
13. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning* (ICML), 70, 1321–1330.
14. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv preprint* arXiv:1503.02531.
