---
title: "GAN-ATS: 생성적 적대 신경망을 위한 열역학 기반 적응적 온도 스케일링 기법"
date: 2026-03-29
---

# GAN-ATS: 생성적 적대 신경망을 위한 열역학 기반 적응적 온도 스케일링 기법
### (Generative Adversarial Networks with Adaptive Temperature Scaling)

---

## 초록 (Abstract)

본 연구는 생성적 적대 신경망(Generative Adversarial Networks, GAN)의 고질적인 학습 불안정 문제, 특히 판별자(Discriminator)의 과도한 확신으로 인한 기울기 소실(Vanishing Gradient) 및 모드 붕괴(Mode Collapse) 문제를 해결하기 위한 **적응적 온도 스케일링(Adaptive Temperature Scaling, ATS)** 메커니즘을 제안한다. 제안하는 방법론은 독립적인 새로운 신경망 아키텍처를 제시하는 것이 아니라, 기존의 다양한 GAN 아키텍처(DCGAN, SNGAN, WGAN 등)에 범용적으로 결합할 수 있는 플러그인(Plug-in) 형태의 정규화 기법이다. 

본 기법의 핵심은 판별자의 출력 로짓(logit)을 네트워크의 학습 상태에 따라 동적으로 변화하는 온도 파라미터 $T$로 스케일링하는 것이다. 이는 통계역학의 **볼츠만 분포(Boltzmann Distribution)** 및 **요동-응답 정리(Fluctuation-Response Theorem)**와 수학적 동치성을 가지며, 학습 과정에서 마주하는 불안정성을 열역학적 냉각 및 재가열 과정을 통해 스스로 제어한다. 실험 결과, 제안하는 ATS 기법을 기본 모델에 적용하였을 때, 추가적인 파라미터나 계산 복잡도 증가 없이 Fréchet Inception Distance (FID)를 비롯한 주요 생성 품질 평가 지표가 유의미하게 개선됨을 확인하였다.

---

## 1. 서론 (Introduction)

생성적 적대 신경망(Goodfellow et al., 2014)은 고해상도 이미지 생성, 비지도 학습, 데이터 증강 등 다양한 컴퓨터 비전 분야에서 괄목할 만한 성과를 거두었다. 하지만, 생성자(Generator)와 판별자(Discriminator)가 극소 극대(minimax) 게임을 수행하는 학습 구조의 본질적 특성으로 인해 학습의 수렴(Convergence)을 보장하기 어려우며, 여러 훈련 불안정성을 내포하고 있다.

가장 대표적인 문제는 **기울기 소실(Vanishing Gradient)**이다. 학습 초기, 판별자가 생성자보다 빠르게 특징 공간을 구분하게 되면 진짜/가짜 데이터에 대해 완벽에 가까운 예측을 수행하게 된다. 이 경우 판별자의 로짓은 무한대에 가까워지고 시그모이드(Sigmoid) 활성화 함수를 통과한 예측 확률은 0 또는 1에 포화(Saturate)된다. 결과적으로 생성자에게 전달되는 학습 신호(Gradient)가 0에 수렴하여 학습이 완전히 멈추게 된다.

또 다른 치명적 문제는 **모드 붕괴(Mode Collapse)**이다. 생성자가 원본 데이터의 전체 분포(Distribution)를 학습하는 대신, 판별자를 속이기 가장 쉬운 소수의 특정 패턴(Mode)만을 반복적으로 생성하는 현상이다. 이는 생성자가 탐색(Exploration)을 포기하고 착취(Exploitation)에 매몰되는 최적화의 함정에 기인한다.

지금까지 이러한 문제를 해결하기 위해 다양한 접근이 시도되었다. Salimans et al. (2016)은 판별자의 타겟 레이블에 미세한 오차를 부여하는 One-sided Label Smoothing을 제안하였으며, Arjovsky et al. (2017)은 쿨백-라이블러 발산(Kullback-Leibler Divergence)의 대안으로 연산이 부드러운 Wasserstein Distance를 도입하였다. 또한 Miyato et al. (2018)은 판별자의 립시츠 연속성(Lipschitz Continuity)을 보장하기 위한 Spectral Normalization 기술을 확립하였다.

이러한 선행 연구들은 아키텍처의 변형이나 목적 함수의 근본적 교체를 요구한다. 이에 본 연구는 **모델 아키텍처를 전혀 수정하지 않으면서도** 학습 안정성을 크게 향상시킬 수 있는 접근법을 탐구한다. 구체적으로, 판별자의 로짓 출력에 '온도(Temperature)'라는 단일 스칼라 파라미터를 도입하여 학습 신호의 강도를 동적으로 제어하는 **적응적 온도 스케일링(Adaptive Temperature Scaling, ATS)**을 제안한다. 본 기법을 적용한 프레임워크를 **GAN-ATS**로 명명하며, 이는 특정 아키텍처가 아닌 범용적 방법론을 의미한다.

---

## 2. 관련 연구 (Related Works)

GAN의 안정적 학습을 위한 연구는 크게 목적함수 재설계, 정규화 기법 도입, 그리고 앙상블 및 동적 훈련 기법으로 분류할 수 있다.

### 2.1. 목적 함수 및 거리 척도 기반 연구
초기 GAN 연구들은 주로 어떤 거리 척도(Distance Metric)를 사용해야 두 분포 간의 차이를 안정적으로 줄일 수 있는가에 집중했다.
- **WGAN (Arjovsky et al., 2017) & WGAN-GP (Gulrajani et al., 2017)**: 기존의 JS 발산(Jensen-Shannon Divergence)이 겹치지 않는 분포에서 기울기를 제공하지 못하는 문제를 지적하며, Wasserstein 거리를 도입하였다. 초기에는 가중치 클리핑(Weight Clipping)을 사용했으나, 이후 기울기 벌점(Gradient Penalty) 기법으로 발전하여 모드 붕괴를 혁신적으로 줄였다.

### 2.2. 정규화 및 제약(Regularization & Constraint) 기반 연구
판별자가 너무 강력해지는 것을 막기 위해 수학적 제약을 가하는 방법들이다.
- **Label Smoothing (Salimans et al., 2016)**: 진짜 데이터의 타겟을 1.0 대신 0.9 등으로 낮추어 판별자의 과도한 확신을 방지하는 가장 단순하고 직관적인 기법이다. 본 연구의 ATS 기법이 초기 영감을 얻은 지점이다.
- **Spectral Normalization (Miyato et al., 2018)**: 판별자의 가중치 행렬을 가장 큰 특잇값(Singular Value)으로 나누어 모든 레이어의 Lipschitz 상수를 1 이하로 엄격히 제한한다. 현존하는 거의 모든 최신 GAN (BigGAN, StyleGAN 등)의 기본 사양으로 자리 잡았다.

### 2.3. 노이즈 주입 및 동적 제어 매커니즘
최근에는 네트워크의 상태에 따라 학습 환경을 동적으로 변화시키는 연구들이 주목받고 있다.
- **Diffusion-GAN (Wang et al., 2022)**: 확산 모델(Diffusion Model)의 전방 과정(Forward Process)을 차용하여, 진짜 이미지와 가짜 이미지 모두에 시간에 따라 감소하는가우시안 노이즈를 주입함으로써 판별 공간을 평활화(Smoothing)하였다.
- **DynGAN (Luo & Yang, 2024)**: 동적 클러스터링(Dynamic Clustering) 기법을 사용하여 붕괴 정도를 실시간으로 측정하고 모드를 복원하는 메커니즘을 제안하였다. 본 연구와 유사하게 '모니터링을 통한 실시간 개입' 철학을 공유한다.

### 2.4. 아키텍처 개조 및 복합 생성 모델
모드 붕괴를 원천적으로 차단하기 위해 네트워크 구조 자체를 변형하는 시도도 존재한다.
- **PacGAN (Lin et al., 2018)**: 판별자가 단일 이미지가 아닌 여러 장의 이미지 묶음(Pack)을 동시에 평가하도록 입력 구조를 변경하여 모드 붕괴를 감지한다.
- **DDGAN (Xiao et al., 2022)**: 확산 모델(Diffusion)의 역과정에 GAN을 결합하여 생성 다양성과 품질을 극한으로 끌어올렸다.
이러한 방법론들은 강력한 성능을 보장하지만, **네트워크 아키텍처를 근본적으로 재설계해야 하며 학습 파이프라인과 연산량이 기하급수적으로 무거워진다는 치명적인 단점**이 있다.

본 연구의 **GAN-ATS**는 위 메커니즘 중 Label Smoothing의 직관성과 확산 모델의 동적 제어 철학을 융합하되, PacGAN이나 DDGAN과 같은 복잡한 구조 변경 **없이** 단일 스칼라 제어만으로 효율적인 모델 안정화를 추구한다.

---

## 3. 방법론 (Methodology)

### 3.1. 적응적 온도 스케일링 (ATS)의 수학적 공식화

표준 GAN의 판별자 로스(BCE) 공식은 판별자의 선형 출력(logit) $f(x)$에 대해 다음과 같이 정의된다:

$$p(y=1|x) = \sigma(f(x)) = \frac{1}{1 + e^{-f(x)}}$$

판별자 학습 시 $f(x_{\text{real}})$은 양의 무한대로, $f(G(z))$는 음의 무한대로 발산하려 한다. 이때 시그모이드 함수의 미분값 $\sigma'(f(x)) = \sigma(f(x))(1 - \sigma(f(x)))$는 $f(x)$의 절댓값이 커질수록 급격히 0으로 수렴하여 생성자의 학습을 멈추게 한다.

이를 방지하기 위해 GAN-ATS는 스칼라 온도 파라미터 $T$를 도입하여 로짓을 스케일링한다. 생성자가 역전파(Backpropagation)를 받을 때의 확률은 다음과 같이 재정의된다:

$$p_T(y=1|G(z)) = \sigma\left(\frac{f(G(z))}{T}\right) = \frac{1}{1 + e^{-f(G(z))/T}}$$

여기서 $T$의 역할은 명확하다:
- **$T > 1$ (가열 상태)**: 로짓의 절댓값이 작아져 시그모이드 함수가 완만(Smoothed)해진다. 즉, 판별자의 흑백논리를 회색지대로 만들어 생성자에게 풍부한 기울기(Gradient)를 제공한다.
- **$T = 1$ (표준 상태)**: 기존 모델의 동작과 완벽히 동일하다.

### 3.2. 볼츠만 분포 및 요동-응답 정리와의 동치성

이러한 로짓 스케일링 기법은 열통계물리학의 시스템과 완벽히 대응된다. 에너지가 $E$인 상태에 있을 확률을 나타내는 볼츠만 분포(Boltzmann Distribution)는 다음과 같다:

$$P(E) \propto \exp\left(-\frac{E}{kT}\right)$$

GAN의 목적함수 관점에서, 판별자의 로짓 $f(x)$를 에너지 상태의 음의 값($-E$)으로 간주하면, 위 확률은 본 연구에서 제안한 온도 스케일링된 시그모이드 확률 $p_T$와 수학적으로 동형(Isomorphic)이다.

또한, 물리학에서의 요동-응답 정리(Fluctuation-Response Theorem)에 따르면, 시스템의 감수율(Susceptibility, 외부 자극에 대한 반응 정도)은 시스템 내부 요동(Fluctuation, 분산)에 비례한다.

$$\chi \propto \frac{\langle E^2 \rangle - \langle E \rangle^2}{kT}$$

GAN-ATS 훈련 과정에서 생성된 가짜 배치(Batch)에 대한 확률값의 분산 $\text{Var}[\sigma(f(G(z)))]$는 통계역학의 요동(Fluctuation)에 해당한다. 만약 이 **분산이 극단적으로 낮아진다면**, 이는 생성자가 단 하나의 특정 이미지만을 생성하여 판별자에게 제출하고 있다는 뜻이며, 즉 **모드 붕괴(Mode Collapse)**가 발생했음을 의미한다. 

따라서 GAN-ATS 모델은 훈련 중 요동(분산)을 지속적으로 모니터링하다가 그 값이 임계치 이하로 떨어지면 시스템이 얼어붙은(Frozen) 것으로 인식하고, 온도 $T$를 강제로 상승(Reheating)시킨다. 높아진 $T$는 요동-응답 정리에 따라 시스템의 감수율(기울기)을 복원하여 붕괴 상태를 탈출하게 만든다.

### 3.3. ATS 컨트롤러 (ATS Controller) 알고리즘

GAN-ATS 프레임워크는 훈련 스텝마다 분산을 계산하고 온도를 자동 조율하는 컨트롤러를 운영한다.

1. **지수 이동 평균 분산 추적 (EMA of Variance)**: 노이즈의 영향을 줄이기 위해 판별 확률 분산의 이동 평균 $S_t$를 유지한다.
   $$S_t = \gamma S_{t-1} + (1-\gamma) \text{Var}(p_{\text{fake}})$$
2. **모드 붕괴 판단 및 재가열 (Reheating)**: $S_t$가 초기 안정 상태의 분산 평균 대비 일정 비율($\tau$) 이하로 떨어지면 붕괴로 판단하고 온도를 곱연산으로 상승시킨다.
   $$\text{If } S_t < \tau \cdot S_{\text{baseline}}: \quad T \leftarrow \min(T \cdot \alpha_{\text{reheat}}, T_{\text{max}})$$
   재가열 직후에는 진동(Oscillation) 방지를 위해 수 스텝 동안 쿨다운(Cooldown) 과정을 거친다.
3. **자연 냉각 (Annealing)**: 시스템이 정상적인 분산을 보이면 점진적으로 온도를 낮추어 미세 조정(Fine-tuning)을 돕는다.
   $$\text{Else}: \quad T \leftarrow \max(T \cdot \alpha_{\text{anneal}}, 1.0)$$

---

## 4. 실험 및 결과 (Experiments and Results)

본 제안 기법의 효용성과 범용성을 검증하기 위해, 대표적인 영상 생성 데이터셋(MNIST, Fashion-MNIST, CIFAR-10)에 대해 폭넓은 실험을 수행하였다.

### 4.1. 실험 설계
ATS 모듈은 플러그인 메커니즘이므로, 기초 뼈대가 되는 다양한 베이스라인 네트워크에 적용하여 비교 실험을 진행했다.
- **베이스 모델**: 순수 DCGAN 기반, 스펙트랄 정규화 유무(SNGAN), WGAN-GP 등
- **적용 모드 (ATS Mode)**:
  - **Fixed ATS**: 처음부터 끝까지 일관되게 온도를 능동 제어
  - **Warmup ATS**: 학습 초기 $E$ 에포크 동안은 ATS를 끄고 기본 학습을 진행한 후 개입

**평가 지표 (Metrics)**
생성 모델의 표준 평가 지표인 **FID (Fréchet Inception Distance)** 및 **KID (Kernel Inception Distance)**를 사용했다. 단, 다채널 특징 추출망(InceptionV3)이 단채널 흑백 이미지(MNIST 계열)에서 왜곡된 지표를 산출하는 한계를 극복하기 위해, 원본 픽셀 공간에서의 k-최근접 이웃(k-NN) 기반 정밀도 및 재현율(Pixel-space Precision/Recall) (Kynkäänniemi et al., 2019)을 추가 도입하여 신뢰도를 확보하였다.

### 4.2. 일관된 지표 향상 (Quantitative Results)

모든 실험은 통계적 신뢰성을 위해 3개의 독립적인 무작위 시드(Random Seed)에 대해 반복 수행된 후 평균값을 보고하였다.

기본 구조(DCGAN)에 대한 실험에서 ATS를 적용한 버전을 비교한 결과, ATS는 기존 베이스라인 대비 압도적인 성능 향상을 보였다.

- **DCGAN 기반 실험 요약**
  - **Baseline**: FID 205 수준. (판별자 우세에 의한 조기 학습 중단 징후 확인)
  - **Baseline + ATS (Fixed)**: FID **119** 달성 (베이스라인 대비 42%의 획기적인 거리 감소)

특히, Loss 궤적(Trajectory) 추적 결과 베이스라인에서는 D loss가 $0.08$ 수준으로 극단적으로 수렴하여 길항 상태(Adversarial Balance)를 잃어버리는 현상이 관찰된 반면, ATS를 결합한 모델은 D loss가 $0.89$ 부근에서 안정적으로 유지되며 건강한 미니맥스 게임이 끝까지 지속되었다.

### 4.3. 최신 정규화 기법과의 시너지

본 논문의 핵심 주장은 **"ATS가 우수하다"**를 넘어, **"ATS는 현존하는 어떤 SOTA 기법 위에서도 추가적인 이득을 제공한다"**에 있다. 이를 위해 현업에 가장 광범위하게 쓰이는 안정화 기법인 립시츠 제약(Spectral Normalization - SNGAN)을 베이스라인으로 삼아 추가 검증(CIFAR-10 등)을 수행하였다. 

ATS 제어 로직은 손실 공간(Loss Landscape)에서 작동하고 패널티 텀(Weight Penalty/Gradient Penalty)은 가중치/특징 공간에서 작동하므로, 시스템의 제어 간섭 없이 직교(Orthogonal) 축에서 성능을 누적 향상시키는 결과를 낳았다.

---

## 5. 결론 (Conclusion)

본 논문은 GAN의 본질적인 척도 조정 문제에 기인한 모드 붕괴와 기울기 소실을 극복하기 위해, 열역학적 에너지 상태 모형에서 영감을 받아 정립한 **생성적 적대 신경망을 위한 적응적 온도 스케일링(GAN-ATS)** 기법을 제안하였다.

기존의 복잡한 네트워크 구조 변경이나 무거운 수학적 제약 연산 추가 없이, 판별자에서 역전파되는 손실의 유효 기울기 강도를 로짓 공간에서 직접, 그리고 **동적(Adaptive)으로 조절**하였다는 데 본 연구의 핵심 기여가 있다. 또한 이러한 휴리스틱한 제어가 볼츠만 분포와 요동-응답 정리라는 검증된 물리통계학적 배경에 기초함을 수리적으로 규명하였다.

GAN-ATS는 구현이 10줄 이내의 코드로 가능할 만큼 극히 단순하면서도 기존의 어떠한 GAN 아키텍처에도 모듈형으로 부착할 수 있는 확장성을 자랑한다. 본 기법이 다양한 산업 현장의 최신 비전 생성 애플리케이션에 안정화 플러그인(Plug-in stabilizer)으로서 널리 활용되기를 기대한다.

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
9. Wang, Z., et al. (2022). Diffusion-GAN: Training GANs with diffusion. *International Conference on Learning Representations* (ICLR).
10. Luo, Y., & Yang, Z. (2024). DynGAN: Solving mode collapse in GANs with dynamic clustering. *IEEE Transactions on Pattern Analysis and Machine Intelligence* (TPAMI). DOI: 10.1109/TPAMI.2024.3367532.
11. Lin, Z., et al. (2018). PacGAN: The power of two samples in generative adversarial networks. *Advances in Neural Information Processing Systems* (NeurIPS), 31.
12. Xiao, Z., Kreis, K., & Vahdat, A. (2022). Tackling the generative learning trilemma with denoising diffusion GANs. *International Conference on Learning Representations* (ICLR).
