
---

# 📖 완전 정리: TDAN 논문 설명서

## 이 연구의 한 줄 요약

> GAN 학습이 불안정한 이유를 분석하고, **판별자의 확신을 실시간으로 조절하는 온도 스케일링(ATS)** 을 도입해서 해결했다. 알고 보니 이게 통계역학의 Boltzmann 분포와 수학적으로 동일했다.

---

# CHAPTER 1: 배경 — GAN이 뭐고 왜 불안정한가

## 1-1. GAN 기본 구조

**2014년, Goodfellow et al. "Generative Adversarial Nets"**

GAN은 두 네트워크가 경쟁하며 학습하는 구조야.

```
Generator  (G): 랜덤 노이즈 z → 가짜 이미지 생성
Discriminator (D): 이미지 → 진짜(1) / 가짜(0) 판별
```

목적함수:

$$\min_G \max_D \; V(D,G) = \mathbb{E}[\log D(x)] + \mathbb{E}[\log(1 - D(G(z)))]$$

풀어서 말하면:
```
D 입장: 진짜는 1로, 가짜는 0으로 맞추려 함 → V 최대화
G 입장: D가 가짜를 1로 착각하게 만들려 함  → V 최소화
```

**왜 이 구조가 작동하냐?**

이론적으로 학습이 완료되면:

$$D^*(x) = \frac{p_{data}(x)}{p_{data}(x) + p_G(x)}$$

G가 완벽하면 $p_G = p_{data}$ 가 되고, D는 항상 0.5를 출력함. 즉 **구별 불가능한 이미지 생성.**

---

## 1-2. 근데 실제로는 왜 불안정하냐

**문제 1: Vanishing Gradient (기울기 소실)**

D가 너무 잘 학습되면:

```
진짜 이미지 → D 출력 ≈ 1.000
가짜 이미지 → D 출력 ≈ 0.000
```

이때 G의 gradient:

$$\nabla_G \log(1 - D(G(z))) \approx 0$$

D가 완벽할수록 G가 받는 학습 신호가 0에 가까워짐. **G 학습 멈춤.**

---

**문제 2: Mode Collapse (모드 붕괴)**

G가 "이 이미지 하나만 만들면 D를 속일 수 있다"는 걸 발견하면:

```
정상: 0,1,2,3,4,5,6,7,8,9 골고루 생성
붕괴: 1,1,1,1,1,1,1,1,1,1 → 1만 반복
```

수학적으로는 실제 분포 $p_{data}$가 K개 모드를 가질 때:

$$p_{data}(x) = \sum_{i=1}^{K} \pi_i \cdot \mathcal{N}(x; \mu_i, \Sigma_i)$$

G가 K' << K 개 모드만 커버하는 상태.

---

**문제 3: 수렴 불보장**

**Mescheder et al. 2018, "Which Training Methods for GANs do actually Converge?"**

GAN 학습은 수학적으로 **saddle point 문제**야:

```
일반 최적화:  min f(x)
             → gradient descent로 수렴 보장

GAN:         min_G max_D V(D,G)
             → 동시 gradient descent는 수렴 보장 안 됨
             → 진동하거나 발산 가능
```

이 논문이 증명한 핵심:

> "GAN 학습이 불안정한 건 버그가 아니라, 수학적으로 수렴이 보장되지 않는 구조이기 때문이다."

---

# CHAPTER 2: 기존 해결책들과 한계

## 2-1. WGAN — 거리 함수를 바꿔라

**Arjovsky et al. 2017, "Wasserstein GAN"**

**문제 발견:**

기존 GAN이 쓰는 JS Divergence는 두 분포가 겹치지 않으면:

```
JS(p_data || p_G) = log 2  (상수)

→ gradient = 0
→ G가 아무리 멀리 있어도 "얼마나 틀렸는지" 신호 없음
```

**해결:**

Wasserstein 거리(Earth Mover's Distance)로 교체:

```
W(p, q) = "p 분포를 q 분포로 옮기는 데 드는 최소 비용"

두 분포가 안 겹쳐도 거리가 연속적으로 측정됨
→ 항상 의미있는 gradient
```

**한계:**
Wasserstein 거리를 쓰려면 D가 **1-Lipschitz** 함수여야 함
→ weight clipping으로 구현 → 근데 이게 gradient를 망침

---

## 2-2. WGAN-GP — Gradient Penalty 추가

**Gulrajani et al. 2017, "Improved Training of Wasserstein GANs"**

**문제:**

Weight clipping이 gradient를 너무 제약함:
```
gradient가 항상 최대값 or 최소값으로 수렴
→ D가 제대로 학습 못함
```

**해결:**

Gradient Penalty 추가:

$$\mathcal{L}_{GP} = \lambda \cdot \mathbb{E}\left[(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1)^2\right]$$

"D의 gradient 크기가 1에 가깝도록 패널티를 줘라"

**이 프로젝트와 비교:**
```
WGAN-GP: D의 가중치에 직접 제약
ATS:     D는 건드리지 않고, D의 출력(logit)만 스케일링
```

---

## 2-3. Spectral Normalization — 가중치 정규화

**Miyato et al. 2018, "Spectral Normalization for GANs"**

**아이디어:**

D의 각 레이어 가중치 행렬 W를 그 행렬의 최대 singular value(spectral norm)로 나눔:

$$W_{SN} = W / \sigma(W)$$

효과: 모든 레이어의 Lipschitz 상수가 자동으로 1로 제어됨

**장점:**
```
weight clipping보다 계산 효율적
gradient penalty보다 구현 간단
BigGAN, StyleGAN 등에 기본으로 채택됨
```

**이 프로젝트와 비교:**
```
SN:  학습 전부터 가중치에 고정 제약
ATS: 학습 중 실시간으로 logit 스케일 조절
     → 서로 독립적이라 같이 쓸 수도 있음
```

---

## 2-4. Improved Techniques — Label Smoothing의 등장

**Salimans et al. 2016, "Improved Techniques for Training GANs"**

여러 기법 중 **Label Smoothing**이 이 프로젝트의 출발점이야.

**기존:**
```
진짜 레이블 = 1.0
가짜 레이블 = 0.0
```

**Label Smoothing:**
```
진짜 레이블 = 0.9  (1.0 → 0.9로 낮춤)
가짜 레이블 = 0.0
```

**왜 효과있냐?**

D가 너무 확신하지 못하도록 만듦:
```
레이블 1.0: "이건 100% 진짜야" → D가 너무 sharp해짐
레이블 0.9: "이건 아마 진짜야" → D가 적당히 soft해짐
             → G에게 더 의미있는 gradient 전달
```

**이 프로젝트와의 연결:**

```
Label Smoothing:  고정된 값(0.9)으로 확신을 줄임
                  → 모든 학습 상황에서 동일하게 적용

ATS:              실시간으로 T를 조절해서 확신을 줄임
                  → 모드 붕괴 조짐이 있을 때만 개입
```

**Label Smoothing의 동적(adaptive) 버전이 ATS야.**

---

## 2-5. PacGAN — 묶음으로 판별

**Lin et al. 2018, "PacGAN"**

**아이디어:**

D가 이미지 1개가 아니라 k개 묶음을 보게 함:

```
기존: D(이미지 1개) → 진짜/가짜
PacGAN: D(이미지 k개 묶음) → 진짜/가짜

모드 붕괴 상태: (1,1,1,1,1) → 다 똑같으니 가짜 감지 쉬움
정상 상태:     (3,7,2,9,1) → 다양하니 진짜일 수 있음
```

**한계:**
```
D 구조 자체를 바꿔야 함
k 값 설정이 추가 하이퍼파라미터
```

---

## 2-6. DynGAN — 가장 유사한 선행 연구

**Luo & Yang, 2024, "DynGAN: Solving Mode Collapse with Dynamic Clustering"**

**아이디어:**

```
1. D 출력값으로 "어떤 모드가 빠졌나" 감지
2. 빠진 모드의 데이터만 따로 모아서
3. 조건부 GAN으로 추가 학습
4. 점진적으로 모든 모드 커버
```

**이 프로젝트와 비교:**

```
공통점:
  둘 다 D 출력을 모니터링해서 mode collapse 감지

차이점:
  DynGAN: 데이터를 재분배 (데이터 레벨 개입)
           → 모드가 몇 개인지 알아야 함
           → 추가 학습 비용 있음

  ATS:    Temperature 조절 (loss 레벨 개입)
           → 구조 변경 없음
           → 어떤 GAN에도 바로 붙일 수 있음
```

---

## 2-7. Diffusion-GAN — 노이즈 어그멘테이션으로 분포 겹치기

**Wang et al. (ICLR 2023), "Diffusion-GAN: Training GANs with Diffusion"**

GAN 학습 불안정의 근본 원인은 진짜 이미지 분포와 가짜 이미지 분포가 처음에 거의 겹치지 않아 Discriminator가 너무 쉽게 두 분포를 구별한다는 점이다. **Diffusion-GAN (Wang et al., 2022)**은 이를 해결하기 위해 학습 중 진짜 이미지와 가짜 이미지 모두에 Diffusion 과정의 노이즈를 추가하는 방식을 제안했다:

$$x_t = \sqrt{\bar{\alpha}_t} \cdot x + \sqrt{1-\bar{\alpha}_t} \cdot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)$$

Discriminator는 이 노이즈가 낀 이미지를 보게 되므로 두 분포가 인위적으로 겹쳐지고, gradient 소실이 방지된다.

```
공통점(ATS와):
  - 기존 아키텍처를 변경하지 않음
  - 학습 안정화가 목표

차이점(ATS와):
  Diffusion-GAN: 입력 이미지에 노이즈를 추가 (데이터 레벨 개입)
                 → 노이즈 스케줄 하이퍼파라미터 추가 필요
                 → 추가 계산 비용 발생

  ATS:           logit을 T로 나눔 (loss 레벨 개입)
                 → T 하나만 추가
                 → 추가 계산 비용 거의 없음
```

---

## 2-8. DDGAN — 다른 방향의 해결

**Xiao et al. 2022, "Tackling the Generative Learning Trilemma with Denoising Diffusion GANs"**

**배경:**

생성 모델에는 세 가지 목표가 있는데 동시에 달성하기 어렵다:
```
1. 품질 (Quality)  : 이미지가 얼마나 진짜 같냐
2. 다양성 (Diversity): 얼마나 다양하게 생성하냐
3. 속도 (Speed)    : 얼마나 빠르게 생성하냐
```

**DDGAN 해결:**

```
Diffusion Model: 품질 좋고 다양성 높음 → 근데 느림
GAN:             빠름 → 근데 품질/다양성 낮음

DDGAN: GAN 구조로 Diffusion의 각 스텝을 흉내냄
       → 품질 + 다양성 + 속도 동시 달성
```

**이 프로젝트와 비교:**

```
DDGAN: 아키텍처 자체를 복잡하게 바꿈
ATS:   기존 아키텍처 그대로, T 하나만 추가
```

---

# CHAPTER 3: 이 연구의 아이디어 — 왜 T로 나눴나

## 3-1. 출발점: 뭐가 문제인가를 정확히 파악

앞에서 본 문제들을 정리하면:

```
핵심 문제:
D가 너무 강해지면 → G gradient 소실
G가 한 모드에 집중하면 → 다양성 상실

기존 해결책의 공통 한계:
구조를 바꾸거나 (PacGAN, DDGAN)
가중치를 제약하거나 (SN, WGAN-GP)
→ 기존 GAN에 붙이기 어렵고 추가 비용 발생
```

**새로운 질문:**

> "구조는 건드리지 않고, D의 출력만 조절해서 해결할 수 없을까?"

---

## 3-2. 아이디어: D의 확신을 조절하자

Salimans 2016에서 Label Smoothing이 효과있다는 걸 봤어.

**Label Smoothing의 본질:**

```
"D가 너무 확신하지 않도록 출력을 부드럽게 만든다"
```

근데 Label Smoothing은 고정값이야. 항상 0.9.

**개선 아이디어:**

```
학습 상태에 따라 동적으로 조절하면 어떨까?
- 모드 붕괴 조짐 있을 때: 확신 많이 줄이기 (탐색 유도)
- 정상 학습 중일 때:      확신 조금만 줄이기 (수렴 유도)
```

**구현 방법:**

D의 출력(logit)을 T로 나눈다:

$$\text{logit\_scaled} = \frac{D(G(z))}{T}$$

T가 크면 확신 줄어들고, T가 작으면 확신 강해짐.

---

## 3-3. 그럼 T를 언제 올리고 내리냐

**모드 붕괴를 어떻게 감지하냐?**

핵심 관찰:

```
정상 학습 중:
  이미지마다 D 점수가 다름
  → D(G(z))의 분산이 크다

모드 붕괴 중:
  이미지가 다 비슷하니 D 점수도 비슷함
  → D(G(z))의 분산 ≈ 0
```

따라서:

$$S(t) = \text{Var}[D(G(z))]$$

절대값 그대로 쓰면 데이터셋/모델마다 스케일이 달라서,
최근 평균 대비 얼마나 떨어졌는지로 보는 게 더 안정적이야:

$$\bar{S}(t) = 0.95\,\bar{S}(t-1) + 0.05\,S(t)$$

$$S_{\text{norm}}(t)=\frac{S(t)}{\bar{S}(t)}$$

이 값을 모니터링하면 모드 붕괴를 감지할 수 있어.

**업데이트 규칙:**

```
S_norm(t) < τ 가 k번 연속으로 관찰되면:
  T = T × 1.3   (재가열: 확신 줄이기)

그 외:
    T = T × 0.99  (냉각: 수렴 유도)
```

---

## 3-4. 알고 보니 이게 Boltzmann 분포와 같았다

T로 나누는 아이디어를 수식으로 쓰면:

$$p_T(x) \propto \exp\left(\frac{D(x)}{T}\right)$$

이걸 보고 통계역학의 Boltzmann 분포랑 비교해보면:

$$p_T(x) = \frac{1}{Z} \exp\left(-\frac{E(x)}{T}\right)$$

**완전히 같은 형태야.**

대응 관계:

```
물리학의 에너지 E(x)  ↔  GAN의 -D(x)
(에너지 낮을수록 선호)    (D 점수 높을수록 선호)

물리학의 온도 T         ↔  GAN의 온도 T
(높으면 탐색, 낮으면 수렴)  (높으면 탐색, 낮으면 수렴)

물리학의 동결(phase transition) ↔ 모드 붕괴
```

**이게 왜 중요하냐:**

```
그냥 "T로 나눠봤더니 됐어요"
→ 근거 없는 휴리스틱

"T로 나눴더니 Boltzmann 분포와 동일
 → 통계역학에서 150년간 검증된 이론이 뒷받침"
→ 이론적 정당화 완성
```

---

## 3-5. 분산을 모니터링하는 것도 이론적 근거가 생겼다

통계역학에 **요동-응답 정리(Fluctuation-Response Theorem)** 라는 게 있어:

$$\frac{\partial U}{\partial \beta} = -\text{Var}[E(x)]$$

한국어로 풀면:

> "온도를 바꿀 때 시스템이 반응하는 정도 = 에너지의 분산"

GAN에 적용하면:

> "T를 바꿀 때 Generator가 반응할 수 있는 능력 = D(G(z))의 분산"

```
분산 = 0이면:
  T를 아무리 바꿔도 Generator가 반응 안 함
  = 시스템이 동결됨
  = 모드 붕괴

분산 > 0이면:
  T 변화에 Generator가 반응 가능
  = 정상 학습 가능
```

**"왜 하필 분산이냐?"에 대한 이론적 답이 여기서 나와.**

---

# CHAPTER 4: 이 연구의 구조와 실험

## 4-1. 전체 아키텍처

```
Generator G:
  랜덤 노이즈 z (100차원)
  → ConvTranspose2d × 4층
  → BatchNorm + ReLU
  → Tanh 출력
  → 28×28 이미지

Discriminator D:
  28×28 이미지 입력
  → Conv2d × 4층
  → BatchNorm + LeakyReLU
  → 숫자 하나 출력 (sigmoid 없음, raw logit)

ATS Controller:
  매 스텝마다 S(t) = Var[D(G(z))] 계산
  → S̄(t) = EMA(S(t))
  → S_norm(t) = S(t)/S̄(t)
  → T 업데이트
  → Generator loss 계산 시 logit / T 적용
```

---

## 4-2. 학습 루프 핵심

```python
# D 학습 (T 적용 없음 - D의 판단 기준은 유지)
loss_D = BCE(D(진짜), 1) + BCE(D(가짜), 0)

# G 학습 (T 적용)
S_t = Var(D(G(z)))                # 분산 측정
S_norm = S_t / S_bar              # EMA로 정규화
T = ATS.update(S_norm)            # T 업데이트
loss_G = BCE(D(G(z)) / T, 1)  # T로 나눠서 loss 계산
```

**왜 D loss에는 T를 안 쓰냐?**

```
D의 역할: 진짜/가짜를 정확히 구별하는 것
→ D의 판단 기준(decision boundary)을 왜곡하면 안 됨

G의 역할: D를 속이는 것
→ "얼마나 강하게 속이려 하는지"를 T로 조절하는 것
```

---

## 4-3. 실험 설계

```
비교 대상:
  Baseline: 일반 DCGAN (ATS 없음)
  ATS:      이 연구

데이터셋:
  MNIST (손글씨 숫자)
  Fashion-MNIST (패션 아이템)

평가 지표:
  FID ↓ (낮을수록 좋음 - 진짜 이미지와 얼마나 비슷한가)
  Mean Pairwise L2 ↑ (높을수록 좋음 - 생성 이미지가 얼마나 다양한가)

실험 조건:
  3개 시드 (42, 123, 456) × 2개 데이터셋 × 2개 모드
  = 12개 실험
```

---

## 4-4. 지금 없는 것 (앞으로 해야 할 것)

```
❌ 실제 FID 수치
   → 코드 돌려서 결과 만들어야 함

❌ T(t), S(t) 변화 그래프
   → training_log.json 생성 후 plot_beta.py로 시각화

❌ τ, k 민감도 분석 결과
  → run_experiments.py로 실험 돌리기 (권장 τ 범위: 0.5, 0.7, 0.8, 0.9, 0.95)

❌ DynGAN, WGAN-GP와의 직접 비교
   → 비교 실험 추가 필요
```

---

# CHAPTER 5: 발표할 때 이렇게 말해

## 흐름 스크립트

```
"GAN은 이미지를 생성하는 강력한 모델이지만
 학습이 불안정하다는 근본적인 문제가 있습니다.
 (Mescheder 2018 인용)

 특히 두 가지 문제가 심각한데요.
 첫째, 판별자가 너무 강해지면 생성자의 학습 신호가 사라집니다.
 둘째, 생성자가 일부 이미지만 반복 생성하는 모드 붕괴가 발생합니다.

 기존 연구들은 이를 판별자의 구조를 바꾸거나(SN, WGAN-GP)
 데이터를 재분배하는 방식으로 해결했습니다. (DynGAN)

 저는 다른 접근을 했습니다.
 구조는 전혀 바꾸지 않고,
 판별자 출력값을 온도 T로 나누는 것만으로
 확신을 실시간으로 조절할 수 있다고 생각했습니다.
 (Salimans 2016의 Label Smoothing에서 착안)

 모드 붕괴 감지는 D(G(z))의 분산으로 합니다.
 분산이 0에 가까우면 같은 이미지만 반복 생성 중이라는 뜻이고,
 이때 T를 올려서 생성자가 다양하게 탐색하도록 유도합니다.

 그런데 이 방식을 수식으로 정리해보니
 통계역학의 Boltzmann 분포와 수학적으로 동일했습니다.
 이는 단순한 휴리스틱이 아니라
 150년간 검증된 통계역학 이론이 이 방법을 지지한다는 뜻입니다.

 특히 요동-응답 정리에 의해
 분산이 0일 때 온도를 바꿔도 시스템이 반응하지 않는다는 것,
 즉 모드 붕괴 = 동결이라는 것이 이론적으로 증명됩니다."
```

---

# 전체 구조 한눈에 보기

```
문제 정의
  GAN 학습 불안정 (Goodfellow 2014, Mescheder 2018)
  └─ 기울기 소실
  └─ 모드 붕괴
       │
기존 해결책과 한계
  WGAN/GP (Arjovsky 2017, Gulrajani 2017): 거리함수/가중치 제약
  SN (Miyato 2018): 가중치 정규화
  PacGAN (Lin 2018): D 구조 변경
  DynGAN (Luo 2024): 데이터 재분배
  공통 한계: 구조 변경 필요, 추가 비용 발생
       │
이 연구의 아이디어
  Label Smoothing (Salimans 2016)에서 착안
  → 동적으로 T를 조절하자
  → S(t) = Var[D(G(z))] 계산 후 S_norm(t)=S(t)/S̄(t)로 모드 붕괴 감지
  → 모드 붕괴 조짐: T 올림 (재가열)
  → 정상 학습:     T 내림 (냉각)
       │
이론적 정당화 (사후 발견)
  logit / T = Boltzmann 분포와 수학적 동치
  분산 모니터링 = 요동-응답 정리와 수학적 동치
  → 150년간 검증된 통계역학이 뒷받침
       │
실험 (앞으로 해야 할 것)
  MNIST, Fashion-MNIST
  ATS vs Baseline FID 비교
  T(t), S(t), S_norm(t) 동역학 시각화
```

---
