---
title: "열역학 기반 적응적 온도 스케일링 (GAN-ATS): 실험 설계 및 전개 노트"
date: 2026-03-29
---

# 열역학 기반 적응적 온도 스케일링 (GAN-ATS)
## 실험 설계 및 전개 노트 (Pre-Thesis Report)

---

## 초록

이 문서는 생성적 적대 신경망(GAN)의 학습 불안정 문제, 특히 모드 붕괴(mode collapse)와 기울기 소실(vanishing gradient)을 해결하기 위한 **적응적 온도 스케일링(Adaptive Temperature Scaling, ATS)** 메커니즘을 설계하고 실험한 과정의 기록이다. 
핵심 아이디어는 대단히 간단하다: "판별자(Discriminator)의 출력 logit을 온도 파라미터 $T$로 나누어서, 판별자의 확신 정도를 실시간으로 조절하면 어떨까?"

설계 동기는 Salimans et al. (2016)의 레이블 스무딩(Label Smoothing)에서 출발하였으나, 이를 수식으로 정리하는 과정에서 통계역학의 **볼츠만 분포(Boltzmann Distribution)**와 수학적으로 동일한 형태임을 사후에 발견하였다! 
최근에는 이 기법이 단순히 기본 DCGAN뿐만 아니라 **SNGAN, WGAN-GP 등 어떤 구조에도 붙일 수 있는 범용 플러그인(Plug-in)**이라는 것을 깨닫고 코드 전체를 14개 모델 지원형으로 갈아엎었다. 이 문서는 그 치열했던(?) 과정과 아이디어의 발전, 그리고 런팟(RunPod) 실험 설계를 시간 순서대로 가감 없이 담고 있다.

---

## 제1장: GAN이 왜 불안정한가 (배경)

### 1.1 GAN의 기본 구조

**Goodfellow et al. (2014), "Generative Adversarial Nets"**

GAN은 두 신경망이 경쟁하며 학습하는 구조다.

```
생성자 G : 랜덤 노이즈 z → 가짜 이미지 생성
판별자 D : 이미지 입력 → 진짜(1) / 가짜(0) 판별
```

목적함수는 다음과 같다:

$$\min_G \max_D \; V(D,G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

- **D 입장**: 진짜는 1, 가짜는 0으로 분류하여 $V$ 최대화
- **G 입장**: D가 가짜를 1로 착각하게 만들어 $V$ 최소화

이론적으로 학습이 완료되면 최적 판별자는:

$$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_G(x)}$$

생성자가 완벽할 때 $p_G = p_{\text{data}}$이면 $D^*(x) = 0.5$로 수렴하며, 이 상태에서 진짜와 가짜는 구별 불가능하다.

---

### 1.2 문제 1: 기울기 소실 (Vanishing Gradient)

실제 학습에서는 판별자가 먼저 빠르게 학습되는 경향이 있다.

판별자가 진짜/가짜를 완벽히 구별하게 되면:

$$D(x_{\text{real}}) \approx 1.0, \quad D(G(z)) \approx 0.0$$

이때 생성자의 손실 기울기를 계산하면:

$$\nabla_G \log(1 - D(G(z))) \approx 0$$

판별자가 완벽할수록 생성자가 받는 학습 신호(gradient)가 0에 가까워진다. **생성자의 학습이 멈추는 것이다.**

실용적 우회책으로 $\log(1 - D(G(z)))$를 최소화하는 대신 $\log D(G(z))$를 최대화하는 방식(non-saturating loss)을 쓰기도 하지만, 근본적인 불안정성은 해결되지 않는다.

---

### 1.3 문제 2: 모드 붕괴 (Mode Collapse)

실제 데이터 분포 $p_{\text{data}}$는 여러 개의 모드(cluster)를 가진다. 예를 들어 MNIST는 0부터 9까지 10개 클래스가 각각 하나의 모드를 형성한다:

$$p_{\text{data}}(x) = \sum_{i=1}^{K} \pi_i \cdot \mathcal{N}(x;\, \mu_i,\, \Sigma_i)$$

모드 붕괴는 생성자가 $K' \ll K$개의 모드만 커버하는 상황이다:

```
정상:   0, 1, 2, 3, 4, 5, 6, 7, 8, 9 → 골고루 생성
붕괴:   1, 1, 1, 1, 1, 1, 1, 1, 1, 1 → 1만 반복 생성
```

이것이 발생하는 이유: 생성자는 "판별자를 가장 쉽게 속일 수 있는 이미지"를 찾는다. 특정 이미지 유형 하나가 판별자를 잘 속인다면, 생성자는 그 하나에 집중하는 것이 손실 최소화에 유리하다. 탐색(exploration)보다 착취(exploitation)를 선택한 결과다.

---

### 1.4 문제 3: 수렴 불보장

**Mescheder et al. (2018), "Which Training Methods for GANs do actually Converge?"**

GAN 학습은 수학적으로 minimax 게임이다:

$$\min_G \max_D V(D,G)$$

일반적인 최적화 문제(`min f(x)`)는 gradient descent로 수렴이 보장되지만, GAN의 동시 gradient descent는 수렴이 보장되지 않는다.

```
일반 최적화:  min_x f(x)
              → gradient 방향이 최솟값 방향
              → 수렴 보장

GAN:          min_G max_D V(D, G)
              → G와 D의 gradient가 서로를 향해 회전
              → 진동(oscillation) 또는 발산(divergence) 가능
```

Mescheder et al.은 이것이 **saddle point** 문제임을 증명하고, GAN 학습의 불안정성이 버그가 아니라 수학적 구조에서 오는 근본적인 문제임을 보였다. 이 논문은 이후 R1 gradient penalty를 제안하여 수렴 조건을 개선하였다.

> **핵심**: GAN 학습이 불안정한 건 구현 잘못이 아니라, 수학적으로 수렴이 보장되지 않는 게임 구조이기 때문이다.

---

## 제2장: 기존 해결책들과 한계 (선행연구)

### 2.1 WGAN — Wasserstein GAN

**Arjovsky et al. (2017), "Wasserstein GAN"**

#### 왜 나왔는가

기존 GAN이 사용하는 Jensen-Shannon Divergence(JSD)의 근본적 결함에 주목했다. 두 분포가 겹치지 않을 때:

$$\text{JS}(p_{\text{data}} \| p_G) = \log 2 \quad (\text{상수})$$

분포가 겹치지 않으면 JSD는 항상 $\log 2$로 일정하며, 이는 gradient가 0임을 의미한다. 생성자가 진짜 분포와 얼마나 멀리 있든 학습 신호가 없다.

#### 핵심 아이디어

Wasserstein 거리(Earth Mover's Distance, EMD)로 대체:

$$W(p, q) = \inf_{\gamma \in \Pi(p,q)} \mathbb{E}_{(x,y) \sim \gamma} [\|x - y\|]$$

직관적으로는 "분포 $p$를 분포 $q$로 옮기는 데 드는 최소 운반 비용"이다. 두 분포가 겹치지 않아도 거리가 연속적으로 측정된다.

Wasserstein 거리를 추정하려면 판별자(이제 "critic"이라 부름)가 **1-Lipschitz 함수**여야 한다:

$$\|D(x) - D(y)\| \leq \|x - y\| \quad \forall x, y$$

실용적 구현: **가중치 클리핑(weight clipping)**으로 $|w| \leq c$ 제약.

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| 분포가 겹치지 않아도 의미있는 gradient | 가중치 클리핑이 gradient를 왜곡 |
| 학습 곡선이 품질과 상관관계 있음 | gradient 소실 또는 폭발 유발 가능 |
| 모드 붕괴 완화 | 클리핑 상수 $c$ 설정이 민감 |

#### ATS와의 관계

WGAN은 판별자의 가중치 자체를 제약하여 Lipschitz 조건을 충족시킨다. ATS는 가중치를 건드리지 않고 logit의 스케일을 실시간으로 조절한다. 두 방법은 서로 독립적이어서 조합 사용도 가능하다.

---

### 2.2 WGAN-GP — Gradient Penalty

**Gulrajani et al. (2017), "Improved Training of Wasserstein GANs"**

#### 왜 나왔는가

WGAN의 가중치 클리핑이 실제로는 학습을 방해한다는 관찰에서 출발했다. 클리핑은 gradient가 항상 최대값이나 최소값으로 수렴하게 만들어 판별자가 제대로 학습되지 않는다.

#### 핵심 아이디어

가중치를 제약하는 대신, gradient 자체에 페널티를 준다:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{WGAN}} + \lambda \cdot \mathbb{E}_{\hat{x} \sim p_{\hat{x}}}\left[(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1)^2\right]$$

여기서 $\hat{x}$는 진짜 데이터와 가짜 데이터 사이의 선형 보간 점이다:

$$\hat{x} = \epsilon x_{\text{real}} + (1 - \epsilon) G(z), \quad \epsilon \sim \text{Uniform}[0,1]$$

"이 점들에서 판별자의 gradient norm이 1에 가깝도록 패널티를 주어라"는 것이다. 이것이 Lipschitz 조건을 직접 강제한다.

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| 가중치 클리핑보다 훨씬 안정적 | 매 스텝마다 별도 forward pass 필요 |
| gradient 소실/폭발 문제 해결 | 계산 비용 약 1.5배 증가 |
| 다양한 아키텍처에 적용 가능 | 보간 점 선택이 gradient penalty 품질에 영향 |

#### ATS와의 관계

WGAN-GP는 판별자 내부(가중치/gradient)에 직접 개입한다. ATS는 판별자 출력 이후(logit 스케일링)에만 개입한다. 즉:

```
WGAN-GP:  판별자 학습 중 → 내부 gradient를 제약
ATS:      생성자 손실 계산 시 → 판별자 출력을 스케일링
```

두 방법은 개입 지점이 다르므로 병행 적용이 가능하다.

---

### 2.3 Spectral Normalization — 스펙트럼 정규화

**Miyato et al. (2018), "Spectral Normalization for Generative Adversarial Networks"**

#### 왜 나왔는가

WGAN-GP의 gradient penalty는 계산 비용이 높다. 더 효율적으로 Lipschitz 조건을 충족시킬 방법을 찾았다.

#### 핵심 아이디어

판별자의 각 레이어 가중치 행렬 $W$를 그 행렬의 최대 특이값(spectral norm) $\sigma(W)$로 나눈다:

$$W_{\text{SN}} = \frac{W}{\sigma(W)}$$

여기서 $\sigma(W)$는 $W$의 최대 특이값이며, 이는 곧 행렬의 **연산자 노름(operator norm)**이다:

$$\sigma(W) = \max_{\|h\|_2 \leq 1} \|Wh\|_2$$

이 정규화를 모든 레이어에 적용하면 전체 판별자 함수의 Lipschitz 상수가 1로 제어된다:

$$\text{Lip}(D) = \prod_{\ell} \sigma(W_\ell) / \sigma(W_\ell) = 1$$

계산 효율: $\sigma(W)$는 Power Iteration을 한 번만 수행하면 근사값을 빠르게 구할 수 있다.

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| WGAN-GP보다 계산 효율적 | 사전에 고정된 제약 (학습 중 동적 조절 불가) |
| 구현이 단순 | 레이어별 스케일링이 전체 표현력을 제한 |
| BigGAN, StyleGAN 등에 기본 채택 | 최적 $\sigma$ 추정이 항상 정확하지 않음 |

#### ATS와의 관계

```
Spectral Normalization: 학습 전/중에 가중치 자체를 제약
                        → 판별자의 구조적 제약
ATS:                    학습 중 실시간으로 logit을 동적 스케일링
                        → 판별자의 출력 후처리
```

두 방법은 서로 독립적이다. SN을 적용한 판별자에 ATS를 추가로 적용하는 것도 가능하며, 이론적으로는 상호 보완적이다.

---

### 2.4 Improved Techniques for Training GANs — ATS의 직접적 선조

**Salimans et al. (2016), "Improved Techniques for Training GANs"**

#### 왜 나왔는가

GAN 학습을 실용적으로 안정화하는 여러 기법을 체계적으로 정리하고 제안했다. 이 논문이 이 연구의 직접적인 출발점이다.

#### 핵심 아이디어들

이 논문은 여러 기법을 제안했는데, 이 연구와 가장 직접적으로 관련된 것은 **One-sided Label Smoothing**이다:

**기존 방식:**
```
진짜 레이블 = 1.0
가짜 레이블 = 0.0
```

**Label Smoothing:**
```
진짜 레이블 = 0.9  (1.0 → 0.9로 낮춤)
가짜 레이블 = 0.0  (가짜는 그대로)
```

레이블을 부드럽게 만들면 판별자가 과도하게 확신하는 것을 방지한다:

$$\mathcal{L}_D = -[0.9 \cdot \log D(x) + 0.0 \cdot \log(1 - D(G(z)))]$$

직관: "진짜에 대한 판별자의 타겟을 100%에서 90%로 낮추면, 판별자가 너무 sharp해지는 것을 막을 수 있다."

그 외에도 다음 기법들을 제안했다:
- **Feature Matching**: 생성자가 판별자 중간 레이어의 통계를 맞추도록 학습
- **Minibatch Discrimination**: 배치 내 여러 샘플을 동시에 판단하여 모드 붕괴 방지
- **Inception Score (IS)**: 생성 이미지 품질 평가 지표 제안 (FID의 전신)

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| 구현이 매우 간단 | 고정된 스무딩 값 (0.9)이 항상 최적이 아님 |
| 판별자 과적합 방지 | 학습 상태에 관계없이 동일하게 적용됨 |
| 다양한 GAN 구조에 바로 적용 | 모드 붕괴 이후 회복 메커니즘 없음 |

#### ATS와의 관계: 이것이 핵심 연결고리

```
Label Smoothing (Salimans 2016):
  고정된 0.9로 판별자의 확신을 줄임
  → 항상, 모든 상황에서 동일하게 적용
  → 학습이 잘 되고 있어도, 붕괴 중이어도 동일

ATS (이 연구):
  T를 실시간으로 조절해서 판별자의 확신을 조절
  → 모드 붕괴 조짐이 있을 때만 강하게 개입
  → 정상 학습 중에는 약하게 개입

⟹ ATS = Label Smoothing의 동적(adaptive) 버전
```

수식으로 비교하면:

$$\text{Label Smoothing:} \quad \text{target} = 0.9 \quad (\text{고정})$$
$$\text{ATS:} \quad \text{logit\_scaled} = \frac{D(G(z))}{T(t)}, \quad T(t) \text{ 동적으로 변함}$$

---

### 2.5 Which Training Methods for GANs do actually Converge?

**Mescheder et al. (2018), ICML**

#### 왜 나왔는가

당시 여러 GAN 학습 기법이 제안되었지만, 어떤 것이 실제로 수학적으로 수렴하는지에 대한 이론적 분석이 부족했다. 이 논문은 GAN 학습 알고리즘의 수렴 조건을 수학적으로 분석했다.

#### 핵심 아이디어

GAN의 두 플레이어(G, D)가 동시에 gradient descent를 하는 것은 동역학 시스템(dynamical system)을 형성한다. 이를 벡터 필드 $F$로 표현하면:

$$\dot{\theta} = F(\theta) = \begin{pmatrix} -\nabla_G V \\ \nabla_D V \end{pmatrix}$$

이 시스템의 Jacobian이 허수 축에 고유값을 가지면 진동이 발생한다. 논문은 이 조건을 분석하여:

1. 단순한 GAN (original formulation)은 수렴이 보장되지 않음
2. WGAN도 weight clipping 하에서 수렴이 보장되지 않는 경우 있음
3. **R1 Gradient Penalty**를 추가하면 수렴 보장 조건 달성 가능:

$$\mathcal{L}_{R1} = \frac{\gamma}{2} \mathbb{E}_{x \sim p_{\text{data}}} \left[\|\nabla_x D(x)\|^2\right]$$

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| GAN 학습 불안정성의 수학적 근거 제공 | 이론 분석이 단순화된 가정 위에서 성립 |
| R1 penalty로 수렴 조건 달성 | 실제 복잡한 데이터에서 완벽한 수렴 어려움 |
| 다양한 GAN 변종의 수렴성 비교 | 계산 비용 추가 |

#### ATS와의 관계

이 논문은 ATS의 필요성을 가장 직접적으로 정당화한다. "GAN은 구조적으로 수렴이 보장되지 않는다"는 이 논문의 결론이 "그렇다면 학습 중 실시간 개입이 필요하다"는 ATS의 설계 동기가 된다. ATS는 R1 penalty와 다른 방식으로 불안정성에 개입하며, 두 방법을 함께 사용하는 것도 가능하다.

---

### 2.6 PacGAN — 묶음 판별

**Lin et al. (2018), "PacGAN: The Power of Two Samples in Generative Adversarial Networks"**

#### 왜 나왔는가

모드 붕괴를 이론적으로 분석한 결과, 단일 샘플을 판별하는 구조에서는 생성자가 특정 모드에만 집중해도 판별자가 이를 감지하기 어렵다는 것을 발견했다.

#### 핵심 아이디어

판별자가 단일 샘플이 아닌 $m$개의 샘플 묶음(pack)을 동시에 판별하게 한다:

$$D_{\text{pack}}: (x_1, x_2, \ldots, x_m) \rightarrow [0, 1]$$

모드 붕괴 상태에서 생성된 이미지 묶음은 다 비슷하므로 쉽게 감지된다:

```
모드 붕괴: D((1,1,1,1,1)) → "이것들이 다 같으니 가짜!" 감지 쉬움
정상 생성: D((3,7,2,9,1)) → "다양하니 진짜일 수도" → 구별 어려움
```

이론적으로 $m$-pack GAN은 mode collapse 문제가 없음이 증명되었다.

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| 모드 붕괴에 대한 이론적 보장 | 판별자 구조 자체를 변경해야 함 |
| 구현이 비교적 단순 | $m$ 값이 추가 하이퍼파라미터 |
| 기존 GAN 구조에 적용 가능 | 입력 크기 $m$배 증가 → 메모리 비용 |

#### ATS와의 관계

```
PacGAN: 판별자의 입력 구조를 변경
        → 새로운 아키텍처 필요
        → 기존 모델에 바로 적용 불가

ATS:    판별자 구조 변경 없음
        → 기존 어떤 GAN에도 logit / T 한 줄 추가로 적용
        → 아키텍처 독립적
```

---

### 2.7 Diffusion-GAN — 노이즈 어그멘테이션으로 분포 겹치기

**Wang et al. (ICLR 2023), "Diffusion-GAN: Training GANs with Diffusion"**

#### 왜 나왔는가

GAN 학습 불안정의 근본 원인 중 하나는 초기 학습 시 진짜 데이터 분포 $p_{data}$와 생성자 분포 $p_G$가 거의 겹치지 않는다는 점이다. 이 경우 판별자가 두 분포를 너무 쉽게 구별하여 gradient가 소실된다.

#### 핵심 아이디어

학습 중 진짜 이미지와 가짜 이미지 모두에 Diffusion 과정의 노이즈를 추가하여 두 분포를 인위적으로 겹치게 만든다:

$$x_t = \sqrt{\bar{\alpha}_t} \cdot x + \sqrt{1-\bar{\alpha}_t} \cdot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)$$

판별자는 원본 이미지가 아니라 노이즈가 추가된 이미지 $x_t$를 보게 되며, 초기에는 노이즈가 많아 두 분포가 많이 겹치고 학습이 진행될수록 노이즈가 줄어든다. 이를 통해 판별자의 gradient 소실을 방지한다.

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| 아키텍처 변경 없이 학습 안정화 | 노이즈 스케줄 하이퍼파라미터 추가 |
| 판별자 gradient 소실 방지 | 각 스텝에서 노이즈 추가 연산 비용 |
| 어떤 GAN에도 원칙적으로 적용 가능 | $\bar{\alpha}_t$ 스케줄 설계 필요 |

#### ATS와의 관계

```
공통점:
  - 둘 다 기존 GAN 아키텍처를 변경하지 않음
  - 둘 다 학습 안정화(판별자 "확신 완화")가 목표
  - 둘 다 판별자의 난이도를 조절하는 방식

차이점:
  Diffusion-GAN: 입력 이미지에 노이즈를 추가 (데이터 레벨 개입)
                 → 노이즈 스케줄 하이퍼파라미터 추가 필요
                 → 각 스텝 추가 계산 비용 발생

  ATS:           logit을 T로 나눔 (손실 함수 레벨 개입)
                 → T 하나만 추가
                 → 추가 계산 비용 거의 없음
                 → 어떤 GAN에도 즉시 한 줄로 적용 가능
```

두 방법 모두 "아키텍처 유지"라는 점에서 방향이 유사하나, Diffusion-GAN은 입력 데이터에 개입하고 ATS는 손실 함수 계산에만 개입한다는 점에서 구별된다.

---

### 2.8 DDGAN — Denoising Diffusion GANs

**Xiao et al. (ICLR 2022), "Tackling the Generative Learning Trilemma with Denoising Diffusion GANs"**

#### 왜 나왔는가

생성 모델에는 동시에 달성하기 어려운 세 가지 목표가 있다:

```
1. 품질 (Quality)    : 이미지가 얼마나 진짜 같은가
2. 다양성 (Diversity): 얼마나 다양한 이미지를 생성하는가
3. 속도 (Speed)      : 얼마나 빠르게 생성하는가
```

Diffusion model은 1, 2번은 뛰어나지만 수백~수천 스텝의 반복이 필요해 3번이 약하다. GAN은 3번은 뛰어나지만 1, 2번이 불안정하다.

#### 핵심 아이디어

GAN 구조로 Diffusion model의 각 역방향 스텝을 학습한다:

$$p_\theta(x_{t-1} | x_t) \approx \int q(x_{t-1} | x_t, x_0) q(x_0 | x_t) dx_0$$

판별자가 $(x_t, x_{t-1})$ 쌍이 진짜인지 가짜인지를 구별한다. 각 스텝이 GAN으로 학습되므로 샘플링이 빠르면서도 Diffusion의 다양성을 유지한다.

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| 품질 + 다양성 + 속도 세 가지 동시 달성 | 아키텍처가 크게 복잡해짐 |
| 생성 품질이 매우 높음 | 학습 난이도 높음 |
| SOTA 수준의 성능 | 하이퍼파라미터 수 많음 |

#### ATS와의 관계

```
DDGAN: 아키텍처 자체를 GAN + Diffusion 결합으로 복잡하게 변경
       → 새로운 학습 파이프라인 필요
       → 학습 비용 크게 증가

ATS:   기존 DCGAN 구조 그대로
       → logit / T 한 줄만 추가
       → 저자원 환경에서도 적용 가능
```

이 연구의 목표가 SOTA 달성이 아니라 저자원 환경에서의 개념검증임을 고려할 때, DDGAN은 비교 대상이라기보다 미래 방향으로서 참조된다.

---

### 2.9 DynGAN — 동적 클러스터링 (가장 유사한 선행연구)

**Luo & Yang (IEEE TPAMI 2024), "DynGAN: Solving Mode Collapse in GANs with Dynamic Clustering"**

#### 왜 나왔는가

모드 붕괴가 발생한 후에도 이를 감지하고 회복하는 메커니즘이 필요했다. 기존 방법들은 붕괴를 예방하는 데 집중했지만, 이미 붕괴된 후의 회복을 다루지 않았다.

#### 핵심 아이디어

```
1. 판별자 출력값을 분석하여 "어떤 모드가 빠졌나" 감지
2. 실제 데이터를 동적으로 클러스터링하여 빠진 모드의 데이터 식별
3. 빠진 모드의 데이터를 집중적으로 학습
4. 점진적으로 모든 모드를 커버하도록 학습
```

판별자 출력의 분포를 분석하여 생성자가 커버하지 못하는 모드를 식별하고, 조건부 생성을 통해 해당 모드를 추가 학습한다.

#### 장점과 한계

| 장점 | 한계 |
|------|------|
| 이미 발생한 모드 붕괴를 회복 가능 | 데이터 클러스터링 추가 비용 |
| 모드 수를 명시적으로 다룸 | 데이터 모드 수를 사전에 알아야 함 |
| 분류 기반으로 직관적 | 조건부 GAN으로 전환 필요 |

#### ATS와의 관계: 이것이 가장 가까운 선행연구

두 방법 모두 판별자 출력을 모니터링하여 모드 붕괴를 감지한다는 공통점이 있다:

| 비교 항목 | DynGAN | ATS |
|-----------|--------|-----|
| 감지 방법 | D 출력 분포 분석 | D(G(z))의 분산 |
| 개입 방식 | 데이터 재분배 + 추가 학습 | Temperature 조절 |
| 개입 레벨 | 데이터 레벨 | 손실 함수 레벨 |
| 모드 수 필요 여부 | 필요 | 불필요 |
| 구조 변경 | 조건부 GAN으로 변경 | 변경 없음 |
| 적용 용이성 | 새 파이프라인 필요 | 한 줄 추가 |

핵심 차이: DynGAN은 "어떤 모드가 빠졌는지"를 파악하여 데이터를 재구성하고, ATS는 "지금 다양성이 충분한가"만 파악하여 생성자의 탐색 강도를 조절한다.

---

### 2.10 기존 방법들의 공통 패턴과 한계 요약

지금까지 본 9개 논문을 방법론적으로 분류하면:

| 분류 | 방법 | 개입 위치 |
|------|------|-----------|
| 거리 함수 변경 | WGAN, WGAN-GP | 판별자 학습 목적함수 |
| 가중치 제약 | Spectral Normalization | 판별자 가중치 |
| 출력 소프트닝 | Label Smoothing | 판별자 타겟 레이블 (고정) |
| 구조 변경 | PacGAN, DDGAN | 판별자/생성자 아키텍처 |
| 노이즈 어그멘테이션 | Diffusion-GAN | 입력 이미지 (노이즈 추가) |
| 데이터 재구성 | DynGAN | 학습 데이터 분배 |
| **동적 logit 스케일링** | **ATS (이 연구)** | **생성자 손실 입력 (동적)** |

공통 한계:
- 구조 변경이 필요하거나 (PacGAN, DDGAN)
- 판별자 내부에 개입하거나 (WGAN, WGAN-GP, SN)
- 고정되거나 추가 하이퍼파라미터가 필요하거나 (Label Smoothing, Diffusion-GAN)
- 학습 상태에 동적으로 반응하지 않음

---

## 제3장: 이 연구의 아이디어 — "구조 건드리지 말고 logit만 조절하자"

### 3.1 문제 재정의: 뭐가 핵심인가

앞서 본 모든 문제를 분석하면 다음과 같은 공통 패턴이 보인다:

```
기울기 소실:
  원인: 판별자가 너무 강해서 D(G(z)) ≈ 0
  결과: loss_G ≈ 0, 생성자 학습 멈춤

모드 붕괴:
  원인: 생성자가 탐색을 멈추고 특정 모드에 집중
  결과: D(G(z))의 분산 ≈ 0 (모두 같은 이미지)

공통 근원: 생성자가 받는 학습 신호의 "적절성"이 유지되지 않음
```

**새로운 질문**: "판별자의 구조나 가중치를 건드리지 않고, 판별자가 생성자에게 전달하는 신호의 강도만 조절할 수 없을까?"

---

### 3.2 아이디어의 출발: Label Smoothing에서 착안

Salimans et al. (2016)의 Label Smoothing이 효과적인 이유를 다시 생각해보자.

레이블을 1.0에서 0.9로 낮추면 판별자가 "100% 확신"에서 "90% 확신"으로 제한된다. 그러면 경계에서의 gradient가 살아있어 생성자가 학습할 수 있다.

그렇다면: **레이블을 직접 낮추는 대신, logit을 나누면 어떨까?**

$$\text{logit\_scaled} = \frac{D(G(z))}{T}$$

sigmoid 함수의 성질에 의해:

$$\sigma\left(\frac{\ell}{T}\right) = \frac{1}{1 + e^{-\ell/T}}$$

$T > 1$이면 출력이 0.5에 가까워진다 (확신 줄어듦).  
$T < 1$이면 출력이 0 또는 1에 가까워진다 (확신 강해짐).

이는 Label Smoothing과 같은 효과지만, **T를 실시간으로 조절**할 수 있다.

---

### 3.3 동적 조절: T를 언제 올리고 내리나

모드 붕괴를 감지하는 핵심 관찰:

```
정상 학습 중:
  이미지마다 D 점수가 다름 (다양한 이미지 생성)
  → Var[D(G(z))] 크다

모드 붕괴 중:
  이미지가 다 비슷하니 D 점수도 비슷함
  → Var[D(G(z))] ≈ 0
```

따라서 **분산 신호**:

$$S(t) = \text{Var}_{z \sim p_z}[D(G(z))]$$

절대 분산값은 아키텍처/데이터셋마다 스케일이 달라 직접 비교가 어렵기 때문에,
지수이동평균(EMA)으로 정규화한다:

$$\bar{S}(t) = \alpha \cdot \bar{S}(t-1) + (1-\alpha) \cdot S(t), \quad \alpha = 0.95$$

$$S_{\text{norm}}(t) = \frac{S(t)}{\bar{S}(t)}$$

이 값을 매 스텝 측정하여:

$$T(t+1) = \begin{cases} \min(T(t) \cdot r_{\text{heat}},\; T_{\max}) & \text{if } \dfrac{S(t)}{\bar{S}(t)} < \tau \text{ for } k \text{ consecutive steps} \\ \max(T(t) \cdot r_{\text{cool}},\; T_{\min}) & \text{otherwise} \end{cases}$$

기본값: $\tau = 0.8$, $k = 5$, $r_{\text{heat}} = 1.3$, $r_{\text{cool}} = 0.99$

생성자 손실에만 적용:

```python
# 판별자 학습: T 적용 없음 (판별자의 판단 기준 유지)
loss_D = BCE(D(real), 1) + BCE(D(fake), 0)

# 생성자 학습: T 적용
S_t = Var(D(G(z)))
S_norm = S_t / S_bar
T = ATS.update(S_norm)
loss_G = BCE(D(G(z)) / T, 1)
```

---

### 3.4 [사후 발견] 알고 보니 Boltzmann 분포와 수학적으로 동일했다

`logit / T`를 적용한 분포를 수식으로 쓰면:

$$p_T(G(z)) \propto \exp\left(\frac{D(G(z))}{T}\right)$$

이것은 생성자가 내재적으로 정의하는 "T 온도에서 판별자 점수가 높은 이미지를 선호하는 확률 분포"다.

통계역학의 **볼츠만 분포(Boltzmann Distribution)**:

$$p_T(x) = \frac{1}{Z(T)} \exp\left(-\frac{E(x)}{T}\right)$$

두 식을 비교하면:

| 통계역학 | GAN (ATS) |
|----------|-----------|
| 입자 상태 $x$ | 생성 이미지 $G(z)$ |
| 에너지 $E(x)$ | $-D(G(z))$ (판별자 점수의 음수) |
| 낮은 에너지 선호 | 높은 $D$ 점수 선호 |
| 온도 $T$ | 온도 $T$ |
| $Z(T)$ = 분배함수 | 정규화 상수 |

**수학적으로 완전히 동일한 형태다.** 에너지를 $E(x) = -D(G(z))$로 정의하면:

$$\exp\left(\frac{D(G(z))}{T}\right) = \exp\left(-\frac{E(x)}{T}\right)$$

> **이 발견의 의미**: `logit / T`를 나누는 아이디어는 Label Smoothing에서 직관적으로 착안했지만, 수식을 정리해보니 150년간 물리학에서 검증된 볼츠만 분포와 수학적으로 동일한 형태였다. 단순한 휴리스틱이 아니라 통계역학이 이론적 근거를 제공한다.

---

## 제4장: 열역학 이론과의 대응 (이론적 근거)

### 4.1 볼츠만 분포: 온도 하나로 "집중 vs 분산"을 제어

물리학에서 온도 $T$의 역할:

$$T \text{ 낮음} \; \Rightarrow \; \text{낮은 에너지 상태로 집중} \; \Rightarrow \; \text{질서 (결정, 동결)}$$
$$T \text{ 높음} \; \Rightarrow \; \text{모든 상태를 균등하게 탐색} \; \Rightarrow \; \text{무질서 (기체)}$$

GAN에서 $T$의 역할:

$$T \text{ 낮음} \; \Rightarrow \; D \text{ 점수 높은 이미지에 집중} \; \Rightarrow \; \text{모드 붕괴 위험}$$
$$T \text{ 높음} \; \Rightarrow \; \text{다양한 이미지 탐색} \; \Rightarrow \; \text{다양성 회복}$$

물리학의 "동결(phase transition)"이 GAN의 "모드 붕괴"에 대응된다. 이것이 단순한 비유가 아니라 수학적으로 동일한 구조를 공유한다는 것이 이 연구의 핵심 발견이다.

---

### 4.2 요동-응답 정리: 왜 분산을 모니터링하는가

분산을 모니터링하는 이유에도 열역학적 근거가 있다.

**요동-응답 정리(Fluctuation-Response Theorem)**:

$$\frac{\partial U}{\partial \beta} = -\text{Var}[E(x)]$$

여기서 $U = \mathbb{E}[E(x)]$는 내부 에너지, $\beta = 1/T$는 역온도이다.

이 정리가 말하는 것: "시스템의 에너지 분산이 시스템이 온도 변화에 반응할 수 있는 능력을 정량화한다."

GAN에 적용:

$$\frac{\partial \mathbb{E}[-D(G(z))]}{\partial \beta} = -\text{Var}[D(G(z))]$$

풀어쓰면:

```
분산이 0이면:
  → β(온도)를 아무리 바꿔도 시스템이 반응 안 함
  → 생성자가 어떤 학습 신호를 받아도 변하지 않음
  → 동결 = 모드 붕괴

분산이 크면:
  → 온도 변화에 시스템이 민감하게 반응
  → ATS의 온도 조절이 효과를 발휘함
  → 정상 학습 가능
```

**"왜 하필 분산이냐?"**에 대한 이론적 답이 여기서 나온다: 분산은 시스템이 외부 개입(온도 조절)에 반응할 수 있는 능력을 정확히 측정하기 때문이다.

주의: 위 관계는 볼츠만 분포 하에서 에너지 $E(x) = -D(G(z))$를 사용할 때 성립하는 수식이다. 실제 GAN 학습에서 이 관계가 엄밀하게 성립하는지는 추가 검증이 필요하며, 이 연구에서는 이 관계를 "분산 모니터링의 이론적 동기"로 사용한다.

---

### 4.3 자유 에너지와 품질-다양성 트레이드오프

통계역학의 **자유 에너지(Free Energy)**:

$$F = U - TS$$

여기서 $U$는 내부 에너지, $T$는 온도, $S$는 엔트로피.

자유 에너지는 시스템이 최소화하려는 양이다. GAN에 대응:

$$F_{\text{GAN}} = \underbrace{-\mathbb{E}[D(G(z))]}_{\text{에너지: 품질}} - T \cdot \underbrace{H[G(z)]}_{\text{엔트로피: 다양성}}$$

| 물리학 | GAN |
|--------|-----|
| 내부 에너지 $U$ | 품질 손실 (-D 점수) |
| 엔트로피 $S$ | 생성 이미지의 다양성 |
| 자유 에너지 $F$ | 품질-다양성 트레이드오프 |

온도 $T$가 바로 "품질과 다양성 중 무엇을 얼마나 중시하는가"의 균형점이다:

$$T \text{ 낮음} \; \Rightarrow \; F \approx U \; \Rightarrow \; \text{품질 우선, 다양성 희생}$$
$$T \text{ 높음} \; \Rightarrow \; F \approx -TS \; \Rightarrow \; \text{다양성 우선, 품질 다소 희생}$$

ATS는 이 트레이드오프를 학습 상태에 따라 동적으로 조절한다.

---

### 4.4 Simulated Annealing과의 차이

Simulated Annealing(SA)은 최적화 알고리즘으로 온도를 사용한다. ATS와 비교:

| 특성 | Simulated Annealing | ATS |
|------|---------------------|-----|
| 온도 스케줄 | **단조 감소** (항상 내려감) | **비단조** (올라갔다 내려갈 수 있음) |
| 목표 | 단일 최적해 탐색 | 모드 붕괴 방지 + 수렴 |
| 반응 | 사전 정의된 스케줄 | 실시간 학습 상태에 반응 |
| 재가열 | 없음 | 있음 (모드 붕괴 감지 시) |

ATS의 핵심 차이: SA는 온도를 일방적으로 낮추지만, ATS는 분산 모니터링을 통해 필요할 때 **온도를 다시 올린다(재가열)**. 이 비단조 스케줄이 ATS의 핵심 기여 중 하나다.

---



## 제5장: ATS 메커니즘 상세 설명

### 5.1 전체 아키텍처

```
입력: 랜덤 노이즈 z ~ N(0, I) (100차원)
         ↓
Generator G (DCGAN):
  ConvTranspose2d(100 → 256, kernel=4)
  BatchNorm2d + ReLU
  ConvTranspose2d(256 → 128, kernel=4, stride=2)
  BatchNorm2d + ReLU
  ConvTranspose2d(128 → 64, kernel=4, stride=2)
  BatchNorm2d + ReLU
  ConvTranspose2d(64 → 1, kernel=4, stride=2, padding=3)
  Tanh → 출력: 28×28 이미지 (값 범위 [-1, 1])
         ↓
Discriminator D (DCGAN):
  Conv2d(1 → 64, kernel=4, stride=2, padding=3)
  LeakyReLU(0.2)
  Conv2d(64 → 128, kernel=4, stride=2)
  BatchNorm2d + LeakyReLU(0.2)
  Conv2d(128 → 256, kernel=4, stride=2)
  BatchNorm2d + LeakyReLU(0.2)
  Conv2d(256 → 1, kernel=4, stride=1)
  → 출력: 스칼라 logit (sigmoid 없음, raw logit)
         ↓
ATS Controller:
  S(t) = Var[D(G(z))] 계산
  S̄(t) = EMA(S(t))
  S_norm(t) = S(t) / S̄(t)
  T 업데이트 (S_norm 기준)
  logit_scaled = logit / T
```

---

### 5.2 ATS 컨트롤러 상세

ATS 컨트롤러의 상태 변수:

- $T$: 현재 온도 (초기값 $T_0 = 1.0$)
- $\bar{S}$: $S(t)$의 지수이동평균(EMA)
- `low_count`: $S_{\text{norm}}(t) < \tau$가 연속으로 발생한 횟수
- `steps_since_reheat`: 마지막 재가열 이후 경과 스텝 수

업데이트 알고리즘:

```
매 생성자 학습 스텝마다:

1. S(t) = Var[D(G(z))] 계산

2. S̄(t) 업데이트
   if S̄ is None:
     S̄ ← S(t)
   else:
     S̄ ← α·S̄ + (1−α)·S(t)      # α = 0.95

   S_norm(t) ← S(t) / (S̄ + ε)     # ε = 1e-8

3. if S_norm(t) < τ:
       low_count += 1
   else:
       low_count = 0

4. if low_count ≥ k AND steps_since_reheat ≥ cooldown:
       T ← min(T × r_heat, T_max)   # 재가열
       low_count = 0
       steps_since_reheat = 0
   else:
       T ← max(T × r_cool, T_min)   # 냉각
       steps_since_reheat += 1

5. logit_scaled = D(G(z)) / T
   loss_G = BCEWithLogitsLoss(logit_scaled, 1)
```

기본 하이퍼파라미터:

| 파라미터 | 기본값 | 의미 |
|----------|--------|------|
| $\tau$ | 0.8 | 정규화 분산 임계값 ($S(t)/\bar{S}(t) < \tau$이면 재가열 후보) |
| $k$ | 5 | 재가열 트리거를 위한 연속 저분산 스텝 수 |
| cooldown | 20 | 재가열 후 최소 대기 스텝 |
| $\alpha$ | 0.95 | $\bar{S}(t)$ EMA 감쇠율 |
| $T_0$ | 1.0 | 초기 온도 |
| $T_{\min}$ | 0.5 | 최소 온도 (최대 확신) |
| $T_{\max}$ | 2.0 | 최대 온도 (최대 탐색) |
| $r_{\text{heat}}$ | 1.3 | 재가열 배율 |
| $r_{\text{cool}}$ | 0.99 | 냉각 배율 |

---

### 5.3 구현 코드 (핵심 부분)

```python
class ATSController:
  def __init__(self, tau=0.8, k=5, cooldown=20,
                 T_init=1.0, T_min=0.5, T_max=2.0,
         anneal_factor=0.99, reheat_factor=1.3,
         ema_decay=0.95):
        self.tau = tau
        self.k = k
        self.cooldown = cooldown
        self.T = T_init
        self.T_min = T_min
        self.T_max = T_max
        self.anneal_factor = anneal_factor
        self.reheat_factor = reheat_factor
    self.ema_decay = ema_decay
        self._low_count = 0
    self._steps_since_reheat = cooldown
    self._s_mean = None

  def step(self, logits_fake: torch.Tensor) -> tuple:
        with torch.no_grad():
            s = float(logits_fake.var().item())

    if self._s_mean is None:
      self._s_mean = s if s > 0 else 1.0

    self._s_mean = (self.ema_decay * self._s_mean
            + (1.0 - self.ema_decay) * s)
    s_norm = s / (self._s_mean + 1e-8)

    if s_norm < self.tau:
            self._low_count += 1
        else:
            self._low_count = 0

        if self._low_count >= self.k and self._steps_since_reheat >= self.cooldown:
            self.T = min(self.T * self.reheat_factor, self.T_max)
            self._low_count = 0
            self._steps_since_reheat = 0
        else:
            self.T = max(self.T * self.anneal_factor, self.T_min)
            self._steps_since_reheat += 1

        return self.T, s

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.T
```

학습 루프에서의 사용:

```python
# 판별자 학습 (T 적용 없음)
logits_real = D(real)
logits_fake_D = D(G(z).detach())
loss_D = BCE(logits_real, real_label) + BCE(logits_fake_D, fake_label)
loss_D.backward()
opt_D.step()

# 생성자 학습 (T 적용)
logits_fake_G = D(G(z))
T, s_t = ats.step(logits_fake_G.detach()) # 정규화 분산 기반 T 업데이트
logits_scaled = ats.scale(logits_fake_G)  # logit / T
loss_G = BCE(logits_scaled, real_label)
loss_G.backward()
opt_G.step()
```

**왜 판별자 손실에는 T를 쓰지 않는가?**

판별자의 역할은 진짜와 가짜를 정확히 구별하는 것이다. 판별자의 decision boundary를 왜곡하면 판별자 자체의 학습이 불안정해진다. ATS의 목표는 "생성자가 받는 신호"를 조절하는 것이지, "판별자의 판단 기준"을 바꾸는 것이 아니다.

---

### 5.4 학습 모니터링

학습 중 매 스텝마다 로그를 저장한다:

```json
{
  "steps": [
    {
      "epoch": 1,
      "step": 0,
      "global_step": 1,
      "loss_D": 1.386,
      "loss_G": 0.693,
      "T": 0.99,
      "S_t": 0.0032
    }
  ]
}
```

이 로그를 `plot_beta.py`로 시각화하면:
- $T(t)$와 $\beta(t) = 1/T(t)$ 변화 곡선
- $S(t)$ vs 임계값 $\tau$ 시각화
- ATS vs Baseline 손실 곡선 비교
- 재가열 발생 시점 표시

---

## 제6장: 실험 설계

### 6.1 실험 목표

1. Fixed ATS가 Baseline DCGAN 대비 FID를 개선하는가?
2. Warmup ATS가 초기 학습 안정성 및 재가열 패턴에 이점을 주는가?
3. 세 조건(Baseline/Fixed/Warmup)에서 생성 이미지 다양성이 유지되는가?
4. $T(t)$ 동역학이 학습 상태와 어떻게 연관되는가?

### 6.2 실험 환경

```
데이터셋: MNIST (28×28 그레이스케일, 60,000장)
          Fashion-MNIST (28×28 그레이스케일, 60,000장)
아키텍처: DCGAN (Generator + Discriminator, §5.1 참조)
에폭:     20
배치 크기: 128
학습률:   2×10⁻⁴ (Adam, β₁=0.5, β₂=0.999)
시드:     42, 123, 456 (각 조건을 3회 반복)
보고:     시드별 결과의 평균 ± 표준편차
```

### 6.3 비교 실험 (3-Arm Ablation)

**조건 1: Baseline (ATS 없음)**

```bash
python tgan_ats.py --epochs 20 --seed 42 --no_ats --dataset mnist
```

**조건 2: Fixed ATS (권장 기본값)**

```bash
python tgan_ats.py --epochs 20 --seed 42 --dataset mnist \
  --ats_t_min 1.0 --ats_anneal_factor 0.995
```

**조건 3: Warmup ATS (초기 안정화)**

```bash
python tgan_ats.py --epochs 20 --seed 42 --dataset mnist \
  --ats_t_min 1.0 --ats_anneal_factor 0.995 --ats_warmup_epochs 2
```

세 조건의 차이는 ATS 적용 방식(비활성/고정/워밍업)뿐이며, 나머지 조건(아키텍처, 학습률, 배치 크기, 시드)은 동일하다.

### 6.4 평가 지표

**FID (Fréchet Inception Distance)** ↓ (낮을수록 좋음)

$$\text{FID} = \|\mu_r - \mu_g\|^2 + \text{tr}\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right)$$

InceptionV3로 추출한 특징 벡터의 분포 간 거리. 진짜 이미지 10,000장과 생성 이미지 10,000장을 비교한다.

```bash
python tgan_ats.py --epochs 20 --seed 42
python eval_fid.py --gen_dir runs_ats/fid_samples --limit 10000
```

**IS (Inception Score)** ↑ (높을수록 좋음)

생성 샘플의 분류 신뢰도와 샘플 간 다양성을 함께 반영한다.

**KID (Kernel Inception Distance)** ↓ (낮을수록 좋음)

MMD 기반 거리로, 소표본에서도 FID 대비 안정적으로 비교 가능하다.

**Precision / Recall (GAN distribution metrics)**

- Precision ↑: 생성 샘플의 품질(진짜 분포에 얼마나 정확히 위치하는가)
- Recall ↑: 생성 분포의 커버리지(진짜 분포 모드를 얼마나 넓게 포괄하는가)

> [!WARNING] **최근 골치 아팠던 문제 해결! (Pixel P/R 도입)**
> 처음에 `torch-fidelity`로 InceptionV3 기반 Precision/Recall을 뽑았더니 MNIST에서 죄다 **0.0**이 나와서 당황했다. 알고 보니 InceptionV3는 개, 고양이 같은 ImageNet(컬러)용이라 흑백 숫자 이미지에선 특징을 제대로 못 뽑는 바보가 되는 거였다. 
> → 그래서 픽셀 공간에서 직접 k-NN(최근접 이웃)을 구하는 `pixel_precision`, `pixel_recall` 측정 툴을 만들어서(`train_gan_family.py`에 추가), 흑백에서도 제대로 된 수치가 나오게 고쳤다!

**Mean Pairwise L2 Distance (MPL2)** ↑ (높을수록 좋음)

생성된 이미지 배치 내 모든 쌍의 L2 거리 평균:

$$\text{MPL2} = \frac{1}{\binom{N}{2}} \sum_{i<j} \|G(z_i) - G(z_j)\|_2$$

이 값이 높으면 생성 이미지가 다양함을, 낮으면 모드 붕괴 경향이 있음을 나타낸다.

```bash
python metrics_simple.py --gen_dir runs_ats/fid_samples
```

다중 지표를 한 번에 산출하려면:

```bash
python eval_metrics_extended.py \
  --gen_dir runs_ats/fid_samples \
  --dataset mnist \
  --limit 10000 \
  --out runs_ats/metrics_extended.json
```

### 6.5 실험 구성 (대혁신: 14개 범용 모델)

초기에는 그냥 DCGAN에만 ATS를 붙여봤는데, 곰곰이 생각해보니 "이거 로짓 단계에서만 작동하잖아? 그럼 가중치 건드리는 다른 SOTA 모델(SNGAN 등)에도 다 붙일 수 있는 거 아냐?" 하는 통찰이 왔다.
그래서 아키텍처에 종속되지 않는 **범용 플러그인(Plug-in) 구조**로 싹 뜯어고쳤다.

이제 이름 뒤에 `_fixed`나 `_warmup`만 붙이면 어떤 모델이든 찰떡같이 ATS가 적용된다!
최종적으로 벤치마크할 **14개 모델 리스트** (전체 모델 시드별 테스트를 위해 `suite_config_budget20.json` 세팅됨):
1. `dcgan`, `tdan_fixed`(DCGAN+ATS), `tdan_warmup`(DCGAN+ATS)
2. `wgan_gp`, `wgan_gp_fixed`, `wgan_gp_warmup`
3. `sngan`, `sngan_fixed`, `sngan_warmup` (← **이거 성능 오르면 논문 킬러 결과됨!**)
4. `diffusion_gan`, `diffusion_gan_fixed`, `diffusion_gan_warmup`
5. `dyngan`, `improvedteq`

우선 논문에 가장 중요한 **SNGAN vs SNGAN+ATS (CIFAR-10)** 결과만 퀵하게 보려고 핵심 모델명만 추린 `suite_config_priority.json`으로 런팟(Runpod)에서 실험을 돌릴 예정이다.

| Arm | 핵심 설정 (예: `sngan_fixed`를 호출하면 내부적으로 이렇게 동작) |
|-----|----------|
| Original | 원본 SNGAN 그대로 동작 |
| Fixed ATS | `--ats_t_min 1.0 --ats_anneal_factor 0.995` 를 강제로 주입 |
| Warmup ATS | Fixed + `--ats_warmup_epochs 5` 를 강제로 주입 |

각 Arm은 데이터셋과 시드로 반복하여 평균 ± 표준편차를 보고한다.

```bash
python run_experiments.py --epochs 20
```

### 6.6 T(t) 동역학 시각화

학습 중 $T(t)$, $S(t)$, 손실 변화를 분석한다:

```bash
python plot_beta.py \
    --log_path runs_ats/training_log.json \
    --compare runs_baseline/training_log.json
```

생성되는 그래프:
- $T(t)$ 곡선: 재가열/냉각 패턴 시각화
- $S_{\text{norm}}(t)$ vs $\tau$ 임계값: 상대적 분산 급락 감지 시점
- Fixed/Warmup vs Baseline 손실 비교
- 재가열 발생 시점 및 빈도

### 6.7 최종 실험 결과 (5-Arm, 완료)

본 절의 결과는 5-arm 설정( baseline / original / fixed / warmup / pid )에 대해,
각 데이터셋에서 3 seeds(42, 123, 456) 반복 실험으로 얻은 최종 FID이다.

#### 6.7.1 MNIST (3 seeds)

| 방법 | seed42 | seed123 | seed456 | 평균 ± std |
|------|--------|---------|---------|------------|
| Baseline | 9.7510 | 7.1640 | 8.8555 | **8.5902 ± 1.3138** |
| Original ATS (T_min=0.5) | 9.7926 | 9.1620 | 11.7778 | **10.2441 ± 1.3651** |
| Fixed ATS (T_min=1.0) | 7.2424 | 7.4009 | 9.9181 | **8.1871 ± 1.5012** |
| Warmup ATS (2 epoch) | 7.6953 | 7.0996 | 8.7680 | **7.8543 ± 0.8455** |
| PID ATS (warmup+PID) | 6.3805 | 7.1678 | 9.5264 | **7.6916 ± 1.6370** |

#### 6.7.2 Fashion-MNIST (3 seeds)

| 방법 | seed42 | seed123 | seed456 | 평균 ± std |
|------|--------|---------|---------|------------|
| Baseline | 14.2194 | 14.5641 | 13.7389 | **14.1741 ± 0.4145** |
| Original ATS (T_min=0.5) | 13.7164 | 13.4999 | 13.7754 | **13.6639 ± 0.1451** |
| Fixed ATS (T_min=1.0) | 12.9634 | 14.2343 | 13.6299 | **13.6092 ± 0.6357** |
| Warmup ATS (2 epoch) | 14.1123 | 13.9981 | 14.1359 | **14.0821 ± 0.0737** |
| PID ATS (warmup+PID) | 13.8598 | 14.0831 | 14.3006 | **14.0812 ± 0.2204** |

#### 6.7.3 핵심 요약

- MNIST 단일 기준 최저 평균 FID는 **PID ATS (7.6916)**
- Fashion-MNIST 단일 기준 최저 평균 FID는 **Fixed ATS (13.6092)**
- 두 데이터셋을 함께 볼 때 가장 안정적인 선택은 **Fixed ATS**
- 운영/재검증 단계에서는 복잡도를 줄이기 위해 **baseline/fixed/warmup 3-arm**을 기본 프로토콜로 채택한다.

---

## 제7장: 실험 기반 해석

### 7.1 왜 T를 내리면 안 되는가

본 구현의 generator loss는 discriminator logits에 대해 $z/T$ 스케일링을 사용한다.

$$
\mathcal{L}_G = \mathrm{BCE}(\sigma(z/T), 1)
$$

이때,

- $T < 1$ 이면 $|z/T|$가 커져 sigmoid가 더 포화됨 (sharpening)
- $T > 1$ 이면 $|z/T|$가 작아져 sigmoid가 완만해짐 (softening)

즉, 현재 정의에서는 "온도를 내리면 완화"가 아니라 **반대로 판별자 신호가 과격해진다**.
Original ATS(T_min=0.5)가 악화된 이유가 여기에 있다.

### 7.2 실험으로 검증된 사실

1. Original ATS는 MNIST에서 Baseline보다 나빠졌다.
2. T_min을 1.0으로 고정한 Fixed ATS는 MNIST/Fashion 모두에서 평균 FID가 개선되었다.
3. Warmup과 PID는 MNIST에서는 효과가 있으나, Fashion에서는 Fixed 대비 우위가 명확하지 않았다.

### 7.3 최종 권고

- **실무 기본값(권장)**: Fixed ATS (T_min=1.0, anneal=0.995)
- **간결한 재검증 프로토콜**: Baseline / Fixed / Warmup (3-arm)
- **주의**: 본 구현에서 T<1은 완화가 아니라 sharpening이므로 기본값으로 사용하지 않는다.

---

## 제8장: 결론

이번 실험은 "ATS를 쓰면 무조건 좋아진다"가 아니라,
**온도 정의와 제어 방식이 맞아야 개선된다**는 점을 보여준다.

최종적으로:

1. 이론적으로는 $z/T$ 구조에서 T<1의 위험을 명확히 확인했다.
2. 실험적으로는 Fixed ATS가 두 데이터셋에서 가장 균형 잡힌 성능을 보였다.
3. PID ATS는 MNIST에서 최고 평균을 달성했지만 분산이 커서 범용 기본값으로는 보수적 해석이 필요하다.

---

## 제9장: 논문성 평가

### 9.1 강점

1. **문제 정의의 명확성**: GAN 학습 불안정성(모드 붕괴/기울기 소실)을 구체적인 제어 문제로 재정의했다.
2. **이론-구현 연결성**: `logit / T` 설계를 볼츠만 분포 및 요동-응답 프레임으로 연결했다.
3. **실증 구조의 확장성**: Baseline 대비 다중 arm 비교를 통해 음수 결과(Original)까지 해석 가능하게 구성했다.
4. **실무 기여 가능성**: 최종 권고안(Fixed, 3-arm 재검증 프로토콜)이 명확하다.

### 9.2 보완점

1. **평가지표 폭 확장 필요**: FID 외 precision/recall, class coverage 지표를 추가하면 주장 신뢰도가 높아진다.
2. **통계 검정 보강 필요**: seed 3회 평균 비교 외 효과크기/유의성 검정을 포함하면 논문 완성도가 올라간다.
3. **외부 데이터셋 일반화**: MNIST/Fashion 외 CIFAR-10 등으로 확장 검증이 필요하다.
4. **PID 파트의 본문 복잡도 관리**: 본문은 요약, 상세 게인 해석은 부록으로 분리하는 편이 가독성에 유리하다.

### 9.3 종합 평가

- **연구 아이디어 참신성**: 상
- **이론적 정합성**: 중상
- **실험 설계 적절성**: 중상
- **재현 가능성**: 상
- **논문 제출 준비도(현재 상태)**: **중상 (보완 후 상향 가능)**

권장 제출 전략은 "Fixed를 주결론으로 제시하고, Original/PID는 비교군 및 부록 중심으로 배치"하는 것이다.

---

## 참고문헌

1. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets. *Advances in Neural Information Processing Systems* (NeurIPS), 27.

2. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein GAN. *Proceedings of the 34th International Conference on Machine Learning* (ICML), 70, 214–223.

3. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). Improved training of Wasserstein GANs. *Advances in Neural Information Processing Systems* (NeurIPS), 30.

4. Miyato, T., Kataoka, T., Koyama, M., & Yoshida, Y. (2018). Spectral normalization for generative adversarial networks. *International Conference on Learning Representations* (ICLR).

5. Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., & Chen, X. (2016). Improved techniques for training GANs. *Advances in Neural Information Processing Systems* (NeurIPS), 29.

6. Mescheder, L., Geiger, A., & Nowozin, S. (2018). Which training methods for GANs do actually converge? *Proceedings of the 35th International Conference on Machine Learning* (ICML), 80, 3481–3490.

7. Lin, Z., Khetan, A., Fanti, G., & Oh, S. (2018). PacGAN: The power of two samples in generative adversarial networks. *Advances in Neural Information Processing Systems* (NeurIPS), 31.

8. Xiao, Z., Kreis, K., & Vahdat, A. (2022). Tackling the generative learning trilemma with denoising diffusion GANs. *International Conference on Learning Representations* (ICLR).

9. Wang, Z., Zheng, H., He, P., Chen, W., & Zhou, M. (2022). Diffusion-GAN: Training GANs with diffusion. In *International Conference on Learning Representations (ICLR)*, 2023. arXiv:2206.02262.

10. Luo, Y., & Yang, Z. (2024). DynGAN: Solving mode collapse in GANs with dynamic clustering. *IEEE Transactions on Pattern Analysis and Machine Intelligence* (TPAMI). DOI: 10.1109/TPAMI.2024.3367532.

11. Radford, A., Metz, L., & Chintala, S. (2015). Unsupervised representation learning with deep convolutional generative adversarial networks. *arXiv preprint* arXiv:1511.06434.

---


