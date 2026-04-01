# GAN-VFLS 수학적 기초 정리

## 0. 문서 목적

이 문서는 GAN-VFLS(Variance-Feedback Logit Scaling)의 핵심 수식을 엄밀하게 정리한다.  
핵심 목표는 다음 두 가지다.

1. 생성자 경로 로짓 스케일링이 기울기 거동에 주는 영향을 명시한다.
2. 분산 피드백 제어 규칙을 이산시간 관점에서 구조화한다.

---

## 1. 표기법

| 기호 | 의미 |
|------|------|
| $z \sim p(z)$ | 잠재변수 |
| $x=G(z)$ | 생성 샘플 |
| $\ell = D(x)$ | 판별자 raw logit |
| $c_t$ | 시점 $t$의 로짓 스케일 계수 ($c_t \ge 1$) |
| $S_{\text{real},t}$ | 실제 샘플 로짓 로그-분산 신호 |
| $S_{\text{fake},t}$ | 가짜 샘플 로짓 로그-분산 신호 |
| $\hat{S}_{\text{real},t},\hat{S}_{\text{fake},t}$ | 각각의 EMA 평활값 |
| $\Delta_t$ | 결손값 (Deficit): $\max(0, \hat{S}_{\text{real}} - \hat{S}_{\text{fake}})$ |
| $\tau$ | 결손값 임계값 |
| $k$ | 연속 고결손 카운트 임계치 |
| $\lambda_e$ | D loss 비상 브레이크 비율 |

문서에서는 논문 기호를 $c_t$로 통일한다. 구현 코드에서 같은 역할을 하는 변수명은 `T`다.

---

## 2. 기본 목적함수

생성자 업데이트에 쓰이는 non-saturating BCE를 다음처럼 둔다.

$$
\mathcal{L}_G(\ell) = -\log\sigma(\ell)
$$

VFLS를 적용하면 생성자 경로에서만:

$$
\mathcal{L}_{G,c}^{\mathrm{comp}}(\ell)
= c_t\cdot\left[-\log\sigma\left(\frac{\ell}{c_t}\right)\right]
$$

위 식은 BCE 기반 계열(DCGAN, SNGAN, Diffusion-GAN)에 대한 직접 유도식이다. WGAN-GP 계열은 생성자 목적이 $-\mathbb{E}[D(G(z))]$이므로, 구현에서는 같은 제어 원칙(생성자 경로 출력만 스케일링)을 유지한 확장형으로 적용한다.

판별자 목적함수는 원형을 유지하며, 제어 개입 지점은 생성자 경로로 한정된다.

---

## 3. 로짓 미분 분석

### 3.1. 1차 미분

$$
=\frac{\partial \mathcal{L}_{G,c}^{\mathrm{comp}}}{\partial \ell}
=
\sigma\left(\frac{\ell}{c_t}\right)-1
$$

이 식에서 관찰할 점은 두 가지다.

1. 손실 앞의 계수 $c_t$가 전체 기울기 크기를 보정한다.
2. 입력 $\ell/c_t$가 완만해져 포화 영역 진입 속도가 달라진다.

### 3.2. 시그모이드 미분

$$
\frac{d}{d\ell}\sigma\left(\frac{\ell}{c_t}\right)
=
\frac{1}{c_t}\sigma\left(\frac{\ell}{c_t}\right)
\left(1-\sigma\left(\frac{\ell}{c_t}\right)\right)
$$

$|\ell|$가 큰 구간에서 $c_t$를 키우면 입력 절대값이 작아져 극단 포화의 영향을 완화할 수 있다. 이 특성은 생성자 신호가 급격히 약해지는 구간을 완충하는 데 사용된다.

---

## 4. 결손값 기반 분산 피드백 제어 (Deficit-VFLS)

### 4.1. 상태량 정의

실제 샘플과 가짜 샘플 양쪽의 판별자 로짓 분산을 상태량으로 둔다.

$$
S_{\text{real},t} = \log\left(1 + \mathrm{Var}(\ell_{\text{real},t})\right), \quad
S_{\text{fake},t} = \log\left(1 + \mathrm{Var}(\ell_{\text{fake},t})\right)
$$

양 신호를 EMA로 평활한다.

$$
\hat{S}_{\text{real},t} = \gamma \hat{S}_{\text{real},t-1} + (1-\gamma)S_{\text{real},t}
$$

$$
\hat{S}_{\text{fake},t} = \gamma \hat{S}_{\text{fake},t-1} + (1-\gamma)S_{\text{fake},t}
$$

**결손값(Deficit)**은 실제 데이터 대비 생성 데이터의 다양성 부족을 정량화한다.

$$
\Delta_t = \max\left(0,\; \hat{S}_{\text{real},t} - \hat{S}_{\text{fake},t}\right)
$$

이 구조는 기존의 자기참조 정규화($S/\bar{S}$)를 폐기하고, 실제 데이터의 판별자 반응을 **실측 기준선**으로 사용한다. 이를 통해 데이터셋의 고유 난이도(판별자 수렴 속도)를 자연스럽게 상쇄한다.

### 4.2. 전이 규칙

결손값이 임계값보다 높은 상태가 $k$회 연속이면 스케일을 즉시 증폭한다.

$$
\text{if } \Delta_t > \tau \text{ for } k \text{ consecutive steps}: \quad
c_t \leftarrow \min(c_t \cdot 1.3,\; c_{\max})
$$

비대칭 감쇠: 결손값이 임계값의 절반 이하일 때(생성자가 충분히 건강할 때)만 감소시킨다.

$$
\text{if } \Delta_t < \tau \cdot 0.5: \quad
c_t \leftarrow \max(c_t \cdot 0.995,\; 1.0)
$$

$\tau \cdot 0.5 \le \Delta_t \le \tau$ 구간에서는 $c_t$를 유지한다. 이 비대칭 구조는 증폭 후 $c_t$가 즉시 하락하는 문제를 방지한다.

### 4.3. 비상 브레이크 (D loss 모니터링)

분산 신호는 느린 변화를 감지하는 데 효과적이지만, 급격한 붕괴에는 지연이 있다. 이를 보완하기 위해 D loss를 직접 모니터링한다.

D loss의 EMA를 추적하고, 현재 값이 EMA의 $\lambda_e$배 이하로 급락하면 즉시 $c_t = c_{\max}$로 설정한다.

$$
\text{if } L_D(t) < \lambda_e \cdot \overline{L_D}(t) \implies c_t \leftarrow c_{\max}
$$

### 4.4. 의사코드

```text
# Dual variance tracking (every step)
S_real = log1p(Var(logits_real))
S_fake = log1p(Var(logits_fake))
S_real_ema = gamma * S_real_ema + (1 - gamma) * S_real
S_fake_ema = gamma * S_fake_ema + (1 - gamma) * S_fake

# Deficit calculation
deficit = max(0, S_real_ema - S_fake_ema)

# Scale-up: sustained high deficit
if deficit > tau:
    high_count += 1
else:
    high_count = 0

if high_count >= k:
    c = min(c * 1.3, c_max)

# Asymmetric decay: only when generator is healthy
if deficit < tau * 0.5:
    c = max(c * 0.995, 1.0)

# Emergency brake (D loss monitoring)
if d_loss is not None:
    update d_loss_ema
    if d_loss < lambda_e * d_loss_ema:
        c = c_max
```

---

## 5. 파라미터 역할

| 파라미터 | 역할 | 실무 해석 |
|------|------|------|
| $\gamma$ | EMA 관성 (기본 0.95) | 클수록 현재 신호가 천천히 반영됨 |
| $\tau$ | 결손값 임계값 (기본 0.2) | 작을수록 민감하게 반응 |
| $k$ | 연속성 필터 (기본 5) | 잡음성 이벤트 억제 |
| $c_{\max}$ | 최대 스케일 계수 (기본 2.0) | 과잉 개입 상한 |
| $\lambda_e$ | 비상 브레이크 비율 (기본 0.3) | D loss 급락 감지 민감도 |

$\tau = 0.2$는 다중 데이터셋 캘리브레이션에서 도출되었다. MNIST(P90=0.10)의 정상 노이즈와 CIFAR-10(P90=0.46)의 붕괴 신호 사이에서 범용적으로 동작하는 값이다.

---

## 6. 코드 대응표

| 문서 기호 | 구현 변수 | 위치 |
|------|------|------|
| $\ell$ | `d_fake_g`, `d_real` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\ell/c_t$ | `self.scale(logits)` | `VFLSController.scale()` |
| $S_{\text{real},t}$ | `s_real = math.log1p(v_real)` | `VFLSController.step()` |
| $S_{\text{fake},t}$ | `s_fake = math.log1p(v_fake)` | `VFLSController.step()` |
| $\hat{S}_{\text{real},t}$ | `self._s_real_ema` | `VFLSController.step()` |
| $\hat{S}_{\text{fake},t}$ | `self._s_fake_ema` | `VFLSController.step()` |
| $\Delta_t$ | `deficit = max(0, s_real_ema - s_fake_ema)` | `VFLSController.step()` |
| $\tau, k$ | `self.tau`, `self.k` | `VFLSController.__init__()` |
| $\lambda_e$ | `self.emergency_ratio` | `VFLSController.__init__()` |

본 문서의 구현 대응표는 벤치마크 구현(`RUNPOD_SUITE/trainers/train_gan_family.py`)의 `VFLSController` 클래스를 기준으로 한다.

---

## 7. 보고 기준

학술 보고에서는 다음을 기본으로 권장한다.

1. 다중 시드 mean ± std를 기본 보고 형식으로 사용.
2. 데이터셋별 분산과 실패 케이스를 함께 기재.
3. 컨트롤러 이벤트(증폭 횟수, 간격) 로그 공개.
4. 베이스라인 대비 상대 개선률과 절대 지표를 동시 제공.

---

## 8. 한계

1. 파라미터 탐색 비용이 존재한다.
2. 고난도 데이터셋에서는 시드 민감도가 남을 수 있다.
3. 분산 신호만으로 모든 실패 모드를 포착하지 못할 수 있으며, 이를 보완하기 위해 D loss 비상 브레이크를 병행한다.

즉, VFLS는 "단독 해법"이라기보다 안정화 보조 모듈로 보는 것이 타당하다.

---

## 9. 참고문헌

1. Goodfellow, I., et al. (2014). Generative Adversarial Nets. NeurIPS.
2. Salimans, T., et al. (2016). Improved Techniques for Training GANs. NeurIPS.
3. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein GAN. ICML.
4. Gulrajani, I., et al. (2017). Improved Training of Wasserstein GANs. NeurIPS.
5. Miyato, T., et al. (2018). Spectral Normalization for GANs. ICLR.
6. Wang, Z., et al. (2023). Diffusion-GAN. ICLR.
7. Luo, Y., & Yang, Z. (2024). DynGAN. IEEE TPAMI.
