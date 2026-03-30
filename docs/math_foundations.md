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
| $S_t$ | 가짜 샘플 로짓 로그-분산 신호 |
| $\bar S$ | 초기 $N_b$ step 분산 평균 (고정 기준선) |
| $\hat S_t$ | 분산 EMA 평활값 |
| $\tau$ | 정규화 분산 임계값 |
| $\tau_{\text{safe}}$ | 비대칭 감쇠 안전 영역 임계값 |
| $k$ | 연속 저분산 카운트 임계치 |
| $\alpha_{\text{up}},\alpha_{\text{down}}$ | 스케일 증폭/감소 계수 |
| $N_b$ | 기준선 수집 step 수 |
| $\lambda_e$ | D loss 비상 브레이크 비율 |

문서에서는 논문 기호를 $c_t$로 통일한다. 구현 코드에서 같은 역할을 하는 레거시 변수명은 `T`다.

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

## 4. 분산 피드백 제어

### 4.1. 상태량 정의

가짜 샘플 로즿 분산을 상태량으로 둔다.

$$
S_t = \log\left(1 + \mathrm{Var}(\ell_{\text{fake},t})\right)
$$

기준값은 훈련 초기 $N_b$ step 동안 수집한 값의 평균으로 고정한다.

$$
\bar S = \frac{1}{N_b}\sum_{i=1}^{N_b} S_i
$$

캘리브레이션 이후에는 현재 값을 EMA로 평활하고 고정 기준값 대비 정규화한다.

$$
\hat S_t = \gamma \hat S_{t-1} + (1-\gamma)S_t
$$

$$
S_{\text{norm},t} = \frac{\hat S_t}{\bar S + \epsilon}
$$

이 구조는 기준값이 훈련 동태를 따라 표류하지 않으므로, 판별자의 점진적 강화(slow drift)를 감지할 수 있다.

### 4.2. 전이 규칙

정규화 분산이 임계값보다 낮은 상태가 $k$회 연속이면 스케일을 즉시 증폭한다.

$$
c_t \leftarrow \min(c_t \cdot \alpha_{\text{up}}, c_{\max})
$$

비대칭 감쇠: 정규화 분산이 안전 영역($S_{\text{norm}} > \tau_{\text{safe}}$)에 있을 때만 감소시킨다.

$$
c_t \leftarrow \max(c_t \cdot \alpha_{\text{down}}, c_{\min})
\quad \text{if } S_{\text{norm},t} > \tau_{\text{safe}}
$$

$\tau \le S_{\text{norm}} \le \tau_{\text{safe}}$ 구간에서는 $c_t$를 유지한다. 이 비대칭 구조는 증폭 후 $c_t$가 즉시 하락하는 문제를 방지한다.

여기에 cooldown을 두어 연속 증폭을 제한한다.

### 4.3. 비상 브레이크 (D loss 모니터링)

분산 신호는 느린 변화를 감지하는 데 효과적이지만, 급격한 붕괴에는 지연이 있다. 이를 보완하기 위해 D loss를 직접 모니터링한다.

D loss의 EMA를 추적하고, 현재 값이 EMA의 $\lambda_e$배 이하로 급락하면 즉시 $c_t = c_{\max}$로 설정한다.

$$
\text{if } L_D(t) < \lambda_e \cdot \overline{L_D}(t) \implies c_t \leftarrow c_{\max}
$$

복구 조건: D loss가 EMA의 60% 이상으로 회복되면 비상 모드를 해제한다.

### 4.4. 의사코드

```text
# Calibration phase (first N_b steps)
collect S_t into baseline buffer
S_bar = mean(buffer) when |buffer| >= N_b

# Emergency brake (every step)
update D_loss_ema
if D_loss < lambda_e * D_loss_ema:
    c = c_max; emergency = true; return
if emergency and D_loss > 0.6 * D_loss_ema:
    emergency = false

# Variance feedback (after calibration)
S_hat = ema_smooth(S_t)
S_norm = S_hat / (S_bar + eps)

if S_norm < tau:
    low_count += 1
else:
    low_count = 0

if low_count >= k and steps_since_up >= cooldown:
    c = min(c * alpha_up, c_max)
    low_count = 0; steps_since_up = 0
else:
    if S_norm > tau_safe:           # asymmetric decay
        c = max(c * alpha_down, c_min)
    steps_since_up += 1
```

---

## 5. 파라미터 역할

| 파라미터 | 역할 | 실무 해석 |
|------|------|------|
| $\gamma$ | EMA 관성 | 클수록 현재 신호가 천천히 반영됨 |
| $\tau$ | 저분산 판정 기준 | 작을수록 보수적 반응 |
| $\tau_{\text{safe}}$ | 안전 영역 하한 | $\tau_{\text{safe}} = 1.5\tau$ 권장 |
| $k$ | 연속성 필터 | 잡음성 이벤트 억제 |
| cooldown | 반응 간격 제한 | 과잉 제어 방지 |
| $\alpha_{\text{up}}$ | 즉각적 증폭 강도 | 급락 구간 대응 속도 |
| $\alpha_{\text{down}}$ | 평시 감소 속도 | 안전 영역에서만 적용 |
| $N_b$ | 기준선 수집 step 수 | 초기 캘리브레이션 기간 |
| $\lambda_e$ | 비상 브레이크 비율 | D loss 급락 감지 민감도 |

---

## 6. 코드 대응표

| 문서 기호 | 구현 변수 | 위치 |
|------|------|------|
| $\ell$ | `d_fake_g` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\ell/c_t$ | `self.scale(logits)` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\mathcal{L}_{G,c}^{\mathrm{comp}}$ | `bce_generator_loss()` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $S_t$ | `logits_fake.var()` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\bar S$ | `self._s_baseline` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\hat S_t$ | `self._s_mean` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\tau, k$ | `self.tau`, `self.k` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\tau_{\text{safe}}$ | `self._safe_zone` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| $\lambda_e$ | `self._d_loss_emergency_ratio` | `RUNPOD_SUITE/trainers/train_gan_family.py` |
| cooldown | `self.cooldown` | `RUNPOD_SUITE/trainers/train_gan_family.py` |

본 문서의 구현 대응표는 벤치마크 구현(`RUNPOD_SUITE/trainers/train_gan_family.py`)을 기준으로 한다.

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
