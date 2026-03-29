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
| $S_t$ | 가짜 샘플 로짓 분산 |
| $\bar S_t$ | 분산 EMA 기준값 |
| $\tau$ | 정규화 분산 임계값 |
| $k$ | 연속 저분산 카운트 임계치 |
| $\alpha_{\text{up}},\alpha_{\text{down}}$ | 스케일 증폭/감소 계수 |

문서에서는 논문 기호를 $c_t$로 통일한다. 구현 코드에서 같은 역할을 하는 레거시 변수명은 `T`다.

---

## 2. 기본 목적함수

생성자 업데이트에 쓰이는 non-saturating BCE를 다음처럼 둔다.

$$
\mathcal{L}_G(\ell) = -\log\sigma(\ell)
$$

VFLS를 적용하면 생성자 경로에서만:

$$
\mathcal{L}_{G,c}(\ell) = -\log\sigma\left(\frac{\ell}{c_t}\right)
$$

위 식은 BCE 기반 계열(DCGAN, SNGAN, Diffusion-GAN)에 대한 직접 유도식이다. WGAN-GP 계열은 생성자 목적이 $-\mathbb{E}[D(G(z))]$이므로, 구현에서는 같은 제어 원칙(생성자 경로 출력만 스케일링)을 유지한 확장형으로 적용한다.

판별자 목적함수는 원형을 유지하며, 제어 개입 지점은 생성자 경로로 한정된다.

---

## 3. 로짓 미분 분석

### 3.1. 1차 미분

$$
\frac{\partial \mathcal{L}_{G,c}}{\partial \ell}
=
\frac{1}{c_t}\left(\sigma\left(\frac{\ell}{c_t}\right)-1\right)
$$

이 식에서 관찰할 점은 두 가지다.

1. 계수 $1/c_t$에 의해 전체 크기 스케일이 조정된다.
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

가짜 샘플 로짓 분산을 상태량으로 둔다.

$$
S_t = \mathrm{Var}(\ell_{\text{fake},t})
$$

EMA 기준값:

$$
\bar S_t = \gamma\bar S_{t-1} + (1-\gamma)S_t
$$

정규화 신호:

$$
S_{\text{norm},t} = \frac{S_t}{\bar S_t + \epsilon}
$$

### 4.2. 전이 규칙

정규화 분산이 임계값보다 낮은 상태가 $k$회 연속이면 스케일을 즉시 증폭한다.

$$
c_t \leftarrow \min(c_t \cdot \alpha_{\text{up}}, c_{\max})
$$

그 외에는 완만하게 감소시킨다.

$$
c_t \leftarrow \max(c_t \cdot \alpha_{\text{down}}, c_{\min})
$$

여기에 cooldown을 두어 연속 증폭을 제한한다.

### 4.3. 의사코드

```text
observe S_t = Var(logits_fake)
update EMA S_bar_t
S_norm = S_t / (S_bar_t + eps)

if S_norm < tau:
    low_count += 1
else:
    low_count = 0

if low_count >= k and steps_since_up >= cooldown:
    c = min(c * alpha_up, c_max)
    low_count = 0
    steps_since_up = 0
else:
    c = max(c * alpha_down, c_min)
    steps_since_up += 1
```

---

## 5. 파라미터 역할

| 파라미터 | 역할 | 실무 해석 |
|------|------|------|
| $\gamma$ | EMA 관성 | 클수록 기준선이 천천히 변함 |
| $\tau$ | 저분산 판정 기준 | 작을수록 보수적 반응 |
| $k$ | 연속성 필터 | 잡음성 이벤트 억제 |
| cooldown | 반응 간격 제한 | 과잉 제어 방지 |
| $\alpha_{\text{up}}$ | 즉각적 증폭 강도 | 급락 구간 대응 속도 |
| $\alpha_{\text{down}}$ | 평시 감소 속도 | 장기 수렴 성향 |

---

## 6. 코드 대응표

| 문서 기호 | 구현 변수(레거시) | 위치 |
|------|------|------|
| $\ell$ | `logits_fake_G` | `CODE/gan_ats.py` |
| $\ell/c_t$ | `controller.scale(logits_fake_G)` | `CODE/gan_ats.py` |
| $S_t$ | `logits_fake.var()` | `CODE/gan_ats.py` |
| $\bar S_t$ | `self._s_mean` | `CODE/gan_ats.py` |
| $\tau, k$ | `self.tau`, `self.k` | `CODE/gan_ats.py` |
| cooldown | `self.cooldown` | `CODE/gan_ats.py` |

동일한 구조가 `RUNPOD_SUITE/trainers/train_gan_family.py`에도 반영되어 있다.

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
3. 분산 신호만으로 모든 실패 모드를 포착하지 못할 수 있다.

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
