# GAN-VFLS 직관 설명서

## 0. 한 줄 요약

GAN-VFLS는 생성자 업데이트 경로의 판별자 로짓을 동적으로 스케일링해, 판별자가 과도하게 확신하는 구간에서 약해진 생성자 학습 신호를 복구하려는 방법이다.

---

## 1. 무엇이 문제인가

GAN 학습이 흔들리는 대표 원인은 다음 두 가지다.

1. 판별자가 너무 빨리 강해져 생성자 기울기가 약해진다.
2. 생성자가 일부 패턴만 반복하는 모드 붕괴가 발생한다.

실무에서는 생성자 손실로 non-saturating BCE를 주로 쓴다.

$$
\mathcal{L}_G(\ell) = -\log \sigma(\ell), \quad \ell = D(G(z))
$$

이때 로짓 스케일이 과도해지면 특정 구간에서 유효 기울기가 작아져 업데이트 효율이 떨어질 수 있다.

---

## 2. 핵심 아이디어: 생성자 경로 로짓 스케일링

VFLS는 생성자 업데이트에만 아래 변환을 적용한다.

$$
\ell' = \frac{\ell}{c_t}
$$

여기서 $c_t \ge 1$은 시점 $t$의 스케일 계수다. 적용 후 손실은 다음과 같다.

$$
\mathcal{L}_{G,c}^{\text{comp}}(\ell)
= c_t\cdot\left[-\log\sigma\left(\frac{\ell}{c_t}\right)\right]
$$

이 식은 BCE 기반 계열(DCGAN, SNGAN, Diffusion-GAN)의 직접 유도식이며, WGAN-GP 계열에서는 생성자 목적함수 형태에 맞춰 같은 제어 원칙으로 확장 적용한다.

중요한 점:

1. 판별자 업데이트 경로는 원형을 유지한다.
2. 생성자 경로만 조정해 기존 아키텍처 변경을 최소화한다.

---

## 3. 왜 기울기가 달라지는가

로짓 미분은 아래처럼 계산된다.

$$
\frac{\partial \mathcal{L}_{G,c}^{\text{comp}}}{\partial \ell}
=
\sigma\left(\frac{\ell}{c_t}\right)-1
$$

$c_t$가 커지면 입력 $\ell/c_t$의 절대값이 줄어들어 과도한 포화 구간의 영향을 완화한다. 동시에 손실 앞의 보정 계수 $c_t$가 전체 기울기 크기를 유지해, 스케일 제어가 형태 조절 신호로 작동하도록 만든다.

---

## 4. 어떻게 자동 조정하는가

VFLS는 가짜 샘플 로짓 분산을 감시해 $c_t$를 자동으로 조정한다.

1. 분산 측정:
$$
S_t = \log\left(1 + \mathrm{Var}(\ell_{\text{fake},t})\right)
$$

2. 고정 기준선 (훈련 초기 $N_b$ step의 평균):
$$
\bar S = \frac{1}{N_b}\sum_{i=1}^{N_b} S_i
$$

3. 정규화 신호 (EMA 평활 후 고정 기준 대비):
$$
S_{\text{norm},t} = \frac{\hat S_t}{\bar S + \epsilon}
$$

4. 제어 규칙:
   - $S_{\text{norm},t}<\tau$가 $k$회 연속이면 스케일 증폭
   - $S_{\text{norm},t} > \tau_{\text{safe}}$ (안전 영역)일 때만 스케일 감소 (비대칭 감쇠)
   - 연속 증폭을 막기 위해 cooldown 사용

5. 비상 브레이크:
   - D loss가 EMA의 $\lambda_e$배 이하로 급락하면 즉시 $c_t = c_{\max}$
   - 이는 분산 신호로 감지하기 어려운 급격한 붕괴에 대응

이 구조는 "초기 기준 대비 현재 분산이 얼마나 낮아졌는가"에 반응하며, 느린 판별자 강화(slow drift)를 감지할 수 있다.

---

## 5. 구현에서의 대응 관계

- 단일 PoC 코드: `CODE/gan_vfls.py`
- 패밀리 벤치마크 코드: `RUNPOD_SUITE/trainers/train_gan_family.py`

RUNPOD 스위트 설정 키는 `vfls_tau`, `vfls_k`, `vfls_cooldown`, `vfls_scale_down_factor`, `vfls_scale_up_factor`, `vfls_warmup_epochs`, `vfls_baseline_steps`, `vfls_safe_zone`, `vfls_emergency_ratio`를 사용한다.

---

## 6. 결과 해석 원칙

문서 작성은 아래 원칙을 기준으로 진행한다.

1. 미분 기반 근거와 구현 일치 여부를 먼저 제시한다.
2. 평균만이 아니라 `mean ± std`를 함께 보고한다.
3. 성능 서술은 "특정 조건에서 개선 경향"처럼 적용 범위를 명확히 기술한다.

---

## 7. 기억하면 좋은 포인트

1. VFLS는 새 아키텍처가 아니라 학습 경로 제어 기법이다.
2. 제어 신호는 로짓 분산(고정 기준 대비)과 D loss 급락 감지다.
3. 목표는 생성자 업데이트 신호의 안정화와 붕괴 징후 대응이다.
