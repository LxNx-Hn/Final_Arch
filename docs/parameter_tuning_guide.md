# VFLS 파라미터 튜닝 및 상황별 설정 가이드 (Technical)

본 문서는 GAN(Generative Adversarial Networks) 학습의 안정성을 최적화하기 위한 Deficit-VFLS(결손값 기반 분산 피드백 로짓 스케일링) 제어기의 파라미터 구성 및 데이터셋별 튜닝 가이드를 제공합니다.

---

## 1. 핵심 파라미터 개요

Deficit-VFLS는 실제 데이터와 생성 데이터의 판별자 로짓 로그-분산을 동시에 추적하고, 양자의 상대적 결손값(Deficit)을 기반으로 스케일 계수 $T$를 조절합니다. 초기 캘리브레이션 단계가 필요하지 않으며, 학습 1스텝부터 즉시 활성화됩니다.

| 파라미터 | 기본값 | 역할 | 비고 |
| :--- | :---: | :--- | :--- |
| `vfls_tau` | 0.2 | 결손값 임계값 | 캘리브레이션 기반 도출 |
| `vfls_k` | 5 | 연속 고결손 카운트 임계치 | 잡음 억제 |
| `vfls_t_max` | 2.0 | 최대 스케일 계수 | 과잉 개입 상한 |
| `vfls_ema_decay` | 0.95 | EMA 관성 계수 | 양쪽 신호에 동일 적용 |
| `emergency_ratio` | 0.3 | D loss 비상 브레이크 비율 | 급격한 붕괴 감지 |

---

## 2. 상황별 파라미터 최적화 (Symptom-based Tuning)

학습 로그의 메트릭(FID, D/G Loss, Deficit 신호) 변동에 따른 조절 가이드입니다.

| 발생 현상 | 예상 원인 | 파라미터 조정 (Action) |
| :--- | :--- | :--- |
| **지속적인 모드 붕괴 (FID 급증)** | 결손값 감지가 둔감하거나 개입 강도 부족 | 1. `tau` 하향 (0.2 -> 0.15) <br> 2. `k` 하향 (5 -> 3) |
| **학습 수렴 정체 (Performance Plateau)** | 과도한 $T$ 스케일링으로 인한 Gradient 과소화 | 1. `tau` 상향 (0.2 -> 0.3) <br> 2. `t_max` 하향 (2.0 -> 1.5) |
| **T(Temperature) 진동 (Instability)** | 제어 루프의 응답 속도가 과도하게 빠름 | 1. `k` 상향 (5 -> 10) <br> 2. `ema_decay` 상향 (0.95 -> 0.98) |
| **판별자 포화 (D ≈ 0, 분산 소실)** | 판별자가 수치적으로 포화되어 결손값 신호 무효화 | 1. Spectral Normalization 또는 Label Smoothing 도입 <br> 2. VFLS 단독으로는 해결 불가, 정적 정규화 선행 필수 |

---

## 3. 데이터셋 특성 및 난이도별 전략

### 🟢 저난이도 (MNIST, Fashion-MNIST 등)
- **특징:** 판별자가 매우 빠르게 수렴 → 결손값이 자연적으로 낮게 유지될 수 있음
- **전략:** 최소 개입 (Conservative Intervention)
- **설정(가중치 분리 권장):**
  - SNGAN: `tau=0.6~1.0` 구간이 평탄하게 동작하며 안정적 성능 유지
  - DCGAN: VFLS 비활성 baseline 우선(현재 설정에서 VFLS 개입 시 열세 구간 다수)
- **주의:** SNGAN 등 정적 정규화가 없으면 판별자 포화로 신호 소실 위험

### 🟡 중난이도 (CIFAR-10, SVHN 등)
- **특징:** 판별자 수렴이 느리고 결손값 정보가 풍부함
- **전략:** 표준 스케줄링 (Standard Scheduling)
- **설정:** `tau=0.2`, `k=5` (기본값)

### 🔴 고난이도 (CelebA, Tiny-ImageNet 등)
- **특징:** 학습에 오랜 시간이 걸리며 후반부에 결손값이 축적될 수 있음
- **전략:** 선제적 방어 (Proactive Defense)
- **설정:** `tau` 하향 (0.15), `k` 하향 (3)

---

## 4. 제어 핵심 원칙: 비대칭 업데이트 (Asymmetric Update)

Deficit-VFLS의 핵심은 **"즉각적 붕괴 저지(Fast Up) 및 점진적 정밀 복귀(Slow Down)"**의 비대칭 구조입니다.

- **Fast Up (×1.3):** 결손값이 임계값($\tau$)을 $k$회 연속 초과 시, 공격적으로 $T$를 증폭하여 포화(Saturation) 구간을 즉시 이탈시킵니다.
- **Slow Down (×0.995):** 결손값이 $\tau \cdot 0.5$ 이하로 떨어졌을 때만 미세하게 축소하여, 급격한 스케일 변화로 인한 재붕괴(Re-collapse)를 방지합니다.
- **Dead Zone ($\tau \cdot 0.5 \le \Delta \le \tau$):** 이 구간에서는 $T$를 유지하며 관망합니다.

---

## 5. 표준 설정 프리셋 (Configuration Preset)

```json
{
  "vfls_tau": 0.2,
  "vfls_k": 5,
  "vfls_t_max": 2.0,
  "vfls_ema_decay": 0.95,
  "vfls_emergency_ratio": 0.3
}
```

## 6. 향후 작업 (TODO)

- [x] V5 Final84 full-run 결과 반영 및 위험 조합 식별
- [ ] dcgan+mnist 분리 정책 실험 (tau/t_max/k 제한 또는 VFLS 비활성 기본값화)
- [ ] early_stop 활성화 A/B 실험 (개입 과다 구간 조기 차단)
- [ ] Label Smoothing 잠금 해제 및 LS+VFLS 시너지 실험
- [ ] 추가 데이터셋(SVHN, CelebA, Tiny-ImageNet) 베이스라인 수집
- [ ] SNGAN + LS (VFLS 없이) 대조군 확보로 VFLS 기여도 분리

## 7. V5 로그 기반 운영 권고 (2026-04-03)

- SNGAN+CIFAR-10: `v1_fixed` 계열이 baseline 대비 소폭 우세이며, 과도한 개입 없이 안정적으로 동작
- SNGAN+MNIST: `tau=0.6~1.0` 구간 성능이 사실상 동률인 평탄 구간으로, 보수적 설정 유지가 유리
- DCGAN+CIFAR-10: baseline과 VFLS의 차이가 미미하여, 추가 개입 이득은 제한적
- DCGAN+MNIST: 강개입 구간에서 품질 악화 위험이 높아, 기본 정책은 baseline 또는 제한적 개입으로 운영
- 공통 원칙: `T` 활성 비율과 브레이크 빈도는 안정성 모니터링 지표로 활용하되, 품질 지표(FID)와 분리해 해석
