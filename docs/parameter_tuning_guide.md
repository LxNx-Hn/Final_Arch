# VFLS 파라미터 튜닝 및 상황별 설정 가이드 (Technical)

본 문서는 GAN(Generative Adversarial Networks) 학습의 안정성을 최적화하기 위한 VFLS(Variance-Feedback Logit Scaling) 제어기의 파라미터 구성 및 데이터셋별 튜닝 가이드를 제공합니다.

---

## 1. 초기 캘리브레이션 (Calibration Phase)

`vfls_baseline_steps`는 제어의 기준이 되는 정상 상태의 로그-분산($S_{baseline}$)을 산출하는 기간입니다.

| 데이터셋 규모 | 권장 설정 (Steps) | 비고 및 고려사항 |
| :--- | :---: | :--- |
| **Large-scale (50k+ samples)** | 50 ~ 200 | 수 천 번의 iteration이 발생하므로 초반 100~200 step 이후 기준 산출 권장 |
| **Mid-scale (10k ~ 50k samples)**| 30 ~ 100 | 0.2~0.3 Epoch 시점에서의 평균 분산을 확보하는 것이 유리 |
| **Small-scale (< 10k samples)** | 10 ~ 30 | Mode collapse가 조기에 발생할 수 있으므로 극초반 10~20 step 내외로 설정 |

---

## 2. 상황별 파라미터 최적화 (Symptom-based Tuning)

학습 로그의 메트릭(FID, D/G Loss, $\text{Var}(\ell_{fake})$) 변동에 따른 조절 가이드입니다.

| 발생 현상 | 예상 원인 | 파라미터 조정 (Action) |
| :--- | :--- | :--- |
| **지속적인 모드 붕괴 (FID 급증)** | 제어기의 반응 감도 또는 개입 강도 부족 | 1. `tau` 상향 (0.8 -> 0.85) <br> 2. `scale_up_factor` 상향 (1.3 -> 1.5) |
| **학습 수렴 정체 (Performance Plateau)** | 과도한 $T$ 스케일링으로 인한 Gradient 과소화 | 1. `scale_down_factor` 축소 (0.995 -> 0.99) <br> 2. `safe_zone` 하향 (1.2 -> 1.1) |
| **T(Temperature) 진동 (Instability)** | 제어 루프의 응답 속도가 잡음 수준에 비해 과도하게 빠름 | 1. `k` 상향 (5 -> 10) <br> 2. `cooldown` 상향 (20 -> 50) |
| **훈련 초기 T값의 비정상적 급등** | 불안정한 초기 상태에서 Baseline 오설정 | 1. `baseline_steps` 상향 (50 -> 100) |

---

## 3. 데이터셋 특성 및 난이도별 전략

### 🟢 저난이도 (MNIST, Fashion-MNIST 등)
- **전략:** 최소 개입 (Conservative Intervention)
- **목표:** 모델 고유의 최적화 경로를 방해하지 않으면서 붕괴만 방어
- **설정:** `tau` 하향 (0.7), `scale_up_factor` 하향 (1.2)

### 🟡 중난이도 (CIFAR-10, SVHN 등)
- **전략:** 표준 스케줄링 (Standard Scheduling)
- **목표:** Discriminator의 점진적 강화에 맞춘 비대칭 피드백 제공
- **설정:** `tau=0.8`, `scale_up_factor=1.3`, `scale_down_factor=0.995`

### 🔴 고난이도 (High-resolution, Complex data)
- **전략:** 선제적 방어 (Proactive Defense)
- **목표:** Discriminator가 Generator를 압도하기 전 신속한 Gradient 보정
- **설정:** `tau` 상향 (0.85~0.9), `scale_up_factor` 상향 (1.5)

---

## 4. 제어 핵심 원칙: 비대칭 업데이트 (Asymmetric Update)

VFLS의 핵심은 **"즉각적 붕괴 저지(Fast Up) 및 점진적 정밀 복귀(Slow Down)"**의 비대칭 구조입니다.

- **Fast Up (`scale_up_factor=1.3`):** 임계값($\tau$) 도달 시 공격적으로 $T$를 증폭하여 포화(Saturation) 구간을 즉시 이탈시킵니다.
- **Slow Down (`scale_down_factor=0.995`):** 안전 영역($\text{safe\_zone}$) 진입 후에도 $T$를 매우 미세하게 축소하여, 급격한 스케일 변화로 인한 재붕괴(Re-collapse)를 방지합니다.

---

## 5. 표준 설정 프리셋 (Configuration Preset)

```json
{
  "vfls_tau": 0.8,
  "vfls_k": 5,
  "vfls_cooldown": 20,
  "vfls_scale_up_factor": 1.3,
  "vfls_scale_down_factor": 0.995,
  "vfls_baseline_steps": 50,
  "vfls_safe_zone": 1.2,
  "vfls_emergency_ratio": 0.3
}
```
