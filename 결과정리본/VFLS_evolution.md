# VFLS 진화 기록

> 각 버전의 핵심 로직, 커밋, 변경 이유, 실험 결과를 추적하는 문서.
> 새 버전 작업 시 이전 실패 원인을 참고할 것.

---

## V0: TDAN → GAN-ATS (최초 구현)

**커밋**: `81e7a5d` (TDAN/TempController) → `1bfac75` (GAN-ATS/ATSController)  
**명칭 변경**: 열역학의 "Temperature" 용어가 부정확 → 실제로는 로짓을 나누는 스케일링 계수일 뿐 softmax temperature나 물리적 온도와 무관. GAN-ATS(Adaptive Temperature Scaling)로 1차 정정 후, 이후 VFLS로 최종 정정.

### 핵심 로직
```python
s = Var(logits_fake)                       # 절대 분산
ema = 0.95 * ema + 0.05 * s                # 자기참조 EMA
s_norm = s / (ema + 1e-8)                  # EMA 대비 정규화

if s_norm < tau(0.8) for k(5) consecutive steps:
    T = min(T * 1.25, T_max)               # 점프 상승
else:
    T = max(T * 0.995, T_min)              # 대칭 감쇠 (항상)
```

### 설계 의도
- D(G(z)) 분산 저하 = D가 fake를 쉽게 구별 = 모드 붕괴 신호
- T를 올려 로짓 스케일을 줄임 → G 그래디언트 다양화

### 한계
- **자기참조 EMA**: s_norm = s/ema에서 ema가 s를 추종 → 느린 하락(slow drift) 감지 불가
- **대칭 감쇠**: T가 올라가도 항상 `*0.995` 적용 → 금방 내려감
- MNIST에서 D 빠른 수렴 → 분산 급락 → T=2.0 영구 고정

---

## V1: VFLS (Baseline Anchor + Emergency Brake + 비대칭 감쇠)

**커밋**: `9e940f1` → `e3e7a72` (ATS→VFLS 리네임) → `8bfe08f`(V5) 이후  
**클래스명**: `vflsController`  
**명칭**: Variance-Focused Loss Scaling — 실제 동작(분산 기반 손실 스케일링)을 직접 기술

### V0 대비 주요 변경
1. **절대 baseline anchor**: 자기참조 EMA 대신, 초기 50step **평균 분산** 고정 기준
2. **비대칭 감쇠**: `s_norm > safe_zone(1.2)` 일 때만 T 감소 (건강할 때만)
3. **Emergency brake**: D loss가 EMA의 30% 이하로 급락 시 즉시 T=T_max

### 핵심 로직
```python
# baseline: 초기 50step 분산 평균으로 고정
s_baseline = mean(first_50_variances)
s_norm = s_ema / s_baseline

if s_norm < tau for k steps:
    T *= 1.3                               # 점프 상승
elif s_norm > 1.2:                         # safe_zone
    T *= 0.995                             # 건강할 때만 천천히 하강
# else: T 유지 (비대칭)

# Emergency brake
if d_loss < d_loss_ema * 0.3:
    T = T_max                              # 즉시 최대
```

### 결과 (CIFAR-10)
| 모델 | FID | 비고 |
|---|---:|---|
| sngan_fixed | **40.41** | ✅ baseline(44.20) 대비 개선 |
| sngan_warmup | **42.32** | ✅ 소폭 개선 |
| tdan_fixed (=dcgan_fixed) | 151.26 | ❌ 악화 |
| tdan_warmup (=dcgan_warmup) | 280.45 | 💀 붕괴 |

### 왜 SNGAN에서 좋았나
- D loss가 안정적 → Emergency brake 미발동 → 정상적 T 조절

### 왜 DCGAN에서 붕괴했나
- DCGAN은 D loss 변동이 큼 → Emergency brake 과반응 → T=2.0 영구 고정 → 붕괴
- **모델 아키텍처에 따라 작동 여부가 갈림**

---

## V2: 로그 분산 기반 (`dcgan_fixedv2`)

**위치**: `CODE/gan_vfls.py` (PoC) + `fc13599` (RUNPOD V3 커밋)  
**핵심 변경**: 로짓의 **로그 분산** `log1p(Var)`을 사용

### V1 대비 변경
```python
s_raw = Var(logits_fake, unbiased=False)
s = log1p(max(s_raw, 0.0))                # ← 로그 변환 추가
s_norm = s / (s_ema + eps)
s_norm = clamp(s_norm, 0, 3.0)            # signal_clip 추가
```

나머지 구조 (이산적 승수 조절)는 V1과 동일.  
`bce_generator_loss()` 메서드 추가: T로 나눈 후 T를 곱하여 그래디언트 크기 보상.

### 결과 (CIFAR-10, seed=42 단일)
| 모델 | FID | 비고 |
|---|---:|---|
| dcgan_fixedv2 | **69.78** | ✅✅ baseline(122.21) 대비 대폭 개선 |
| dcgan (baseline) | 79.24 | 기준 |
| dcgan_fixed (V1) | 453.36 | 💀 모드 붕괴 |

### 왜 CIFAR에서 최고 성능이었나
- 로그 변환으로 분산 신호가 안정화 → V1의 Emergency brake 과반응 없이 적절한 T 조절
- T가 1.6~2.0 범위에서 **적극적으로 개입**하며 학습 전반에 걸쳐 활성

### 왜 MNIST에서 실패했나
- MNIST D 빠른 수렴 → 로그 변환으로도 분산이 충분히 작으면 s_norm < tau 영구 성립
- **근본 원인**: 절대 분산 기반 신호는 D 학습 속도에 너무 민감

---

## V3: RS-VFLS (Inverse Ratio + Rectified Sigmoid + Auto-tuning)

**커밋**: `e29c419`(V12) → `ceddda3`  
**핵심 전환**: 절대 분산 → **상대 비율**, 이산 조절 → **연속 Sigmoid**

### V2 대비 근본적 변경
1. **Inverse Ratio**: `ratio = Var(sigmoid(real)) / Var(sigmoid(fake))`
   - 절대 분산이 아닌 real 대비 fake의 상대적 다양성
2. **Input EMA**: ratio 신호에 EMA (출력 T가 아님)
3. **Rectified Sigmoid**: 불연속 점프 없는 연속 제어
   ```python
   raw = sigmoid(β * (ratio_ema - τ))
   T = 1.0 + (T_max - 1.0) * max(0, raw - 0.5) * 2
   ```
4. **Auto-tuning**: 초기 50step의 ratio P75를 τ로 자동 설정

### 결과 (CIFAR-10, 3시드)
| 모델 | FID | 비고 |
|---|---:|---|
| dcgan_fixed | 91.20 | baseline보다 좋지만 V2(69.78)보다 나쁨 |
| sngan_fixed | 43.20 | ≈ baseline(44.20), V1(40.41)보다 나쁨 |

### 왜 실패했나 — Auto-tuning의 근본적 설계 결함
```
학습 초기 → D 미학습 → sigmoid(fake) ≈ 0.5 균등 → Var ≈ 0
→ ratio = 0.03 / 0.00001 = 3000 (폭주)
→ P75(초기 50 ratios) ≈ 2515 → tau = 2515
→ D 학습 후 ratio 정상화 (~2)
→ ratio_ema(2) << tau(2515) → T = 1.0 영구 고정
→ 사실상 baseline과 동일
```

**핵심 교훈**: "초기 50step = 정상 상태"라는 가정이 틀림. D 미학습 상태의 ratio를 "정상"으로 착각. V1/V2의 MNIST 문제(D 과학습)와 **정확히 반대 방향의 같은 근본 문제** — D 학습 상태에 대한 잘못된 가정.

---

## V3.1: Direction C (고정 tau + ratio 클리핑) ← **현재**

**커밋**: 미커밋 (작업 중)  
**핵심**: Auto-tuning 제거, ratio 상한 클리핑 추가

### 핵심 로직
```python
ratio = Var(sigmoid(real)) / (Var(sigmoid(fake)) + eps)
ratio_clipped = min(ratio, 5.0)            # 초기 폭주 방지
ratio_ema = α * ratio_ema + (1-α) * ratio_clipped

# Rectified Sigmoid (V3과 동일)
raw = sigmoid(3.0 * (ratio_ema - 1.5))
T = 1.0 + (T_max - 1.0) * max(0, raw - 0.5) * 2
```

### V3 대비 변경
| 항목 | V3 | V3.1 (Direction C) |
|---|---|---|
| tau | auto-tuning (P75) | **고정 1.5** |
| ratio | 무제한 | **clip_max = 5.0** |
| baseline phase | 50step 수집 | **없음** (step 1부터 활성) |
| 제어 함수 | Rectified Sigmoid | 동일 |

### 기대 & 잠재적 약점
- ✅ T가 실제로 반응하는지 먼저 검증 (FID 이전)
- ⚠️ tau가 데이터셋 의존적 하이퍼파라미터로 회귀
- ⚠️ "plug-and-play" 범용성 클레임 약화

---

## 전 버전 요약

| | V0 (TDAN) | V1 (VFLS) | V2 (log분산) | V3 (RS-VFLS) | V3.1 (Dir.C) |
|---|---|---|---|---|---|
| **커밋** | `81e7a5d`→`1bfac75` | `8bfe08f`+ | `fc13599` | `e29c419` | 현재 |
| **클래스** | TempController→ATSController | vflsController | VFLSController | VFLSController | VFLSController |
| **신호** | Var(logits) | Var(logits) | **log1p(Var)** | **Var(sig)/Var(sig)** | 동일+clip |
| **기준선** | 자기참조 EMA | **초기 50step 고정** | 자기참조 EMA | **Auto P75** | **고정 tau** |
| **감쇠** | 대칭 | **비대칭** | 대칭 | N/A (sigmoid) | 동일 |
| **제어** | 이산 ×1.25 | 이산 ×1.3 | 이산 ×1.3 | **연속 sigmoid** | 동일 |
| **안전장치** | 없음 | **Emergency brake** | signal_clip | 없음 | 없음 |
| **DCGAN** | ❌ | 💀(151/280) | ✅✅(69.78) | ✅(91.20) | ❓ |
| **SNGAN** | ? | ✅(40.41) | ? | ≈base(43.20) | ❓ |
| **MNIST** | ❌ T고정 | ❌ T고정 | ❌ T고정 | T고정(버그) | ❓ |

### 공통 실패 패턴
**모든 MNIST 실패 + V3 버그의 근본 원인은 동일**: D의 학습 속도/상태에 대한 잘못된 가정.
- V0~V2: D가 빠르게 수렴 → 분산 급감 → "붕괴"로 오판 → T 과잉 개입
- V3: D가 미학습 → ratio 폭주 → tau 비현실적 → T 미개입

---

## 버전 간 핵심 변화 한줄 요약

```
V0 → V0.5  "Temperature" 열역학 용어 부정확 → GAN-ATS로 1차 정정
V0 → V1    자기참조 EMA → 절대 baseline anchor (slow drift 대응) → ✅ SNGAN FID 40.41 달성
V0 → V1    대칭 감쇠 → 비대칭 감쇠 (T가 너무 빨리 내려가는 문제) → ✅ T 유지력 향상
V0 → V1    안전장치 없음 → Emergency brake 추가 (D loss 급락 감지) → ❌ DCGAN에서 과반응 → 붕괴 원인
V1 → V2    Var(logits) → log1p(Var) (스케일 차이에 덜 민감) → ✅✅ DCGAN FID 69.78 (최고 성능)
V1 → V2    baseline anchor 제거 → 자기참조 EMA 복귀 (V1 anchor가 DCGAN에서 과반응)
V1 → V2    Emergency brake 제거 → signal_clip으로 대체 (brake가 DCGAN을 죽임) → ✅ DCGAN 붕괴 해결
V1 → V2    gradient 보상 메서드 추가 (T 스케일링에 의한 gradient 축소 보정) → ✅ 학습 안정성 기여 가능성
V2 → V3    절대 분산 → 상대 비율 Var(sig(real))/Var(sig(fake)) (D 학습속도 무관하게) → ✅ 이론적으로 올바른 방향
V2 → V3    이산 승수 조절 → 연속 Rectified Sigmoid (불연속 점프 제거) → ✅ τ 근처에서 부드러운 전환
V2 → V3    log1p + signal_clip 제거 (ratio가 이미 정규화된 신호)
V2 → V3    gradient 보상 제거 → ❓ V3.1 결과로 영향 확인 필요
V2 → V3    auto-tuning 도입 (초기 50step P75 → tau 자동 설정) → ❌ D 미학습 상태에서 tau 폭주 → T=1.0 고정
V3 → V3.1  auto-tuning 제거 → 고정 tau=1.5 (초기 ratio 폭주 문제) → ❓ 실험 중
V3 → V3.1  ratio 클리핑 추가 clip_max=5.0 (D 미학습 시 극단값 방지) → ❓ 실험 중
```
