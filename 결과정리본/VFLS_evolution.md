# VFLS 진화 기록

> 각 버전의 핵심 로직, 커밋, 변경 이유, 실험 결과를 추적하는 문서.
> 새 버전 작업 시 이전 실패 원인을 참고할 것.

> 인수인계서와 동일하게, 이 문서의 핵심은 아이디어 전개 순서이며
> 커밋/코드 위치 정보는 재현을 위한 보조 참고로만 유지한다.

## 아이디어 전개 순서 (핵심)

1. V0: 절대 분산 + 자기참조 EMA + 대칭 감쇠
2. V1: 절대 baseline anchor + 비대칭 감쇠 + emergency brake
3. V2: `log1p(Var)`로 신호 안정화
4. V3: 상대비율 + 연속 sigmoid + auto-tau
5. V3.1: auto-tau 제거, 고정 tau + ratio clip
6. V4: real-fake 결손값(Deficit) 기반 제어
7. R5(V5 Final84): 아키텍처 정합화 + V1/V2legacy/V4 동일 파이프라인 비교
8. R5A(V5A): 이중 EMA delta로 D 학습 vs 모드 붕괴 구분 시도
9. R5B(V5B): logit 분산 공간의 s_fake/s_real ratio로 포화 없는 상대적 다양성 감지

## 기록 원칙

- V0~V4 섹션은 당시 구현/실험 맥락을 보존한다.
- 현재 운영 기준은 R5(V5 Final84)이며, V2 계열은 R5 매트릭스에서 `sngan_r2_fixed_tau*` 계열로 비교한다.

---

## V0: TDAN → GAN-ATS (최초 구현)

**참고 이력(보조)**: `81e7a5d` (TDAN/TempController) → `1bfac75` (GAN-ATS/ATSController)  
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

**참고 이력(보조)**: `9e940f1` → `e3e7a72` (ATS→VFLS 리네임) → `8bfe08f`(R5/V5 Final84) 이후  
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
| tdan_fixed (=dcgan_fixed) | 151.26 | ❌ 악화 |

### 왜 SNGAN에서 좋았나
- D loss가 안정적 → Emergency brake 미발동 → 정상적 T 조절

### 왜 DCGAN에서 붕괴했나
- DCGAN은 D loss 변동이 큼 → Emergency brake 과반응 → T=2.0 영구 고정 → 붕괴
- **모델 아키텍처에 따라 작동 여부가 갈림**

---

## V2: 로그 분산 기반 (`dcgan_fixedv2`)

**참고 이력(보조)**: 초기 PoC 단일 스크립트 + `fc13599` (RUNPOD V3 커밋)  
**핵심 변경**: 로짓의 **로그 분산** `log1p(Var)`을 사용
- 현재 운영 반영: R5(V5 Final84)에서는 `sngan_r2_fixed_tau*` 계열로 동일 아이디어를 재검증한다.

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

**참고 이력(보조)**: `e29c419`(V12) → `ceddda3`  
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

## V3.1: Direction C (고정 tau + ratio 클리핑, 당시 분기)

**상태**: 당시 실험 분기  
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

> 모든 실험 결과는 **CIFAR-10** 기준. MNIST는 별도 명시.

| | V0 (TDAN) | V1 (VFLS) | V2 (log분산) | V3 (RS-VFLS) | V3.1 (Dir.C) |
|---|---|---|---|---|---|
| **참고 이력** | `81e7a5d`→`1bfac75` | `8bfe08f`+ | `fc13599` | `e29c419` | 실험 분기 |
| **클래스** | TempController→ATSController | vflsController | VFLSController | VFLSController | VFLSController |
| **신호** | Var(logits) | Var(logits) | **log1p(Var)** | **Var(sig)/Var(sig)** | 동일+clip |
| **기준선** | 자기참조 EMA | **초기 50step 고정** | 자기참조 EMA | **Auto P75** | **고정 tau** |
| **감쇠** | 대칭 | **비대칭** | 대칭 | N/A (sigmoid) | 동일 |
| **제어** | 이산 ×1.25 | 이산 ×1.3 | 이산 ×1.3 | **연속 sigmoid** | 동일 |
| **안전장치** | 없음 | **Emergency brake** | signal_clip | 없음 | 없음 |
| **DCGAN/C10** | ❌ | 💀(151/280) | ✅✅(69.78) | ✅(91.20) | ❓ |
| **SNGAN/C10** | ? | ✅(40.41) | ? | ≈base(43.20) | ❓ |
| **DCGAN/MNIST** | ❌ T고정 | ❌ T고정 | ❌ T고정 | 미검증 | ❓ |
| **데이터셋** | CIFAR-10 | CIFAR-10 | CIFAR-10(1시드) | CIFAR-10(3시드) | CIFAR-10(3시드) |

### 공통 실패 패턴
**모든 MNIST 실패 + V3 버그의 근본 원인은 동일**: D의 학습 속도/상태에 대한 잘못된 가정.
- V0~V2: D가 빠르게 수렴 → 분산 급감 → "붕괴"로 오판 → T 과잉 개입
- V3: D가 미학습 → ratio 폭주 → tau 비현실적 → T 미개입

---

## 버전 간 핵심 변화 한줄 요약

```
[V0 → V1]
  변경: 자기참조EMA→baseline anchor, 대칭→비대칭 감쇠, Emergency brake 추가
  장점: SNGAN+CIFAR-10 FID 40.41 (baseline 44.20 대비 -3.79) ✅
  단점: DCGAN+CIFAR-10 붕괴 (FID 151/280) — Emergency brake 과반응 💀

[V1 → V2]
  변경: Var→log1p(Var), brake 제거→signal_clip, gradient 보상 추가
  장점: DCGAN+CIFAR-10 FID 69.78 (baseline 122.21 대비 -52.43) ✅✅ ← 전 버전 통틀어 최고
  단점: DCGAN+MNIST T=2.0 고정 → 성능 악화 ❌

[V2 → V3]
  변경: 절대분산→상대비율, 이산→연속sigmoid, auto-tuning 도입
  장점: 없음 — tau 폭주 버그로 T=1.0 고정, 사실상 baseline과 동일 ❌
  단점: DCGAN+CIFAR-10 FID 91.20 (V2의 69.78 대비 후퇴)
       SNGAN+CIFAR-10 FID 43.20 (V1의 40.41 대비 후퇴)

[V3 → V3.1]
  변경: auto-tuning 제거→고정 tau=1.5, ratio 클리핑 5.0
  장점: 없음 — CIFAR-10 FID 136 (V2의 69.78 대비 참패) ❌
  단점: tau=1.5가 CIFAR에선 너무 높고(둔감), MNIST에선 너무 낮음(민감)

[V3.1 → V4] **(실험적 진화: Deficit-VFLS)**
  변경: V2 회귀(log1p) + 상대적 결손값(Deficit = max(0, s_real - s_fake)) + 캘리브레이션 필터
  결과: **혼조세.** CIFAR-10/DCGAN은 획기적(122→50)이나, SNGAN/CIFAR는 9pt 악화됨.
        특히 MNIST/DCGAN(189→378)에서 대실패하며 **단일 임계값(0.2)의 한계 봉착.** ❌

[V4 → R5(V5 Final84)] **(아키텍처 정합화 + Final84 운영화)**
  변경: SNGAN 판별기를 Miyato-2018 32x32 구조로 교체, SN 경로 bias=True 적용,
    VFLS V1 controller 복원, T 시계열/브레이크 로그 및 t_stats 집계 추가
  운영: suite_config_final.json 기반 84-run(2 datasets x 14 models x 3 seeds),
    run_shards_onepod.sh 기반 1팟 4GPU 병렬 실행 + 자동 통합 집계 파이프라인 확립
  상태: 84/84 full run 수집 및 심층 분석 완료
  결과: SNGAN은 baseline 대비 제한적 개선 구간 확인, DCGAN은 CIFAR 동급·MNIST 열세로 확인
```

---

## V4: Deficit-VFLS (Direction D)

**상태**: 실험/배포 준비 단계에서 확정  
**핵심**: V2의 강력한 로그 분산(`log1p`) + 실측 기반 상대 임계값(`Deficit`)

### 설계 배경
- **V2의 한계**: `s_norm = s_fake / EMA(s_fake)` 구조는 MNIST처럼 분산 자체가 극도로 낮은 환경에서 분모(EMA)가 조금만 출렁여도 $T$가 과잉 반응하여 고착되는 문제 발생. (Real 정보를 전혀 안 씀)
- **V4의 해결**: `deficit = max(0, s_real_ema - s_fake_ema)`
  - **MNIST**: D가 강해지면 `s_fake`가 작아지지만, `s_real` 역시 작음 → `deficit ≈ 0` → $T=1.0$ 유지 (해결)
  - **CIFAR**: `s_real`은 큰데 `s_fake`가 붕괴 → `deficit` 급증 → $T$ 기민한 상향 (해결)

### 핵심 로직
1. **Signal**: `s = log1p(Var(logits))` (Logits 스케일 통일)
2. **Control**: `deficit = max(0, s_real_ema - s_fake_ema)`
3. **Threshold**: `deficit > tau` (Calibration 필요)
4. **Action**: V2 스타일의 이산적 점프(`*1.3`) 및 비대칭 감쇠 + Emergency Brake

### 🎯 캘리브레이션 결과 및 임계값 확정 (Finalized)
- **실측 기간**: 훈련 초기 5 Epoch (Step 1~2,000)
- **신호 분포 (P90 기준)**:
    - **MNIST**: **0.10** (안정적, 자연 로직 노이즈 수준)
    - **CIFAR-10**: **0.46** (동적, 붕괴 징후 포착 가능 수준)
- **최종 결정**: **$\tau = 0.20$**
    - **논거**: MNIST의 노이즈 상한선(0.10)과 CIFAR-10의 유의미한 변곡점(0.46) 사이에 거대한 간격이 존재함을 확인. 0.20을 임계값으로 설정함으로써 데이터셋 구분 없이 **"안전한 학습(MNIST)"**과 **"민감한 제어(CIFAR)"**를 동시에 달성함.

### 🏁 최종 실험 결과 (V4 Champion)

3개 독립 시드(42, 123, 456) 평균 결과:

| Model | Dataset | FID↓ | IS↑ | Precision↑ | Recall↑ | 평가 |
|:---|:---|:---:|:---:|:---:|:---:|:---|
| sngan_r4_fixed | MNIST | **19.34 ± 2.17** | 2.13 ± 0.03 | 0.037 | 0.000 | ✅ (29.59 대비 개선) |
| sngan_r4_fixed | CIFAR-10 | 53.57 ± 2.70 | 4.72 ± 0.23 | 0.461 | 0.049 | ⚠️ (44.20 대비 **후퇴**) |
| dcgan_r4_fixed | CIFAR-10 | **50.79 ± 15.51** | 5.71 ± 0.02 | 0.676 | 0.006 | ✅ (122.2 대비 **강점**) |
| dcgan_r4_fixed | MNIST | 378.68 ± 42.81 | 1.40 ± 0.47 | 0.259 | 0.000 | 💀 (189.5 대비 **붕괴**) |

### 🛑 종합 결론: 범용 임계값($\tau$)의 실패 및 새로운 가설
VFLS V4는 **"0.2라는 단일 임계값으로 모든 조합을 정복하겠다"**는 야심찬 시도였으나, 실험 결과 **성공과 실패가 극명히 갈리는 실패한 범용화**로 판명됨.

1.  **실패 원인**: 0.2라는 수치는 CIFAR-10/DCGAN의 붕괴를 막기에는 적절했으나, (상대적으로 안정한) SNGAN/CIFAR-10에게는 너무 높은 문턱($\tau$)이 되어 불필요한 노이즈를 주입함.
2.  **데이터셋-아키텍처 상호작용**: DCGAN/MNIST(378)의 붕괴는 VFLS의 결손값 신호가 특정 해상도(64x64)와 데이터셋 특성 하에서 오히려 발산 신호를 유도할 수 있음을 시사함.
3.  **향후 방향**: "데이터셋 불문 단일 타우" 보다는, 학습 초반 D-G의 상호 분산 수렴 속도를 추적하여 **동적으로 적응하는 하이브리드 인자와 데이터셋별 가중치**가 필수적임.

---

## R5 (V5 Final84): Final-84 통합 실험 (Miyato-SNGAN + V1/V2legacy/V4)

**상태**: 운영 파이프라인 반영 완료 (수치 표는 실행 완료분 기준 갱신)  
**핵심 목표**: 아키텍처 정합성을 맞춘 동일 조건에서 SNGAN/DCGAN 및 VFLS 버전(V1/V2legacy/V4)을 재현 가능한 단일 파이프라인으로 비교

### R5(V5) 설계 변경
1. **SNGAN 판별기 정합화**
  - Spectral Normalization 경로를 DCGAN+SN 형태에서 분리하고, Miyato-2018 32x32 판별기 구조(Conv stack + flatten + Linear head)로 교체
  - SN 경로의 Conv/Linear에 `bias=True` 적용
2. **VFLS V1 복원 + 3-way 비교 확장**
  - `v1_fixed` 모드와 `tau` 파싱 경로를 복원
  - V1/V2legacy/V4를 동일 러너에서 직접 비교 가능하도록 통합
3. **T 시계열 로깅 강화**
  - `training_steps`에 `T_active`, `T_direction`, `d_fake_mean`, `s_real`, `s_fake`, `brake_active` 추가
  - `run_log`에 `t_stats`(`t_gt1_ratio`, `t_mean`, `t_max`, `t_direction_changes`, `brake_trigger_count`) 집계 추가
4. **최종 실행 파이프라인 표준화**
  - `suite_config_final.json` + `run_final.sh`를 기준 실행 경로로 고정
  - precheck 없이 본실행(병렬) 후 결과 집계 자동화
  - 단일 팟 실행 시 `run_shards_onepod.sh`가 샤드 결과를 `outputs_vfls_final_benchmark`로 통합
5. **Config 표면 단순화**
  - 레거시 config를 정리하고 final config 단일 유지

### R5(V5) 실험 매트릭스

| 항목 | 설정 |
|---|---|
| Config | `RUNPOD_SUITE/configs/suite_config_final.json` |
| Datasets | `cifar10`, `mnist` (2개) |
| Seeds | `42`, `123`, `456` (3개) |
| Models | baseline 2개 + SNGAN(V1 3 + V2legacy 3 + V4 3) + DCGAN(V4 3) = 14개 |
| 총 run 수 | 2 x 14 x 3 = **84** |

### R5(V5) 실행 정책
- 기본 실행(1팟 4GPU): `NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash RUNPOD_SUITE/scripts/run_shards_onepod.sh RUNPOD_SUITE/configs/suite_config_final.json`
- 실행 후 결과 회수: `outputs_vfls_final_benchmark` 한 폴더만 다운로드
- 경량 회수: `fid_samples` 정리 후 `package_results.sh outputs_vfls_final_benchmark`

### R5(V5) 기록 상태
- 구현 및 실행 체인 검증(문법/참조/집계 경로): 완료
- full run 수집: **84/84 완료**

### R5(V5) 핵심 결과 (요약)

| 데이터셋 | 모델군 | Baseline FID | VFLS 최적 FID | 해석 |
|---|---|---:|---:|---|
| cifar10 | sngan | 26.90 | 25.97 | 소폭 개선(최적: v1 fixed 계열) |
| mnist | sngan | 13.66 | 12.89 | 소폭 개선(동률 구간 존재) |
| cifar10 | dcgan | 32.15 | 32.15 | 개선 없음(동급) |
| mnist | dcgan | 40.31 | 40.31 | VFLS 변형 전반 열세 |

### R5(V5) 제어 신호 해석

- VFLS run 전체 상관: `corr(t_mean, FID)=+0.554`
- 브레이크 빈도 상관: `corr(brake_trigger_count, FID)=+0.956`
- 해석: 개입 강도 증가가 판별자 손실 저하와 동행할 수 있으나, 품질 개선을 보장하지는 않음

### R5(V5) 상세 보고서

- 결과정리본/V5로그/V5_로그전체_심층분석.md

### R5(V5) 로그 패키지 엄밀 감사 (2026-04-03)

본 절은 R5(V5 Final84) 실행 아카이브 내부 파일만으로 실행 완결성, 파라미터 추적성, 개선 우선순위를 동시에 판단할 수 있도록 구성한다.

#### 감사 범위

- 실행 아카이브: `결과정리본/V5로그/outputs_vfls_final_benchmark.zip`
- 로그 아카이브: `결과정리본/V5로그/logs.zip`
- 실행 설정: `RUNPOD_SUITE/configs/suite_config_final.json`
- 학습/저장 코드: `RUNPOD_SUITE/trainers/train_gan_family.py`
- 오케스트레이션 코드: `RUNPOD_SUITE/scripts/run_final.sh`, `RUNPOD_SUITE/scripts/run_shards_onepod.sh`, `RUNPOD_SUITE/scripts/aggregate_outputs.py`

#### 핵심 관찰

1. 실행 완결성은 확보되었다.
  - `outputs` 내부 `run_log.json` 84개, `training_steps.json` 84개를 확인했다.
  - `logs` 내부 run 로그 84개와 `outputs`의 run 디렉토리 84개는 이름 집합이 일치했다.
2. 로그 패키지는 run 로그와 운영 로그를 함께 포함하는 구조다.
  - `logs.zip` 총 91개 로그 = run 84 + shard 4 + aggregate 3.
3. 파라미터 추적성은 제한적이다.
  - `run_log.json`은 성능 지표와 `t_stats`를 저장한다.
  - `training_steps.json`의 `config`는 `model/dataset/seed/epochs`만 저장한다.
  - 실행 config가 보유한 핵심 22개 파라미터 중 run 단위 파일에서 직접 확인되는 항목은 `epochs` 1개였다.
4. VFLS 동역학 로그는 충분히 저장되었다.
  - step 로그에 `T`, `S_ema`, `Deficit`, `T_direction`, `brake_active`, `s_real`, `s_fake`가 저장된다.

#### 정량 지표

실행 검증 지표를 다음과 같이 정의한다.

$$
C_{run} = \frac{|\mathcal{R}_{logs} \cap \mathcal{R}_{out}|}{|\mathcal{R}_{out}|}
$$

$$
C_{\theta} = \frac{|\Theta_{logged} \cap \Theta_{critical}|}{|\Theta_{critical}|}
$$

$$
C_{mixed} = \frac{N_{non\text{-}run\ logs}}{N_{all\ logs}}
$$

R5(V5 Final84) 감사 결과는 다음과 같다.

- $C_{run}=84/84=1.000$
- $C_{\theta}=1/22=0.045$
- $C_{mixed}=7/91=0.077$

해석: 실행 커버리지는 완전하며, 파라미터 관측성은 개선 여지가 크고, 로그 패키지는 운영 로그 동봉형이다.

#### 한계와 원인

1. run 단위 파라미터 스냅샷 부재
  - 원인: `run_log` 직렬화 시 `effective_config`/`optimizer`/`controller params` 저장 경로가 없다.
2. `Deficit` 필드의 모드별 의미 차이
  - 원인: V2 계열에서는 `Deficit` 컬럼이 `s_norm` 프록시로 기록된다.
3. 집계 단계의 정보 손실
  - 원인: `aggregate_outputs.py`는 `METRIC_KEYS` 중심 집계로 설계되어 파라미터 provenance를 확장 저장하지 않는다.
4. 패키지 구성의 감사 비용 증가
  - 원인: `logs.zip`이 run 로그와 shard/aggregate 운영 로그를 함께 패키징한다.

#### 개선안 (우선순위)

1. **Run-level 설정 스냅샷 고정 저장 (P0)**
  - `run_log.json`에 `effective_config`, `optimizer`, `controller`, `provenance(config_hash, git_commit, env)` 필드 추가
  - 기대효과: 파라미터 재현성과 사후 검증 일관성 확보
2. **로그 패키지 분리 (P0)**
  - `run_logs.zip`(84개 run 로그 전용)과 `orchestration_logs.zip`(shard/aggregate) 이원화
  - 기대효과: 실행 검증, 장애 분석, 인수인계 검색 비용 절감
3. **집계 로그 확장 (P1)**
  - `final_log.json`의 `runs` 항목에 config hash와 controller summary 포함
  - 기대효과: summary 단계에서도 실험 설정 비교 가능
4. **자동 감사 스크립트 도입 (P1)**
  - 릴리즈 전 `C_run`, `C_{\theta}`, `C_{mixed}` 자동 계산 및 기준 미달 시 경고
  - 기대효과: 문서/결과 릴리즈 품질의 정량 게이트 확보

#### 다음 버전 승인 기준

- 실행 완결성: $C_{run}=1.0$
- 파라미터 관측성: $C_{\theta} \ge 0.95$
- 패키지 혼합도: $C_{mixed}=0$ (run 로그 패키지 기준)
- 문서 기준: 본 절의 지표/근거 파일 경로를 버전 업데이트마다 동일 형식으로 갱신

## R5(V5) 시행착오 기반 수학적 원인분석과 개선안 (개선안별 섹션)

본 절은 "실시간 개입"을 유지한 채 제어식을 재설계하기 위한 수학적 근거를 제시한다.
모든 수치는 R5(V5 Final84) run-level 원본(`runs/*/run_log.json`, `runs/*/training_steps.json`)에서 재계산한 값이다.

### 공통 관측 행렬 (증명/검증 입력)

1. MNIST에서 개입강도-품질 연관이 강하다.
  - $\mathrm{corr}(\mathrm{FID}, t_{mean})=0.611$
  - $\mathrm{corr}(\mathrm{FID}, \mathrm{sat\_ratio})=0.544$
  - $\mathrm{corr}(\mathrm{FID}, \mathrm{brake\_ratio})=0.956$
  - $\mathrm{corr}(\mathrm{FID}, \mathbb{E}[1/T])=-0.607$
2. CIFAR-10에서는 같은 지표의 선형 연관이 약하다.
  - $\mathrm{corr}(\mathrm{FID}, t_{mean})=-0.136$
  - $\mathrm{corr}(\mathrm{FID}, \mathrm{sat\_ratio})=0.107$
  - $\mathrm{corr}(\mathrm{FID}, \mathrm{brake\_ratio})=0.183$
3. MNIST-DCGAN의 V4 tau sweep은 U자형 실패 패턴을 보인다.
  - baseline: FID 40.31, $t_{mean}=1.000$, sat 0.000, brake 0.0000, $\mathbb{E}[1/T]=1.000$
  - tau0.2: FID 188.91, $t_{mean}=1.585$, sat 0.471, brake 0.0911, $\mathbb{E}[1/T]=0.693$
  - tau0.5: FID 53.49, $t_{mean}=1.356$, sat 0.061, brake 0.0121, $\mathbb{E}[1/T]=0.787$
  - tau1.0: FID 145.81, $t_{mean}=1.449$, sat 0.197, brake 0.0478, $\mathbb{E}[1/T]=0.745$
4. 코드상 손실 구조는 개입강도의 수학적 영향 경로를 명확히 가진다.
  - Hinge 경로: $L_G=-\ell/T$, $\partial L_G/\partial \ell=-1/T$
  - BCE 비보상 경로: $L_G=\mathrm{BCE}(\ell/T,1)$, $\partial L_G/\partial \ell=(\sigma(\ell/T)-1)/T$
  - BCE 보상 경로(V2 계열): $L_G=T\cdot\mathrm{BCE}(\ell/T,1)$, $\partial L_G/\partial \ell=\sigma(\ell/T)-1$

---

### 개선안 1: Gradient-floor 상한 제어 ($T$ hard cap)

문제 정의:

비보상 경로에서 기울기 스케일은 $1/T$에 의해 직접 축소된다.

$$
\left|\frac{\partial L_G}{\partial \ell}\right| \le \frac{1}{T}
$$

제안식:

$$
T_t^{new}=\min\left(T_t^{raw},\;T_{cap}\right),\quad T_{cap}=\frac{1}{\gamma_{min}},\;\gamma_{min}\in(0,1]
$$

수학적 검정:

모든 step에서 $T_t\le T_{cap}$이면 $1/T_t\ge\gamma_{min}$이 성립한다.
따라서 hinge 경로의 기울기 크기는 하한 $\gamma_{min}$으로 보장된다.

실측 대조:

MNIST-DCGAN tau0.2는 $\mathbb{E}[1/T]=0.693$로 baseline(1.0) 대비 30.7% 축소 상태다.
$\gamma_{min}=0.85$를 정책값으로 두면 $T_{cap}=1.176$이며, 현행 포화구간(sat 0.471) 제거가 필수 조건으로 도출된다.

검증 결론:

상태: **부분입증**. 수식 하한은 엄밀히 성립한다. 로그 재검정에서 $\gamma_{min}=0.85$ 기준 위반률이 평균 0.1615, 최대 0.8751로 나타나 안전장치 필요성은 확인되었다. 다만 cap 적용 후 재학습 실증은 아직 없다.

---

### 개선안 2: V1/V4 경로에 BCE 보상항 도입 (V2 원리 결합)

문제 정의:

V1/V4의 BCE 경로는 비보상 형태라서 $1/T$ 배율 손실이 존재한다.

제안식:

$$
L_G^{comp}=T\cdot\mathrm{BCE}(\ell/T,1)
$$

수학적 증명:

체인룰로

$$
\frac{\partial L_G^{comp}}{\partial \ell}
=T\left(\sigma(\ell/T)-1\right)\frac{1}{T}
=\sigma(\ell/T)-1
$$

따라서 선형 $1/T$ 감쇠항이 제거된다.

실측 대조:

MNIST에서 고개입 구간(V4 tau0.2, $t_{mean}=1.585$)은 높은 열화(FID 188.91)를 동반한다.
동일 조건에서 기울기 감쇠항을 제거하면 개입-기울기 손실 결합을 분리해 관찰할 수 있다.

검증 결론:

상태: **부분입증**. 미분식으로 $1/T$ 감쇠 제거는 증명되었다. 그러나 V1/V4 경로에 실제 이식한 재학습 결과가 없어 성능효과는 미검증이다.

---

### 개선안 3: 아키텍처-정규화 Deficit ($z$-score deficit)

문제 정의:

같은 deficit 임계값이 아키텍처별로 다른 개입량을 만든다.

제안식:

$$
d_t^{norm}=\frac{s_{real,t}-s_{fake,t}}{\mathrm{MAD}(s_{real})+\mathrm{MAD}(s_{fake})+\epsilon}
$$

수학적 성질:

$s' = a s + b\;(a>0)$ 변환에서 분자/분모가 동일 배율로 변해 $d_t^{norm}$는 스케일 불변성을 갖는다.

실측 대조:

V4만 분리하면 deficit-FID 상관이 CIFAR-10에서 음(-0.823), MNIST에서 양(+0.852)으로 부호가 바뀐다.
단일 절대 임계값이 데이터셋/아키텍처 공통 기준이 아님을 수치로 확인했다.

검증 결론:

상태: **보류**. 정규화 deficit은 CIFAR-10에서 상관 개선($-0.240 \rightarrow -0.832$)을 보였지만, MNIST에서는 설명력이 약했다($-0.219 \rightarrow -0.073$, V4-only에서 $0.108$). 따라서 보편 개선으로 단정할 수 없다.

---

### 개선안 4: 고정 tau 대신 분위수 기반 적응 tau

문제 정의:

MNIST-DCGAN에서 tau 0.2, 0.5, 1.0이 U자형 손실을 보여 고정 tau의 정합성이 낮다.

제안식:

$$
\mathrm{tau}_{t+1}=(1-\eta)\,\mathrm{tau}_t+\eta\,Q_q\left(d^{norm}_{t-w:t}\right),\quad 0<\eta\ll1
$$

수학적 검정:

$Q_q$는 단조 함수이며 EMA 혼합은 BIBO 안정성을 갖는다.
즉 입력 분위수 범위가 유한하면 $\tau_t$도 유한 구간에 머문다.

실측 대조:

MNIST-DCGAN에서 tau0.5가 tau0.2/1.0보다 낮은 열화(FID 53.49 vs 188.91/145.81)를 기록했다.
최적점이 정적 상수가 아니라 상태 의존량임을 실험이 확인한다.

검증 결론:

상태: **보류**. U자형 tau sweep으로 고정값의 취약성은 확인되지만, 적응 tau 자체의 오프라인/온라인 우월성 검증은 수행되지 않았다.

---

### 개선안 5: Hysteresis 임계값 쌍 ($\tau_{lo},\tau_{hi}$)

문제 정의:

임계점 주변에서 up/down 전이가 반복되면 제어 잡음이 증가한다.

제안식:

$$
\begin{aligned}
&\text{if }d_t^{norm}>\tau_{hi}: \text{heat mode}\\
&\text{if }d_t^{norm}<\tau_{lo}: \text{cool mode}\\
&\text{otherwise: hold}
\end{aligned}
\qquad (\tau_{lo}<\tau_{hi})
$$

수학적 검정:

노이즈 진폭이 $\delta<\frac{\tau_{hi}-\tau_{lo}}{2}$이면 모드 스위칭은 단일 임계값 대비 엄격히 감소한다.

실측 대조:

sngan_r2_fixed_tau1.0(cifar10)의 down 비율은 0.928로 매우 높다.
현재 제어는 냉각 스위칭 빈도가 높고 hold 비율(0.052)이 낮다.

검증 결론:

상태: **보류**. 전이 불균형 근거(down 0.928, hold 0.052)는 확인되었으나, 히스테리시스 적용 후 전이율·FID 개선을 검증한 결과는 없다.

---

### 개선안 6: Brake 트리거를 z-score + 연속 발생 조건으로 재정의

문제 정의:

현재 브레이크는 d_loss 비율 조건 중심이라 오탐 가능성이 높다.

제안식:

$$
z_t=\frac{\mu_{D,t}-D_t}{\sigma_{D,t}+\epsilon},\quad
I_t=\mathbf{1}[z_t>z_0],\quad
\sum_{j=t-m+1}^{t} I_j = m \Rightarrow \text{trigger}
$$

수학적 검정:

단측 Cantelli 부등식으로

$$
\Pr(z_t\ge k)\le \frac{1}{1+k^2}
$$

연속 $m$회 조건을 결합하면 오탐 상한은 추가로 감소한다(독립 근사에서 거듭제곱 감쇠).

실측 대조:

MNIST에서 $\mathrm{corr}(\mathrm{FID},\mathrm{brake\_ratio})=0.956$, $\mathrm{corr}(D_{final},\mathrm{brake\_ratio})=-0.486$이다.
브레이크 빈도 증가는 품질 열화와 강하게 결합되어 있다.

검증 결론:

상태: **부분입증**. MNIST에서 $\mathrm{corr}(\mathrm{FID},\mathrm{brake\_ratio})=0.956$으로 현행 규칙의 위험은 강하게 확인되었다. 다만 z-score 규칙 자체의 우월성은 후속 실험이 필요하다.

---

### 개선안 7: 개입 에너지 예산 제약 (Intervention Budget)

문제 정의:

개입량 제약이 없으면 $T$와 brake가 과도하게 누적될 수 있다.

제안식:

$$
\mathcal{E}_{int}=\frac{1}{N}\sum_{t=1}^{N}\left[(T_t-1)^2+\lambda_b\,\mathbf{1}_{\text{brake},t}\right],\quad
\mathcal{E}_{int}\le B
$$

수학적 검정:

Jensen로

$$
\left(\mathbb{E}[T-1]\right)^2 \le \mathbb{E}\left[(T-1)^2\right] \le \mathcal{E}_{int}
$$

따라서 평균 개입 편차는 예산 $B$로 직접 상한화된다.

실측 대조:

MNIST-DCGAN tau0.2는 sat 0.471, brake 0.0911, $\mathbb{E}[1/T]=0.693$로 예산 초과형 패턴을 보인다.

검증 결론:

상태: **부분입증**. 예산식의 상한 성질은 수학적으로 성립하며, MNIST에서 개입에너지 $E$와 FID 상관이 0.726으로 높다. 반면 CIFAR-10 설명력은 약해(dataset-dependent) 단독 규칙화는 보류한다.

---

### 개선안 8: 목표함수를 FID 중심에서 안정화 위험 최소화로 확장

문제 정의:

실시간 제어의 1차 목적은 품질 최고치가 아니라 붕괴 회피와 기울기 보존이다.

제안식:

$$
R_t=\alpha\,\mathbf{1}_{T_t\ge T_{sat}}
+\beta\,\mathbf{1}_{\text{brake},t}
+\gamma\,\max(0,\tau_D-D_t)
+\delta\,\max(0,\tau_s-s_{fake,t})
$$

$$
\min\;\bar R = \frac{1}{N}\sum_t R_t
$$

수학적 검정:

$R_t\ge0$이며 각 항은 위험 사건의 상계 지표다. $\bar R$ 최소화는 위험 사건의 발생률과 강도를 동시 축소한다.

실측 대조:

MNIST에서 sat/brake 증가와 FID 열화가 동행한다.
따라서 제어기의 1차 튜닝 목적을 $\bar R$로 두는 것은 측정 가능 목표에 부합한다.

검증 결론:

상태: **부분입증**. 위험함수 $R$는 비음수 상계로서 정의 가능하고, MNIST에서 FID와 0.647 상관을 보였다. CIFAR-10에서는 0.108로 약하므로 운영 보조목표로만 채택 가능하다.

---

### 개선안 9: 2-자유도 제어 (Fast/Slow 분리)

문제 정의:

단일 상태변수로 빠른 이상과 느린 드리프트를 동시에 처리하면 과개입 또는 지연이 발생한다.

제안식:

$$
\log T_t = u_t^{fast}+u_t^{slow}
$$

$$
u_{t+1}^{fast}=\rho_f u_t^{fast}+k_f(d_t^{norm}-\tau_t),\quad
u_{t+1}^{slow}=\rho_s u_t^{slow}+k_s(\bar d_t-\tau_t),\;\rho_f<\rho_s
$$

수학적 검정:

선형 상태공간에서 $|\rho_f|,|\rho_s|<1$이면 각 경로는 안정이며 합성 경로도 bounded다.

실측 대조:

MNIST-DCGAN V4는 급격한 상승과 장시간 고개입이 공존한다($t_{mean}$ 증가 + sat 증가).
빠른 경로와 느린 경로를 분리하면 개입 시간상수를 분리 튜닝할 수 있다.

검증 결론:

상태: **가설**. 선형 안정 조건은 이론적으로 성립하지만, 현재 로그만으로 fast/slow 분리의 실증 우월성은 확인되지 않았다.

---

### 개선안 10: Brake 이후 유한시간 회복 모드 + 강제 냉각

문제 정의:

브레이크 후 즉시 재가열이 반복되면 사실상 상시 개입 상태가 된다.

제안식:

브레이크 트리거 시

$$
T_{t:t+H-1}=T_{rec},\quad
T_{t+H+j}=1+(T_{rec}-1)e^{-\lambda j}
$$

수학적 검정:

회복 모드 길이 $H$와 감쇠율 $\lambda$가 주어지면 고개입 체류시간은 닫힌형태로 상한화된다.

실측 대조:

MNIST-DCGAN tau0.2의 brake 비율 0.0911은 절대 횟수로 8,538.7/epoch-scale 수준이다.
브레이크 후 재가열 차단 없이 반복 개입이 가능하다는 정량 신호다.

검증 결론:

상태: **부분입증**. MNIST에서 최대 브레이크 연속길이와 FID 상관이 0.966으로 매우 높아 회복모드 필요성은 강하게 지지된다. 다만 회복모드 적용 성능 검정은 미실행이다.

---

### 개선안 11: 파라미터 식별성 지수 기반 자동 비활성화

문제 정의:

일부 구간에서는 tau 변경이 제어 궤적을 거의 바꾸지 않는다.

제안식:

$$
I_{id}=\frac{\mathrm{Var}_{\tau\in\mathcal{T}}\left(\mathbb{E}[T\mid\tau]\right)}{\mathrm{Var}(T)+\epsilon}
$$

정책:

$$
I_{id}<\kappa \Rightarrow \text{controller off 또는 parameter retune}
$$

수학적 검정:

$I_{id}\approx0$이면 파라미터 민감도가 거의 0이므로 해당 파라미터는 현재 상태에서 비식별(non-identifiable)이다.

실측 대조:

MNIST에서 sngan_r5 tau0.6/0.8/1.0의 seed별 FID와 $t_{mean}$이 사실상 동일하다.
이는 tau 스윕이 유효 탐색 축으로 작동하지 않는 구간이 존재함을 보여준다.

검증 결론:

상태: **부분입증**. V1 tau 변형의 T-시퀀스 해시가 seed별로 대부분 동일(unique hashes=1)하여 식별성 저하 자체는 입증되었다. 자동 비활성화 정책의 최적성은 추가 검증이 필요하다.

---

### 개선안 12: Lyapunov 제약 PI 업데이트 (안정성 증명형)

문제 정의:

경험적 규칙 기반 업데이트는 안정성 보증이 약하다.

제안식:

$$
e_t=d_t^{norm}-\tau_t,
\quad
u_{t+1}=\Pi_{[0,\log T_{max}]}
\left(u_t+k_p e_t+k_i\sum_{j=1}^{t}e_j\right),
\quad T_t=e^{u_t}
$$

Lyapunov 후보:

$$
V_t=a e_t^2+b u_t^2
$$

수학적 검정:

적절한 $(k_p,k_i)$와 anti-windup 투영 $\Pi$를 사용하면 포화 외 영역에서 $\Delta V_t<0$ 조건을 설계할 수 있다.

실측 대조:

현재 로그는 높은 brake-상관과 포화비율을 보여, gain 제약 없는 규칙 업데이트의 한계를 드러낸다.

검증 결론:

상태: **가설**. Lyapunov 틀은 타당하지만, 본 시스템에서 $\Delta V_t<0$를 만족하는 구체 이득영역($k_p,k_i$)은 아직 계산되지 않았다.

---

### 시행 우선순위 (실험 설계 순서)

1. 개선안 1, 2, 6을 먼저 적용해 기울기 하한과 브레이크 오탐을 동시에 제어한다.
2. 개선안 3, 4, 5를 적용해 임계값 체계를 정규화/적응/히스테리시스로 재구성한다.
3. 개선안 7, 8, 10으로 개입 예산과 붕괴위험 목적함수를 운영 정책으로 고정한다.
4. 개선안 9, 11, 12를 적용해 장기적으로 제어기 식별성과 안정성 보증을 확립한다.

위 순서는 기존 V1/V2legacy/V4 원리를 대체하지 않고 결합·절충·조절하는 방식으로 구성했다.

### 자체 반증 리뷰 (과장 제거 결과)

아래 항목은 기존 서술 중 과장 가능성을 확인하여 **철회 또는 보류**한 주장이다.

1. 철회: "정규화 deficit이 데이터셋 공통 해법" 주장
  - 반증 근거: 정규화 deficit의 FID 설명력은 CIFAR-10에서 강했지만 MNIST에서는 약했다.
2. 철회: "적응 tau가 필수" 주장
  - 반증 근거: 고정 tau의 한계는 확인되나, 적응 tau의 실제 우월성 실험이 없다.
3. 철회: "히스테리시스가 직접 해결" 주장
  - 반증 근거: 전이 불균형 증거는 있으나 적용 후 성능 검정이 없다.
4. 보류: "z-score brake가 즉시 우월" 주장
  - 반증 근거: 현행 brake 위험은 입증되었으나 대체 규칙의 비교 실험이 없다.
5. 보류: "Lyapunov-PI로 안정성 보증 완료" 주장
  - 반증 근거: 구조만 제시되었고 이득영역 계산 및 실험 검증이 없다.

정리: 현재 문서의 개선안은 **수학적 가능성**과 **로그 기반 실증**을 분리하여 서술한다. 실증이 없는 항목은 가설/보류로 유지하며, 채택 판정은 재학습 검정 후에만 수행한다.

### 문헌 기반 근거 매핑 (이론 근거 vs 로그 실증 분리)

아래는 외부 이론의 출처와 본 문서 개선안의 연결 관계를 분리해 기록한다.

1. Two-Time-Scale Update Rule (Heusel et al., NeurIPS 2017)
  - 연결 개선안: 9, 12
  - 이론 근거: 서로 다른 시간상수의 업데이트가 안정성 분석의 기본 틀을 제공한다.
  - 로그 실증 상태: **미완료** (본 문서는 로그 상관과 전이행렬까지만 확인)
2. Spectral Normalization for GANs (Miyato et al., 2018)
  - 연결 개선안: 1, 2, 8
  - 이론 근거: 판별자 Lipschitz 제약과 기울기 스케일 보존의 필요성을 뒷받침한다.
  - 로그 실증 상태: **부분완료** (R5(V5)는 SN 경로를 사용하며, 개입강도-손실 상관을 확인)
3. CUSUM / Sequential Change Detection (Page, 1954)
  - 연결 개선안: 6
  - 이론 근거: 임계 초과의 연속성 조건으로 오탐을 제어하는 통계적 검출 원리.
  - 로그 실증 상태: **미완료** (현행 brake 위험성만 확인, 대체 규칙 비교 미실행)
4. Cantelli Inequality (one-sided concentration)
  - 연결 개선안: 6
  - 이론 근거: 단측 꼬리확률 상한으로 trigger false positive 상한을 설정 가능.
  - 로그 실증 상태: **부분완료** (브레이크 과다와 열화 상관 확인, 확률상한 직접추정은 미실행)
5. Anti-windup PI control (예: Astrom & Rundqwist, 1989)
  - 연결 개선안: 10, 12
  - 이론 근거: 포화 시스템에서 적분기 누적을 제한해 회복 지연을 줄이는 고전 제어 원리.
  - 로그 실증 상태: **부분완료** (브레이크 연속길이-열화 상관 0.966 확인, 제어기 적용 검증 미실행)
6. Robust scale normalization (MAD 기반)
  - 연결 개선안: 3, 4
  - 이론 근거: heavy-tail/noise 하에서 분산 대신 강건한 스케일 추정량 사용.
  - 로그 실증 상태: **보류** (CIFAR에서는 설명력 상승, MNIST에서는 비일관)

주의: 위 문헌 매핑은 "이론 출처"를 명시한 것이며, 본 저장소의 성능 우월성 주장은 오직 R5(V5 Final84) 내부 로그 검증값으로만 확정한다.

---

## R5A (V5A): delta-VFLS (이중 EMA 변화율 기반)

**상태**: 구현 완료, 실행 대기  
**구현 위치**: `RUNPOD_SUITE/trainers/train_gan_family.py` — `VFLSV5AController`  
**실험 config**: `RUNPOD_SUITE/configs/suite_config_v5.json`

### 설계 배경

V4의 근본 문제: `deficit = s_real_ema - s_fake_ema`는 D의 자연 학습(s_real 증가)과 모드 붕괴(s_fake 감소)를 구별하지 못한다.

MNIST 베이스라인 trajectory (실측):

- s_real: epoch 0(0.36) → epoch 99(0.51) 지속 상승 (D 학습 때문)
- s_fake: epoch 0(0.29) → epoch 30(0.21) 감소 후 0.23~0.24 안정
- delta(s_fake): -0.065~+0.053 사이 노이즈 수준 진동

R5A(V5A) 접근: s_fake의 **절대값**이 아닌 **변화율(delta)**로 붕괴 감지. s_real과 독립적.

### 핵심 로직

```python
s_fake      = log1p(Var(logits_fake))
fast_ema    = EMA(s_fake, decay=0.95)   # 단기 추세
slow_ema    = EMA(s_fake, decay=0.99)   # 장기 기준선
delta       = fast_ema - slow_ema       # MACD 방식

# delta < 0: 단기가 장기보다 낮음 = 하락 추세
# delta ≈ 0: fast ≈ slow = 안정
if delta < -tau for k consecutive steps:
    T <- min(T * 1.3, T_max)
else:
    T <- max(T * 0.995, 1.0)

# Emergency brake (V1/V2/V4 공통)
if d_loss < d_loss_ema * 0.3: T = T_max
```

### 이중 EMA를 쓴 이유

단일 EMA의 `delta = ema[t] - ema[t-1]` 방식은 배치 분산 노이즈가 EMA를 거친 후에도 delta에 직접 전달된다.
이중 EMA(fast=0.95, slow=0.99)는 두 EMA 모두 스무딩되어 있어 스텝 간 노이즈를 억제한다.
안정 구간에서 `fast ≈ slow → delta ≈ 0`이므로 오개입이 구조적으로 억제된다.

### 실험 설계

| 모델명 | tau | 의도 |
|---|---|---|
| sngan_r5a_fixed_tau0.005 | 0.005 | 보수적 (작은 하락만 감지) |
| sngan_r5a_fixed_tau0.010 | 0.010 | 중간 |
| sngan_r5a_fixed_tau0.020 | 0.020 | 적극적 |

- tau 스케일: fast-slow 차이값은 s_fake 절대 변화량보다 작으므로 0.005~0.020 범위가 적합 (단, 실험 후 재조정 필요)

### 로깅

- `Deficit` 컬럼 = delta (음수 가능, 하락 시 음수)
- `S_ema` 컬럼 = fast_ema (s_fake 단기 추세)

### 결과

실행 대기 중. 베이스라인 비교 기준:

- sngan baseline: CIFAR FID 26.90 ± 0.66, MNIST FID 13.66 ± 3.17

---

## R5B (V5B): ratio-VFLS (logit 분산 공간 상대 비율)

**상태**: 구현 완료, 실행 대기  
**구현 위치**: `RUNPOD_SUITE/trainers/train_gan_family.py` — `VFLSV5BController`  
**실험 config**: `RUNPOD_SUITE/configs/suite_config_v5.json`

### 설계 배경

V4는 `deficit = max(0, s_real - s_fake)` 절대값 기반이라 단일 tau로 두 데이터셋을 커버하기 어렵다.
V3은 sigmoid 공간 ratio를 사용했으나 포화 문제와 auto-tau 버그로 실패했다.

R5B(V5B) 접근: **logit 분산 공간**에서 `ratio = s_fake_ema / s_real_ema`로 G의 상대적 다양성 측정.

- sigmoid 공간이 아니므로 포화 없음
- SN 환경(logit이 작고 안정)에서 ratio가 의미 있는 값을 가짐

### MNIST/CIFAR 안정 ratio 실측 (R5(V5) trajectory 기준)

| 데이터셋 | 안정 ratio 범위 | 비고 |
|---|---|---|
| MNIST | 0.44~0.51 | epoch 30~99 평균 ~0.46 |
| CIFAR | ~0.63 | s_fake(0.161)/s_real(0.257) 기준 |

이 수치가 tau 설계의 직접 근거다.

### 핵심 로직

```python
s_fake  = log1p(Var(logits_fake))
s_real  = log1p(Var(logits_real))
# 두 신호 모두 EMA
ratio   = s_fake_ema / (s_real_ema + 1e-8)

if ratio < tau for k consecutive steps:
    T <- min(T * 1.3, T_max)
else:
    T <- max(T * 0.995, 1.0)

# Emergency brake
if d_loss < d_loss_ema * 0.3: T = T_max
```

### 실험 설계 및 tau 근거

| 모델명 | tau | 대상 데이터셋 | 근거 |
|---|---|---|---|
| sngan_r5b_fixed_tau0.35 | 0.35 | MNIST | 안정 구간 하한(0.44) 아래 → 과잉 붕괴 시만 개입 |
| sngan_r5b_fixed_tau0.40 | 0.40 | MNIST | 안정 구간 하한 근처 → 보수적 개입 |
| sngan_r5b_fixed_tau0.50 | 0.50 | CIFAR | 안정 구간(0.63) 아래 → 중간 |
| sngan_r5b_fixed_tau0.55 | 0.55 | CIFAR | 안정 구간 하한 근처 → 보수적 |
| sngan_r5b_fixed_tau0.60 | 0.60 | CIFAR | 안정 구간 직전 → 적극적 개입 |

tau=0.30~0.40은 CIFAR ratio(~0.63)보다 낮으므로 CIFAR에서 사실상 비활성 → 제외.

### V3과의 차이

| 항목 | V3 | R5B(V5B) |
|---|---|---|
| ratio 공간 | sigmoid 출력 분산 | logit 분산 |
| 포화 여부 | sigmoid → [0,1] 포화 | log1p(Var) → 포화 없음 |
| tau 설정 | auto-tuning (초기 폭주) | 고정 + trajectory 기반 캘리브레이션 |
| 제어 방식 | 연속 sigmoid | 이산 ×1.3 (V2 스타일) |

### 알려진 한계

데이터셋마다 안정 ratio가 다르므로 "단일 tau로 모든 데이터셋 커버"는 현재 불가능.
이번 실험에서 MNIST용 tau와 CIFAR용 tau를 동시에 실험해 각각의 유효 범위를 확인한다.

### 로깅

- `Deficit` 컬럼 = ratio (항상 양수, 0~∞)
- `S_ema` 컬럼 = s_fake_ema

### 결과

실행 대기 중.



