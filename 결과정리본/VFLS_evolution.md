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
7. V5: 아키텍처 정합화 + V1/V2legacy/V4 동일 파이프라인 비교

## 기록 원칙

- V0~V4 섹션은 당시 구현/실험 맥락을 보존한다.
- 현재 운영 기준은 V5이며, V2 계열은 V5 매트릭스에서 `v2legacy` 라벨로 비교한다.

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

**참고 이력(보조)**: `9e940f1` → `e3e7a72` (ATS→VFLS 리네임) → `8bfe08f`(V5) 이후  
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
- 현재 운영 반영: V5에서는 `sngan_v2legacy_fixed_tau*` 계열로 동일 아이디어를 재검증한다.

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

[V4 → V5] **(아키텍처 정합화 + Final84 운영화)**
  변경: SNGAN 판별기를 Miyato-2018 32x32 구조로 교체, SN 경로 bias=True 적용,
    VFLS V1 controller 복원, T 시계열/브레이크 로그 및 t_stats 집계 추가
  운영: suite_config_final.json 기반 84-run(2 datasets x 14 models x 3 seeds),
    run_shards_onepod.sh 기반 1팟 4GPU 병렬 실행 + 자동 통합 집계 파이프라인 확립
  상태: 실행 인프라 정리 완료, V5 수치 결과는 full run 완료 후 업데이트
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
| sngan_v4_fixed | MNIST | **19.34 ± 2.17** | 2.13 ± 0.03 | 0.037 | 0.000 | ✅ (29.59 대비 개선) |
| sngan_v4_fixed | CIFAR-10 | 53.57 ± 2.70 | 4.72 ± 0.23 | 0.461 | 0.049 | ⚠️ (44.20 대비 **후퇴**) |
| dcgan_v4_fixed | CIFAR-10 | **50.79 ± 15.51** | 5.71 ± 0.02 | 0.676 | 0.006 | ✅ (122.2 대비 **강점**) |
| dcgan_v4_fixed | MNIST | 378.68 ± 42.81 | 1.40 ± 0.47 | 0.259 | 0.000 | 💀 (189.5 대비 **붕괴**) |

### 🛑 종합 결론: 범용 임계값($\tau$)의 실패 및 새로운 가설
VFLS V4는 **"0.2라는 단일 임계값으로 모든 조합을 정복하겠다"**는 야심찬 시도였으나, 실험 결과 **성공과 실패가 극명히 갈리는 실패한 범용화**로 판명됨.

1.  **실패 원인**: 0.2라는 수치는 CIFAR-10/DCGAN의 붕괴를 막기에는 적절했으나, (상대적으로 안정한) SNGAN/CIFAR-10에게는 너무 높은 문턱($\tau$)이 되어 불필요한 노이즈를 주입함.
2.  **데이터셋-아키텍처 상호작용**: DCGAN/MNIST(378)의 붕괴는 VFLS의 결손값 신호가 특정 해상도(64x64)와 데이터셋 특성 하에서 오히려 발산 신호를 유도할 수 있음을 시사함.
3.  **향후 방향**: "데이터셋 불문 단일 타우" 보다는, 학습 초반 D-G의 상호 분산 수렴 속도를 추적하여 **동적으로 적응하는 하이브리드 인자와 데이터셋별 가중치**가 필수적임.

---

## V5: Final-84 통합 실험 (Miyato-SNGAN + V1/V2legacy/V4)

**상태**: 운영 파이프라인 반영 완료 (수치 표는 실행 완료분 기준 갱신)  
**핵심 목표**: 아키텍처 정합성을 맞춘 동일 조건에서 SNGAN/DCGAN 및 VFLS 버전(V1/V2legacy/V4)을 재현 가능한 단일 파이프라인으로 비교

### V5 설계 변경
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

### V5 실험 매트릭스

| 항목 | 설정 |
|---|---|
| Config | `RUNPOD_SUITE/configs/suite_config_final.json` |
| Datasets | `cifar10`, `mnist` (2개) |
| Seeds | `42`, `123`, `456` (3개) |
| Models | baseline 2개 + SNGAN(V1 3 + V2legacy 3 + V4 3) + DCGAN(V4 3) = 14개 |
| 총 run 수 | 2 x 14 x 3 = **84** |

### V5 실행 정책
- 기본 실행(1팟 4GPU): `NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash RUNPOD_SUITE/scripts/run_shards_onepod.sh RUNPOD_SUITE/configs/suite_config_final.json`
- 실행 후 결과 회수: `outputs_vfls_final_benchmark` 한 폴더만 다운로드
- 경량 회수: `fid_samples` 정리 후 `package_results.sh outputs_vfls_final_benchmark`

### V5 기록 상태
- 구현 및 실행 체인 검증(문법/참조/집계 경로): 완료
- 성능 수치(FID/IS/KID mean±std): 최신 full run 결과 기준으로 본 섹션 갱신

