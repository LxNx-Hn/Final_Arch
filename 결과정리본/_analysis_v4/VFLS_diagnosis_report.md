# VFLS 진단 보고서 (v4)

## 데이터 소스
- 결과 로그 소스: `결과정리본/_unzip_temp/outputs_v4_Tau02/outputs_v4`
- 집계 요약(JSON): `결과정리본/_analysis_v4/v4_diagnostics_summary.json`
- 간략 집계(JSON): `결과정리본/_analysis_v4/v4_diagnostics_compact.json`

## 1) 버그 확인: fixed vs warmup 동일 원인

### 1-1. 결과 수치 동일성 (증거)
- `dcgan_v4_fixed`와 `dcgan_v4_warmup`가 cifar10/mnist에서 표 값이 완전히 동일
- `sngan_v4_fixed`와 `sngan_v4_warmup`도 mnist에서 완전히 동일

근거 파일:
- `결과정리본/_unzip_temp/outputs_v4_Tau02/outputs_v4/RESULTS_SUMMARY.md` (라인 5~8, 10~11, 17~19, 25~28)

### 1-2. step 로그 동일성 (증거)
- fixed/warmup 쌍의 `training_steps`를 seed별 비교한 결과 모두 identical=true
- 단, `sngan_v4_warmup/cifar10`는 warmup run 디렉터리가 없음

근거 파일:
- `결과정리본/_analysis_v4/v4_diagnostics_compact.json`

### 1-3. 코드 경로 확인 (핵심 버그)
- warmup 활성 조건을 계산하는 변수는 `vfls_active_now`인데,
- DCGAN/SNGAN 경로에서 실제 분기 조건을 `if vfls_active is not None:`로 체크해서 warmup 지연이 무시됨

근거 코드:
- warmup 계산: `RUNPOD_SUITE/trainers/train_gan_family.py` 884~888
- 실제 G step 분기(문제): `RUNPOD_SUITE/trainers/train_gan_family.py` 1095
- 로깅도 warmup 무시: `RUNPOD_SUITE/trainers/train_gan_family.py` 1125

즉, fixed와 warmup이 사실상 같은 경로로 돌아 동일 결과가 나온 것으로 판단됨.

## 1-4. config / seed 공유
- config: `RUNPOD_SUITE/configs/suite_config_v4.json`
  - suite_name: `v4_deficit_benchmark` (line 2)
  - models: line 9
  - seeds: `[42, 123, 456]` (line 15)
  - `vfls_tau=0.2` (line 31)
  - `vfls_warmup_epochs=5` (line 35)

참고:
- manifest에는 `sngan_v4_warmup/cifar10/seed42`만 있고(라인 111~115), seed123/456 warmup-cifar run은 없음.

## 2) trajectory 로그 (step 단위) 산출물

요청 4개 실험에 대해 CSV/JSON 생성 완료:

- `결과정리본/_analysis_v4/trajectory/sngan_v4_fixed__cifar10__trajectory.csv`
- `결과정리본/_analysis_v4/trajectory/sngan_v4_fixed__cifar10__trajectory.json`
- `결과정리본/_analysis_v4/trajectory/sngan_v4_fixed__mnist__trajectory.csv`
- `결과정리본/_analysis_v4/trajectory/sngan_v4_fixed__mnist__trajectory.json`
- `결과정리본/_analysis_v4/trajectory/dcgan_v4_fixed__cifar10__trajectory.csv`
- `결과정리본/_analysis_v4/trajectory/dcgan_v4_fixed__cifar10__trajectory.json`
- `결과정리본/_analysis_v4/trajectory/dcgan_v4_fixed__mnist__trajectory.csv`
- `결과정리본/_analysis_v4/trajectory/dcgan_v4_fixed__mnist__trajectory.json`

컬럼:
- `step`, `T`, `deficit_ema`, `s_real`, `s_fake`, `d_loss`, `g_loss`, `d_fake_mean`

주의:
- 원본 v4 로그에는 `d_fake_mean`이 없음 -> `null`로 채움
- 원본 v4 로그에는 `s_real` raw가 없고 `Deficit`, `S_ema`만 있음 -> `s_real = Deficit + S_ema`(derived)로 생성

## 3) T 개입 통계 (실험별)

출처: `결과정리본/_analysis_v4/v4_diagnostics_compact.json`

- `sngan_v4_fixed/cifar10`
  - T>1 비율: 0.999974
  - 평균 T: 1.999974
  - 최대 T: 2.0
  - T>1.5 비율: 0.999974
  - 최대 고착 구간(각 seed): step 2~39000

- `sngan_v4_fixed/mnist`
  - T>1 비율: 0.757635
  - 평균 T: 1.723396
  - 최대 T: 2.0
  - T>1.5 비율: 0.724957
  - 최장 고착 구간: seed456, step 2~46800

- `dcgan_v4_fixed/cifar10`
  - T>1 비율: 0.999812
  - 평균 T: 1.892315
  - 최대 T: 2.0
  - T>1.5 비율: 0.967889
  - 고착 세그먼트 수: 9461 (짧은 구간 다수)
  - 최장 고착 구간: seed42, step 19267~21644

- `dcgan_v4_fixed/mnist`
  - T>1 비율: 0.998419
  - 평균 T: 1.943934
  - 최대 T: 2.0
  - T>1.5 비율: 0.976467
  - 고착 세그먼트 수: 5249
  - 최장 고착 구간: seed123, step 20098~46800

## 4) deficit 분포

출처: `결과정리본/_analysis_v4/v4_diagnostics_compact.json`

- `sngan_v4_fixed/cifar10`
  - P50=0.388723, P75=1.048139, P90=2.393911, P99=5.746265
  - tau=0.2 초과 비율: 0.849923

- `sngan_v4_fixed/mnist`
  - P50=0.148357, P75=0.609512, P90=1.749689, P99=3.037659
  - tau=0.2 초과 비율: 0.378547

- `dcgan_v4_fixed/cifar10`
  - P50=0.0, P75=0.0, P90=0.258898, P99=2.713992
  - tau=0.2 초과 비율: 0.115795

- `dcgan_v4_fixed/mnist`
  - P50=0.279565, P75=2.719461, P90=3.158575, P99=3.924048
  - tau=0.2 초과 비율: 0.527956

## 5) V1 vs V4 controller diff

### 5-1. Emergency brake 유무
- V1(단일 코드 기준): 존재
  - `CODE/gan_vfls.py` line 200~201
- V4(RUNPOD trainer): 존재
  - `RUNPOD_SUITE/trainers/train_gan_family.py` line 462

즉, "V1에만 있고 V4에 없다"가 아니라, 현재 저장소의 V4 구현에도 emergency brake는 존재함.

### 5-2. 핵심 로직 차이
- V1 계열 (`CODE/gan_vfls.py`)
  - 기준: fake 분산 기반 `s_norm = s_mean / baseline`
  - 조건: `s_norm < tau`
  - 보조: safe-zone 비대칭 감쇠 + emergency

- V4 계열 (`RUNPOD_SUITE/trainers/train_gan_family.py`)
  - 기준: 결손값 `deficit = max(0, s_real_ema - s_fake_ema)`
  - 조건: `deficit > tau`
  - 동작: 1.3 점프, 0.995 감쇠, emergency 유지

코드 근거:
- deficit 계산: `RUNPOD_SUITE/trainers/train_gan_family.py` line 439
- 점프: line 448
- emergency: line 462
- V1 baseline/safe-zone/emergency: `CODE/gan_vfls.py` line 213, 226, 240, 200

## 6) Emergency brake threshold 및 실제 발동 step 검증

출처:
- `결과정리본/_analysis_v4/v4_emergency_brake_check.json`

### 6-1. 코드상 발동 조건 (threshold)
- 식: `d_loss < d_loss_ema * emergency_ratio`
- `emergency_ratio = 0.3`
- `d_loss_ema_decay = 0.9`

즉, 브레이크 threshold는 "D loss가 EMA의 30% 미만으로 급락"입니다.

### 6-2. 실제 발동 빈도 (요청 4개 실험)
- `sngan_v4_fixed/cifar10`: 100 / 117000 (0.000855)
- `sngan_v4_fixed/mnist`: 242 / 140400 (0.001724)
- `dcgan_v4_fixed/cifar10`: 20493 / 117000 (0.175154)
- `dcgan_v4_fixed/mnist`: 34506 / 140400 (0.245769)

해석:
- SNGAN 계열에서는 브레이크가 "거의 안 켜짐" (0.1% 미만)
- DCGAN 계열에서는 브레이크가 자주 켜짐 (17.5%~24.6%)

### 6-3. 첫 발동 step
- `sngan_v4_fixed/cifar10`: 모든 seed에서 first trigger = step 2
- `sngan_v4_fixed/mnist`: 모든 seed에서 first trigger = step 2
- `dcgan_v4_fixed/cifar10`: first trigger = step 9/11/20 (seed별)
- `dcgan_v4_fixed/mnist`: first trigger = step 16/18/20 (seed별)

즉, "브레이크가 아예 안 켜졌다"는 결론은 사실이 아닙니다. 다만 SNGAN/CIFAR의 T 고착은 브레이크 빈도보다도 deficit 조건 지속(`deficit > tau`)과 감쇠 조건(`deficit < tau*0.5`) 미충족의 영향이 더 큽니다.

## 결론
- fixed/warmup 동일 이슈는 재현되며, 원인은 warmup 분기 변수 미사용 버그로 판단됨.
- 요청한 4개 실험의 step 로그/통계/분포를 파일로 산출 완료.
- V1 vs V4 emergency 유무는 "둘 다 있음"이 현재 코드 기준 사실.
- emergency brake threshold와 실제 발동 step/비율을 수치로 검증 완료.
