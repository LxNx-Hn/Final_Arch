---
title: "GAN-VFLS 실험 설계 및 운영 노트"
date: 2026-03-30
---

# GAN-VFLS 실험 설계 및 운영 노트

## 1. 목적

이 문서는 GAN-VFLS 실험을 재현 가능하게 운영하기 위한 실무 노트다.  
핵심은 "생성자 경로 로짓 스케일 제어가 학습 안정성에 주는 영향"을 동일 조건에서 비교하는 것이다.

---

## 2. 비교 축

기본 비교군은 아래 3가지로 고정한다.

1. Baseline: 스케일 제어 비활성
2. Fixed: 시작부터 스케일 제어 활성
3. Warmup: 초기 몇 에폭 비활성 후 활성

모든 비교는 같은 데이터셋, 같은 시드 집합, 같은 학습 예산으로 맞춘다.
메인 3-arm 비교에서는 VFLS 효과 분리를 위해 hard label(1.0/0.0)을 사용한다.
label smoothing 결합은 ImprovedTeq 핵심 기법 baseline 또는 별도 ablation으로 분리해 해석한다.

---

## 3. 데이터셋/모델 매트릭스

### 3.1 RunPod 전체 스위트 기준

- 데이터셋: MNIST, Fashion-MNIST, CIFAR-10, SVHN, CelebA, Tiny-ImageNet
- 모델군: DCGAN, SNGAN, WGAN-GP, Diffusion-GAN, DynGAN, Improved 계열
- 시드: 42, 123, 456

3-arm(baseline/fixed/warmup)은 VFLS 호환 베이스(DCGAN, SNGAN, WGAN-GP, Diffusion-GAN)에 적용한다. Improved 계열과 DynGAN은 각각 핵심 기법/아이디어를 반영한 단독 baseline(proxy 포함)으로 유지한다.

코드에서는 탐색 목적의 결합형(`improvedteq_fixed/warmup`, `dyngan_fixed/warmup`) 실행을 지원한다. 해당 결과는 부록/보조 분석으로 분리해 해석한다.

### 3.2 우선 실행 세트

- 설정 파일: `RUNPOD_SUITE/configs/suite_config_priority.json`
- 목적: CIFAR-10에서 DCGAN/SNGAN 코어 결과를 빠르게 확인

---

## 4. 핵심 기록 항목

각 run마다 아래 아티팩트를 보존한다.

1. 최종 지표: FID, IS, KID, Pixel Precision/Recall, Diversity L2
2. 학습 로그: 생성자/판별자 손실, 분산 신호, 스케일 계수 시계열
3. 샘플 이미지: 에폭별 그리드 + 최종 FID 샘플 10,000장
4. 실행 메타: 모델명, 시드, 설정 파일, git 커밋(가능 시)

---

## 5. 기본 실행 커맨드

### 5.1 단일 PoC 실행

```bash
python CODE/gan_ats.py --epochs 20 --dataset mnist --seed 42
```

베이스라인 비교:

```bash
python CODE/gan_ats.py \
  --epochs 20 \
  --dataset mnist \
  --seed 42 \
  --no_ats \
  --out_dir CODE/runs_baseline
```

### 5.2 RunPod 스위트 실행

```bash
python RUNPOD_SUITE/scripts/run_suite.py \
  --config RUNPOD_SUITE/configs/suite_config_priority.json
```

---

## 6. 컨트롤러 파라미터 로그 해석

코드 내부 키는 `vfls_*` 명칭으로 통일한다. 해석은 아래처럼 사용한다.

| 설정 키 | 해석 |
|------|------|
| `vfls_tau` | 정규화 분산 임계값 |
| `vfls_k` | 연속 저분산 스텝 기준 |
| `vfls_cooldown` | 증폭 이벤트 최소 간격 |
| `vfls_scale_down_factor` | 평시 스케일 감소 비율 |
| `vfls_scale_up_factor` | 이벤트 시 스케일 증폭 비율 |
| `vfls_warmup_epochs` | warmup 모드 활성화 시작 시점 |

---

## 7. 분석 루틴

### 7.1 최소 분석

1. 시드별 FID 표 작성
2. 모델별 `mean ± std` 계산
3. Baseline 대비 개선률 계산

### 7.2 로그 기반 분석

1. 분산 신호 급락 구간과 스케일 계수 변화를 함께 플로팅
2. 손실 진동이 줄어드는 구간과 지표 개선 구간의 시간적 정렬 확인
3. warmup이 초기 불안정 구간을 완화하는지 확인

---

## 8. 실패 패턴 체크리스트

아래 항목을 점검하면 재실행 우선순위를 빠르게 정할 수 있다.

1. 분산 신호가 장기간 바닥에서 회복되지 않음
2. 스케일 증폭 이벤트가 과도하게 빈번함
3. 손실은 안정적인데 샘플 다양성이 급감함
4. 시드 간 분산이 지나치게 큼

---

## 9. 보고 문장 템플릿

과장 없이 쓰기 위한 권장 문장:

1. 일부 설정에서 유의미한 개선 경향을 확인했다.
2. 미분 분석과 실험 관찰의 정합성을 확인했다.
3. 데이터셋/시드에 따른 편차를 함께 보고했다.

---

## 10. 재현성 체크리스트

1. 설정 파일과 실제 CLI 인자를 결과와 함께 저장했는가
2. 시드 목록이 실험표와 정확히 일치하는가
3. 평가 스크립트 버전이 고정되어 있는가
4. 샘플 수(`fid_n_samples`)가 실험 간 동일한가
5. 실패 run도 제외하지 않고 별도 표기했는가

---

## 11. 후속 보강 항목

1. 각 데이터셋별 최적 파라미터 범위 탐색 자동화
2. 유의성 검정(예: paired test) 표준 파이프라인 추가
3. 스케일 이벤트 로그를 공통 포맷으로 통일
4. 고난도 데이터셋 장기 학습 예산 확대
