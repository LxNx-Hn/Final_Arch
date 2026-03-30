---
title: "GAN-VFLS 실험 운영 요약"
date: 2026-03-30
---

# GAN-VFLS 실험 운영 요약

## 1. 문서 목적

- 이 문서는 GAN-VFLS 실험의 실행, 해석, 보고 기준을 간결하게 정리한다.
- 핵심 목표는 생성자 경로 로짓 스케일 제어의 효과를 동일 조건에서 비교하는 것이다.

## 2. 실험 비교 축

1. Baseline: 스케일 제어 비활성.
2. Fixed: 학습 시작부터 VFLS 활성.
3. Warmup: 초기 구간 비활성 후 VFLS 활성.

- 메인 3-arm 비교는 같은 데이터셋, 시드, 학습 예산으로 고정한다.
- 메인 비교는 hard label(1.0/0.0)로 설정해 VFLS 효과를 분리한다.

## 3. 실험 범위

- 데이터셋: MNIST, Fashion-MNIST, CIFAR-10, SVHN, CelebA, Tiny-ImageNet.
- 모델군: DCGAN, SNGAN, WGAN-GP, Diffusion-GAN, DynGAN, Improved 계열.
- 시드: 42, 123, 456.
- 우선 실행 설정: RUNPOD_SUITE/configs/suite_config_priority.json.

## 4. 기록 항목

1. 최종 지표: FID, IS, KID, Pixel Precision/Recall, Diversity L2.
2. 학습 로그: 생성자/판별자 손실, 분산 신호, 스케일 계수 시계열.
3. 샘플 이미지: 에폭별 그리드와 최종 FID 샘플.
4. 실행 메타: 모델명, 시드, 설정 파일, 커밋 정보.

## 5. 기본 실행 명령

```bash
python CODE/gan_vfls.py --epochs 20 --dataset mnist --seed 42
```

```bash
python CODE/gan_vfls.py \
  --epochs 20 \
  --dataset mnist \
  --seed 42 \
  --no_vfls \
  --out_dir CODE/runs_baseline
```

```bash
python RUNPOD_SUITE/scripts/run_suite.py \
  --config RUNPOD_SUITE/configs/suite_config_priority.json
```

## 6. 로그를 남기는 이유

1. 원인 분리: 성능 저하의 원인을 학습 동역학, 평가 경로, 시드 편차로 구분한다.
2. 제어 검증: 분산 신호와 스케일 계수의 반응이 설계와 일치하는지 확인한다.
3. 재현성 확보: 동일 설정 재실행 시 학습 궤적을 비교한다.
4. 보고 정합성: 수식 설명과 코드 동작의 일치를 점검한다.

## 7. 분석 기준

1. 시드별 표를 먼저 작성하고 mean ± std를 함께 보고한다.
2. 분산 신호 급락 구간과 스케일 이벤트를 같은 축에서 확인한다.
3. 손실 안정화 구간과 지표 개선 구간의 시간적 정렬을 점검한다.

## 8. 실패 패턴 체크

1. 분산 신호가 장기간 회복되지 않는다.
2. 스케일 증폭 이벤트가 과도하게 반복된다.
3. 손실은 안정적이나 샘플 다양성이 급감한다.
4. 시드 간 분산이 지나치게 크다.

## 9. 시행착오 타임라인

1. 이상 징후 포착: 특정 조합에서 FID 급등과 샘플 붕괴를 확인했다.
2. 분해 진단: 학습 이슈와 평가 이슈를 분리해 점검했다.
3. 분석 전환: 원격 로그와 출력 번들 기준으로 분석 단위를 정리했다.
4. 정량 재해석: FID, precision/recall, diversity를 함께 해석했다.
5. 정합 점검: 이론적 미분 거동과 구현 동역학의 일치를 재검토했다.
6. 로직 보강: 로그-분산 신호, 신호 clipping, 생성자 경로 보정 손실을 반영했다.
7. 평가 보강: 상대 경로 해석, 캐시 갱신 규칙, 샘플 개수 진단 로그를 고정했다.
8. 문서 동기화: 수식 문서와 운영 문서를 같은 정의와 용어로 정렬했다.

## 10. 보고 원칙

1. 결과는 조건을 명시해 제한된 범위에서 단정한다.
2. 개선 수치와 변동성(mean ± std)을 함께 제시한다.
3. 실패 사례와 성공 사례를 같은 표준으로 병기한다.

## 11. 후속 보강

1. 데이터셋별 파라미터 탐색 자동화를 확장한다.
2. 유의성 검정 파이프라인을 표준화한다.
3. 스케일 이벤트 로그 포맷을 통일한다.
4. 고난도 데이터셋 장기 학습 예산을 확대한다.

## 12. 샘플 정리 명령

실험 로그를 유지하고 FID 샘플만 정리한다.

```bash
find RUNPOD_SUITE -type d -name fid_samples -prune -exec rm -rf {} +
```

```bash
find CODE -type d -name fid_samples -prune -exec rm -rf {} +
```
