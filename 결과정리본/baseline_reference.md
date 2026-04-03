# Baseline 참조 지표

## V5 Final84 기준 Baseline (32x32, 100 epochs, 3시드 평균)

| Dataset | Model | FID↓ | IS↑ | KID↓ |
|---|---|---:|---:|---:|
| cifar10 | dcgan | 32.15 | 6.82 | 0.0204 |
| cifar10 | sngan | 26.90 | 7.26 | 0.0167 |
| mnist | dcgan | 40.31 | 2.01 | 0.0517 |
| mnist | sngan | 13.66 | 2.01 | 0.0117 |

## V5 기준 VFLS 최적값 (비교용)

| Dataset | Model Family | Best VFLS Model | FID↓ | IS↑ | KID↓ | Baseline 대비 |
|---|---|---|---:|---:|---:|---|
| cifar10 | sngan | sngan_r5_fixed_tau1.0 | 25.97 | 7.36 | 0.0162 | 개선 |
| mnist | sngan | sngan_r5_fixed_tau0.6/0.8/1.0 (동률) | 12.89 | 2.00 | 0.0107 | 개선 |
| cifar10 | dcgan | dcgan (baseline) | 32.15 | 6.82 | 0.0204 | 동급 |
| mnist | dcgan | dcgan (baseline) | 40.31 | 2.01 | 0.0517 | VFLS 변형 열세 |

## Legacy 기준선 (64x64 계열, 참고용)

아래 표는 과거 로그 패키지 기준 참조치이며, 현재 V5 본문 비교표에는 사용하지 않는다.

| Model | FID↓ | IS↑ | KID↓ | pxPrec↑ | pxRec↑ | Diversity |
|---|---:|---:|---:|---:|---:|---:|
| dcgan | 122.21 | 4.27 | 0.1112 | 0.2743 | 0.0753 | 3739.58 |
| sngan | 44.20 | 5.75 | 0.0282 | 0.2580 | 0.1567 | 4107.23 |

| Model | FID↓ | IS↑ | KID↓ | 비고 |
|---|---:|---:|---:|---|
| sngan_fixed (V1) | 40.41 | 5.93 | 0.0247 | baseline 대비 개선 |
| dcgan_fixedv2 (V2) | 69.78 | 5.38 | 0.0564 | baseline 대비 개선 |
| tdan_fixed (V1) | 151.26 | 4.08 | 0.1354 | 악화 |


