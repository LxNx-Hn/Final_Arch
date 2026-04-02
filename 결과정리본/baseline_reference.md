# Baseline 참조 지표 (CIFAR-10, 100 epochs, 3시드 평균)

## 이전 실험에서의 Baseline (VFLS 없음)

| Model | FID↓ | IS↑ | KID↓ | pxPrec↑ | pxRec↑ | Diversity |
|---|---:|---:|---:|---:|---:|---:|
| dcgan | 122.21 | 4.27 | 0.1112 | 0.2743 | 0.0753 | 3739.58 |
| sngan | 44.20 | 5.75 | 0.0282 | 0.2580 | 0.1567 | 4107.23 |

## 이전 VFLS 결과 (비교용)

| Model | FID↓ | IS↑ | KID↓ | 비고 |
|---|---:|---:|---:|---|
| sngan_fixed (V1) | 40.41 | 5.93 | 0.0247 | ✅ baseline 대비 개선 |
| dcgan_fixedv2 (V2) | 69.78 | 5.38 | 0.0564 | ✅ 대폭 개선 |
| tdan_fixed (V1) | 151.26 | 4.08 | 0.1354 | ❌ 악화 |
