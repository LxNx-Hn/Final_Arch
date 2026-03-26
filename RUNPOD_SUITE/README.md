# RUNPOD_SUITE

RunPod 기반 통합 벤치마크 스위트입니다.

## 포함 모델
- 내 모델 3개: `tdan_baseline`, `tdan_fixed`, `tdan_warmup`
- 비교 모델: `dcgan`, `wgan_gp`, `sngan`, `diffusion_gan`, `dyngan`, `improvedteq`

`improvedteq`는 Salimans et al. (2016) 실무 기법 중 **label smoothing** 비교를 목표로 한 구현입니다.

## 포함 데이터셋 (6개)
- MNIST
- Fashion-MNIST
- CIFAR-10
- SVHN
- CelebA
- Tiny-ImageNet (ImageFolder 형태 사전 준비 필요)

## 실행
```bash
cd RUNPOD_SUITE
pip install -r requirements.txt
python scripts/run_suite.py --config configs/suite_config.json
```

## 저비용 초안 실행 (권장)
20 epoch, seed 1개, 데이터셋 3개(MNIST/Fashion-MNIST/CIFAR-10)만 실행합니다.

```bash
cd RUNPOD_SUITE
pip install -r requirements.txt
python scripts/run_suite.py --config configs/suite_config_budget20.json
```

## 결과
실행 완료 후 결과는 다음처럼 유지됩니다.
- 런별 산출물 유지: `outputs/runs/<model>__<dataset>__seed<seed>/rep.png`, `run_log.json`
- 통합 산출물 추가 생성: `outputs/final_montage.png`, `outputs/final_log.json`, `outputs/RESULTS_SUMMARY.md`

즉, 모델+데이터셋별로 시드 3개를 돌리면 각 조합에 대해 3개의 런 결과(이미지 3개, 로그 3개)가 남습니다.
