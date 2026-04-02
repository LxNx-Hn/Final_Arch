# RUNPOD_SUITE (GAN-VFLS Benchmark)

RunPod GPU 환경에서 GAN 계열 모델의 안정성을 평가하기 위한 VFLS(Variance-Feedback Logit Scaling) 벤치마크 스위트입니다.

---

## 1. RunPod 빠른 시작

### 1) 인스턴스 생성
- GPU: RTX 3090 또는 A6000 이상 권장(VRAM 24GB+)
- Template: PyTorch 공식 템플릿
- Disk: Container Disk 10GB, Volume Disk 40GB+

### 2) 코드 업로드(로컬 -> RunPod)
```bash
# zip 전송 예시
scp -P <PORT> RUNPOD_SUITE_20260402.zip root@<IP_ADDRESS>:/workspace/

# 폴더 직접 동기화 예시
rsync -avz -e 'ssh -p <PORT>' ./RUNPOD_SUITE root@<IP_ADDRESS>:/workspace/
```

### 3) 환경 설정
```bash
cd /workspace/RUNPOD_SUITE
pip install -r requirements.txt
```

### 4) 데이터 다운로드
```bash
bash scripts/download_data.sh ./data
```

### 5) 긴 실행은 tmux 권장
```bash
tmux new -s gan_train
# 분리: Ctrl+B, D
# 재접속: tmux attach -t gan_train
```

---

## 2. 현재 config 파일 실행법 + 설명

아래 표는 현재 `configs/`에 실제 존재하는 파일 기준입니다.

| Config 파일 | 목적 | 실행 명령 | 출력 폴더(`outputs_root`) | 예상 run 수 |
|---|---|---|---|---:|
| `suite_config_v4_calib.json` | (옵션) V4 캘리브레이션 스모크 테스트(짧게) | `python scripts/run_suite.py --config configs/suite_config_v4_calib.json` | `./outputs_v4_calib` | 4 |
| `suite_config_v4.json` | (옵션) V4 단독 비교 실험(DCGAN/SNGAN, fixed-only) | `python scripts/run_suite.py --config configs/suite_config_v4.json` | `./outputs_v4` | 12 |
| `suite_config_v2_v4.json` | (옵션) 현재 V2 vs V4 비교 실험(fixed-only) | `python scripts/run_suite.py --config configs/suite_config_v2_v4.json` | `./outputs_v2_v4` | 18 |
| `suite_config_taugrid_v2legacy_v4_screen.json` | tau-grid 1차 스크리닝(40 epoch, seed=42, early stop, fixed-only) | `python scripts/run_suite.py --config configs/suite_config_taugrid_v2legacy_v4_screen.json` | `./outputs_taugrid_v2legacy_v4_screen` | 32 |
| `suite_config_taugrid_v2legacy_v4_full.json` | tau-grid 최종 검증(100 epoch, 3 seeds, early stop, fixed-only) | `python scripts/run_suite.py --config configs/suite_config_taugrid_v2legacy_v4_full.json` | `./outputs_taugrid_v2legacy_v4_full` | 96 |
| `suite_config_sngan_v2_v4_taugrid_final36.json` | 최종 비교 실험(SNGAN v2/v4, tau=0.2/0.5/1.0, fixed-only) | `python scripts/run_suite.py --config configs/suite_config_sngan_v2_v4_taugrid_final36.json` | `./outputs_sngan_v2_v4_taugrid_final36` | 36 |
| `suite_config_baseline_full.json` | (옵션/레거시) baseline full 범위 실험 | `python scripts/run_suite.py --config configs/suite_config_baseline_full.json` | `./outputs_baseline_full` | 108 |
| `suite_config_appendix.json` | (옵션/레거시) appendix 조합 실험(fixed-only) | `python scripts/run_suite.py --config configs/suite_config_appendix.json` | `./outputs_appendix` | 12 |

run 수 계산은 `datasets x models x seeds` 기준입니다.

---

## 3. 실행 명령 통일(run_suite)

헷갈림 방지를 위해 실행은 아래 2개 명령으로 통일합니다.

```bash
python scripts/run_suite.py --config configs/suite_config_taugrid_v2legacy_v4_screen.json
python scripts/run_suite.py --config configs/suite_config_taugrid_v2legacy_v4_full.json
python scripts/run_suite.py --config configs/suite_config_sngan_v2_v4_taugrid_final36.json
```

`runpod_start.sh`는 보조 스크립트로만 남겨두고, 메인 실행 경로는 위 `run_suite.py --config`입니다.

---

## 4. 권장 실행 순서

1. 조합 필터링: `suite_config_taugrid_v2legacy_v4_screen.json`
2. 최종 확정: `suite_config_taugrid_v2legacy_v4_full.json`

운영 비용을 줄이려면 screen 결과로 실패 조합을 먼저 제거한 뒤 full을 돌리는 흐름이 유리합니다.

---

## 5. 핵심 설정 포인트

- `early_stop`(tau-grid config): 붕괴 패턴 감지 시 epoch 중간 종료
- `fid_n_samples`: screen(3000), full(10000)처럼 단계별 샘플 수를 다르게 운용
- `artifact_policy.prune_run_dirs`: 현재는 false 권장(개별 run 로그 보존)

---

## 6. 출력 구조

```text
outputs_xxx/
├── manifest.json
├── final_log.json
├── final_montage.png
├── RESULTS_SUMMARY.md
└── runs/
    └── <model>__<dataset>__seed<N>/
```

---

## 7. 결과 회수/압축

### 압축(전체)
```bash
bash scripts/package_results.sh outputs_taugrid_v2legacy_v4_full
```

### 압축(경량: fid_samples 제외)
```bash
bash scripts/package_results.sh outputs_taugrid_v2legacy_v4_full --light
```

### 다운로드(로컬)
```bash
scp -P <PORT> root@<IP_ADDRESS>:/workspace/RUNPOD_SUITE/<ARCHIVE_NAME>.zip ./
```

---

## 8. 의존성

- Python 3.8+
- PyTorch
- torchvision
- Pillow
- numpy
- torch-fidelity
- scipy

---

## 9. 정리 명령 참고

### FID 샘플만 삭제(로그/결과 요약은 유지)
```bash
find /workspace/RUNPOD_SUITE -type d -name fid_samples -prune -exec rm -rf {} +
```

### fid_samples 폴더는 유지하고 내부 파일만 삭제
```bash
find /workspace/RUNPOD_SUITE -type f -path '*/fid_samples/*' -delete
```

### 현재 디렉토리 전체 삭제(주의)
```bash
find . -mindepth 1 -delete
```
