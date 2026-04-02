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

아래 표는 현재 유지하는 단일 실험 프로파일 기준입니다.

| Config 파일 | 목적 | 실행 명령 | 출력 폴더(`outputs_root`) | 예상 run 수 |
|---|---|---|---|---:|
| `suite_config_final.json` | 최종 본실험(DCGAN/SNGAN baseline + SNGAN V1/V2legacy/V4, CIFAR10/CelebA, 3 seeds) | `bash scripts/run_final.sh configs/suite_config_final.json` | `./outputs_vfls_final_benchmark` | 84 |

run 수 계산은 `datasets x models x seeds` 기준입니다.

---

## 3. 실행 명령 통일(run_final)

권장 기본 실행:

```bash
bash scripts/run_final.sh
```

직접 config 지정 실행:

```bash
bash scripts/run_final.sh configs/suite_config_final.json
```

`run_final.sh`는 precheck(FID gate) -> 본실행(병렬) -> 집계까지 순차 수행합니다.

---

## 4. 권장 실행 순서

1. 기본 모드로 `run_final.sh` 실행(precheck 자동 수행).
2. precheck가 통과되면 전체 84-run을 완료하고 `RESULTS_SUMMARY.md`를 확인합니다.
3. precheck 결과와 무관하게 강제 실행이 필요하면 `IGNORE_PRECHECK_FAIL=1` 환경변수를 사용합니다.

---

## 5. 핵심 설정 포인트

- `image_size=32`: SNGAN(Miyato-style D) 경로와 해상도를 일치시켜 실행합니다.
- `precheck` gate: `run_final.sh`에서 CIFAR10/SNGAN/seed42의 FID 범위를 먼저 점검합니다.
- `artifact_policy.prune_run_dirs`: false 권장(개별 run 로그 보존)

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
bash scripts/package_results.sh outputs_vfls_final_benchmark
```

### 압축(경량: fid_samples 제외)
```bash
bash scripts/package_results.sh outputs_vfls_final_benchmark --light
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
