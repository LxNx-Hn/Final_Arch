# RUNPOD_SUITE (GAN-VFLS Benchmark, V5 Final)

RunPod GPU 환경에서 GAN 계열 모델의 안정성을 평가하기 위한 VFLS(Variance-Feedback Logit Scaling) 벤치마크 스위트입니다. 현재 문서는 V5 final 실행 기준을 반영합니다.

---

## 1. RunPod 빠른 시작

### 1) 인스턴스 생성
- GPU: RTX 3090 또는 A6000 이상 권장(VRAM 24GB+)
- Template: PyTorch 공식 템플릿
- Disk: Container Disk 10GB, Volume Disk 40GB+

### 2) 코드 업로드(로컬 -> RunPod)
1. 로컬에서 최신 압축 파일을 생성합니다.

```bash
cd /Users/KiKi/Final_Arch
rm -f RUNPOD_SUITE.zip
zip -qr RUNPOD_SUITE.zip RUNPOD_SUITE
```

2. RunPod 웹 콘솔의 Files 탭에서 `/workspace` 경로에 `RUNPOD_SUITE.zip`을 업로드합니다.

3. RunPod 터미널에서 압축을 풉니다.

```bash
cd /workspace
rm -rf RUNPOD_SUITE
unzip -o RUNPOD_SUITE.zip
cd RUNPOD_SUITE
```

### 3) 환경 설정
```bash
cd /workspace/RUNPOD_SUITE
pip install -r requirements.txt
```

### 4) 데이터 다운로드
```bash
bash scripts/download_data.sh --config configs/suite_config_final.json
```

SSL 인증서 이슈가 있는 환경에서는 아래처럼 opt-in fallback을 사용할 수 있습니다.

```bash
ALLOW_INSECURE_SSL_DOWNLOAD=1 bash scripts/download_data.sh --config configs/suite_config_final.json
```

위 명령은 현재 config의 `datasets` 항목에 포함된 데이터만 다운로드합니다.
기본 데이터 경로는 `/workspace/RUNPOD_SUITE/data`입니다.

### 5) 긴 실행은 tmux 권장
```bash
tmux new -s gan_train
# 분리: Ctrl+B, D
# 재접속: tmux attach -t gan_train
```

### 6) 바로 실행(단일 팟 4GPU)

아래 한 줄을 그대로 실행하면 샤드 분할 + GPU 고정 병렬 실행이 시작됩니다.

```bash
cd /workspace/RUNPOD_SUITE
NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```

SSL 인증서 이슈가 있는 환경이면:

```bash
cd /workspace/RUNPOD_SUITE
ALLOW_INSECURE_SSL_DOWNLOAD=1 NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```

### 7) 실시간 진행 모니터링(단일 팟 4GPU)

아래 명령은 전체 GPU 사용률과 샤드 로그 진행 상태를 5초마다 갱신해서 보여줍니다.

```bash
cd /workspace/RUNPOD_SUITE
LOG_DIR=$(ls -dt logs/onepod_* | head -n1)

while true; do
    clear
    echo "time: $(date '+%F %T')"
    echo "log:  $LOG_DIR"
    echo

    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits
    echo

    DONE=$(find . -type f \( -path "./outputs_vfls_final_benchmark_shard*/runs/*/run_log.json" -o -path "./outputs_vfls_final_benchmark/runs/*/run_log.json" \) 2>/dev/null | wc -l | tr -d ' ')
    echo "progress: ${DONE}/84"
    echo

    for f in "$LOG_DIR"/shard*.log; do
        [ -f "$f" ] || continue
        echo "---- $(basename "$f") ----"
        grep -E "Epoch \[|\[launch\]|\[done\]|\[error\]" "$f" | tail -n 3
        echo
    done

    sleep 5
done
```

중지할 때는 `Ctrl+C`를 누르면 됩니다.
멀티팟 실행에서는 팟별 터미널에서 각각 모니터링해야 합니다.

---

## 2. 현재 config 파일 실행법 + 설명

아래 표는 현재 유지하는 단일 실험 프로파일 기준입니다.

| Config 파일 | 목적 | 실행 명령 | 출력 폴더(`outputs_root`) | 예상 run 수 |
|---|---|---|---|---:|
| `suite_config_final.json` | 최종 본실험(DCGAN/SNGAN baseline + SNGAN/DCGAN V1/V2legacy/V4 fixed, CIFAR10/MNIST, 3 seeds) | `bash scripts/run_final.sh configs/suite_config_final.json` | `./outputs_vfls_final_benchmark` | 84 |

run 수 계산은 `datasets x models x seeds` 기준입니다.

---

## 3. 실행 명령 통일(run_final)

권장 기본 실행:

```bash
bash scripts/run_final.sh
```

인증서 이슈 환경에서 학습 시점 다운로드까지 함께 우회하려면:

```bash
ALLOW_INSECURE_SSL_DOWNLOAD=1 bash scripts/run_final.sh
```

직접 config 지정 실행:

```bash
bash scripts/run_final.sh configs/suite_config_final.json
```

`run_final.sh`는 본실행(병렬) -> 집계까지 순차 수행합니다.

---

## 4. 권장 실행 순서

1. 기본 모드로 `run_final.sh` 실행(바로 본실행).
2. 전체 84-run 완료 후 `RESULTS_SUMMARY.md`를 확인합니다.

---

## 5. 핵심 설정 포인트

- `image_size=32`: SNGAN(Miyato-style D) 경로와 해상도를 일치시켜 실행합니다.
- 현재 본 실험 경로는 `32x32`를 기준으로 고정 운영합니다. `64x64`는 Tiny-ImageNet 등 고해상도 실험 단계에서 별도 구성으로 확장합니다.
- 목적함수/옵티마이저: DCGAN은 BCE + Adam(0.5, 0.999), SNGAN은 hinge + Adam(0.0, 0.9)을 사용합니다.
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

### 다운로드(로컬, SSH 없이)
RunPod 웹 콘솔의 Files 탭에서 `/workspace/RUNPOD_SUITE` 경로의 zip 파일을 직접 내려받으면 됩니다.

```bash
ls -lh /workspace/RUNPOD_SUITE/*.zip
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
find /workspace/RUNPOD_SUITE/outputs_vfls_final_benchmark -type d -name fid_samples -prune -exec rm -rf {} +
```

### fid_samples 폴더는 유지하고 내부 파일만 삭제
```bash
find /workspace/RUNPOD_SUITE/outputs_vfls_final_benchmark -type f -path '*/fid_samples/*' -delete
```

### 현재 디렉토리 전체 삭제(주의)
```bash
find . -mindepth 1 -delete
```

---

## 10. 운영 정책 (1팟 4GPU 고정)

현재 운영 정책은 **1팟 4GPU 고정**입니다. 멀티팟 분산 실행 문서는 유지하지 않습니다.

기본 실행:

```bash
cd /workspace/RUNPOD_SUITE
NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```

동작 방식:
- shard01~04를 GPU0~3에 병렬 실행합니다.
- 데이터 다운로드는 시작 시 1회만 수행되고, 샤드 실행 단계에서는 중복 다운로드를 건너뜁니다.
- 모든 샤드 성공 후 shard 출력(`..._shard01~04`)의 run 디렉토리를
  `outputs_vfls_final_benchmark/runs`로 자동 통합하고 shard 출력 폴더는 정리합니다.
- 이후 `outputs_vfls_final_benchmark/manifest_merged_from_shards.json`을 만들고,
  최종 통합 집계를 1회 수행해 `outputs_vfls_final_benchmark/RESULTS_SUMMARY.md`를 생성합니다.

로그는 `logs/onepod_<config>_<timestamp>/`에 저장됩니다.

완료 후 최종 통합 결과 확인:

```bash
cat /workspace/RUNPOD_SUITE/outputs_vfls_final_benchmark/RESULTS_SUMMARY.md
```

FID 샘플 정리 후 한 폴더만 압축/다운로드:

```bash
find /workspace/RUNPOD_SUITE/outputs_vfls_final_benchmark -type d -name fid_samples -prune -exec rm -rf {} +
bash scripts/package_results.sh outputs_vfls_final_benchmark
```

이미 생성된 샤드를 재사용하려면:

```bash
SKIP_SPLIT=1 NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```
