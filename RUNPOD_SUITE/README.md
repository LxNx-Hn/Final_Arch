# RUNPOD_SUITE (GAN-VFLS Benchmark)

RunPod GPU 환경에서 GAN 계열 모델의 안정성을 평가하기 위한 VFLS(Variance-Feedback Logit Scaling) 벤치마크 스위트입니다.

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
bash scripts/download_data.sh ./data --config configs/suite_config_final.json
```

SSL 인증서 이슈가 있는 환경에서는 아래처럼 opt-in fallback을 사용할 수 있습니다.

```bash
ALLOW_INSECURE_SSL_DOWNLOAD=1 bash scripts/download_data.sh ./data --config configs/suite_config_final.json
```

위 명령은 현재 config의 `datasets` 항목에 포함된 데이터만 다운로드합니다.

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

---

## 2. 현재 config 파일 실행법 + 설명

아래 표는 현재 유지하는 단일 실험 프로파일 기준입니다.

| Config 파일 | 목적 | 실행 명령 | 출력 폴더(`outputs_root`) | 예상 run 수 |
|---|---|---|---|---:|
| `suite_config_final.json` | 최종 본실험(DCGAN/SNGAN baseline + SNGAN V1/V2legacy/V4, CIFAR10/MNIST, 3 seeds) | `bash scripts/run_final.sh configs/suite_config_final.json` | `./outputs_vfls_final_benchmark` | 84 |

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

`run_final.sh`는 precheck(FID gate) -> 본실행(병렬) -> 집계까지 순차 수행합니다.

---

## 4. 권장 실행 순서

1. 기본 모드로 `run_final.sh` 실행(precheck 자동 수행).
2. precheck가 통과되면 전체 84-run을 완료하고 `RESULTS_SUMMARY.md`를 확인합니다.
3. 기본값은 precheck 미통과 시 경고 후 계속 진행합니다(`IGNORE_PRECHECK_FAIL=1`). 엄격 중단 모드는 `IGNORE_PRECHECK_FAIL=0`으로 실행합니다.

---

## 5. 핵심 설정 포인트

- `image_size=32`: SNGAN(Miyato-style D) 경로와 해상도를 일치시켜 실행합니다.
- 현재 본 실험 경로는 `32x32`를 기준으로 고정 운영합니다. `64x64`는 Tiny-ImageNet 등 고해상도 실험 단계에서 별도 구성으로 확장합니다.
- 목적함수/옵티마이저: DCGAN은 BCE + Adam(0.5, 0.999), SNGAN은 hinge + Adam(0.0, 0.9)을 사용합니다.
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

---

## 10. 멀티팟 병렬 실행 (RunPod 여러 Pod)

팟 여러 개에 분산할 때는 `suite_config_final.json`을 샤드로 나눠서 각 팟이 서로 다른 config를 실행하면 됩니다.

### 1) 샤드 config 생성

예시(4개 팟):

```bash
cd /workspace/RUNPOD_SUITE
python scripts/split_config.py \
    --config configs/suite_config_final.json \
    --num-shards 4 \
    --split-key models
```

생성 파일:
- `configs/shards/suite_config_final_shard01.json`
- `configs/shards/suite_config_final_shard02.json`
- `configs/shards/suite_config_final_shard03.json`
- `configs/shards/suite_config_final_shard04.json`

각 샤드는 `outputs_root`를 자동으로 `..._shardXX`로 분리하므로 출력 충돌이 나지 않습니다.

### 2) 팟별 실행

- Pod1 (precheck 포함):

```bash
bash scripts/run_final.sh configs/shards/suite_config_final_shard01.json
```

- Pod2~PodN (precheck 생략 권장):

```bash
PRECHECK_SNGAN_CIFAR=0 bash scripts/run_final.sh configs/shards/suite_config_final_shard02.json
PRECHECK_SNGAN_CIFAR=0 bash scripts/run_final.sh configs/shards/suite_config_final_shard03.json
PRECHECK_SNGAN_CIFAR=0 bash scripts/run_final.sh configs/shards/suite_config_final_shard04.json
```

### 3) 결과 회수

각 팟에서 아래처럼 샤드 출력 폴더를 개별 압축 후 회수합니다.

```bash
bash scripts/package_results.sh outputs_vfls_final_benchmark_shard01
bash scripts/package_results.sh outputs_vfls_final_benchmark_shard02
bash scripts/package_results.sh outputs_vfls_final_benchmark_shard03
bash scripts/package_results.sh outputs_vfls_final_benchmark_shard04
```

### 4) 단일 팟 4GPU 분할 실행

한 팟에 GPU 4개가 붙어 있으면, 샤드별로 GPU를 고정해서 동시에 실행할 수 있습니다.

```bash
cd /workspace/RUNPOD_SUITE
NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```

동작 방식:
- shard01 -> GPU0 (precheck 포함)
- shard02 -> GPU1 (precheck 생략)
- shard03 -> GPU2 (precheck 생략)
- shard04 -> GPU3 (precheck 생략)
- 데이터 다운로드는 시작 시 1회만 수행되고, 샤드 실행 단계에서는 중복 다운로드를 건너뜁니다.

로그는 `logs/onepod_<config>_<timestamp>/`에 저장됩니다.

이미 생성된 샤드를 재사용하려면:

```bash
SKIP_SPLIT=1 NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```
