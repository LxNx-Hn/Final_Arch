# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Communication Style
- 답변,질문은 항상 한국어(한글)로 작성한다.
- 모든 평가와 판단은 코드, 로그, 실험 결과 등 구체적인 근거에 기반한다. 근거 없는 낙관적 전망이나 확신은 피한다.

## Project Overview

GAN 학습 연구 프로젝트로, VFLS(Variance-Feedback Logit Scaling) 안정화 변형 모델들을 벤치마킹한다.
14개 GAN 모델 변형(DCGAN + SNGAN 기본 + VFLS V1/V2legacy/V4)을 CIFAR-10 및 MNIST 데이터셋에서
3개 시드로 학습 = 총 84회 실행. RunPod GPU 클라우드(1 pod, 4 GPU) 환경에서 실행하도록 설계되었다.

## Key Commands

### 의존성 설치
```bash
pip install -r RUNPOD_SUITE/requirements.txt
```

### 단일 학습 실행 (로컬 테스트)
```bash
python RUNPOD_SUITE/trainers/train_gan_family.py \
  --config RUNPOD_SUITE/configs/suite_config_final.json \
  --dataset cifar10 --model sngan --seed 42 --out_dir /tmp/test_run
```

### 전체 벤치마크 - 로컬 (순차 실행)
```bash
bash RUNPOD_SUITE/scripts/run_final.sh RUNPOD_SUITE/configs/suite_config_final.json
```

### 전체 벤치마크 - RunPod (4 GPU, 권장)
```bash
NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```

### 병렬 처리 수준 조정 (RUNPOD_SUITE/ 내부에서 실행)
```bash
SHARD_MAX_PARALLEL=1 NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh  # 메모리 부담 클 때
SHARD_MAX_PARALLEL=3 NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh  # 가벼운 워크로드
```

### 샤드 로그 모니터링 (RUNPOD_SUITE/ 내부에서 실행)
```bash
LOG_DIR=$(ls -dt logs/onepod_* | head -n1)
tail -F "$LOG_DIR"/shard*.log
```

### 결과 수동 집계
```bash
python RUNPOD_SUITE/scripts/aggregate_outputs.py --out_dir RUNPOD_SUITE/outputs/
```

## Architecture

### 파이프라인 단계 (실행 순서)
1. **split_config.py** — `suite_config_final.json`을 N개 샤드 설정 파일로 분할
2. **download_data.sh** — CIFAR-10/MNIST 1회 다운로드 (유효성 검사 + 재시도 로직 포함)
3. **train_gan_family.py** — 핵심 학습기; (dataset × model × seed) 조합마다 프로세스 1개
4. **aggregate_outputs.py** — 모든 `run_log.json` 수집 → `final_log.json`, 몽타주, 요약표 생성

오케스트레이터: `run_shards_onepod.sh` (4-GPU 병렬), `run_final.sh` (단일 GPU 병렬)

### 모델 네이밍 규칙
모델명에 하이퍼파라미터가 인코딩된다: `<base>_<vfls_version>_fixed_<modifiers>`
- 예시: `sngan_r5_fixed_tau0.6`, `dcgan_r4_fixed_tau0.2`, `dcgan_r5`
- 런타임에 `train_gan_family.py`가 파싱하여 VFLSController 설정에 반영

### VFLSController (핵심 기여)
`train_gan_family.py`에 구현된 상태형 컨트롤러:
- 실제(real)/가짜(fake) 로짓 분포를 EMA로 모니터링
- 로짓 결핍(deficit) 계산 → 이산적 스케일업(×1.3), 비대칭 감쇠(×0.995)
- 판별자 붕괴 시 긴급 제동 메커니즘
- 세 가지 변형: V1(기준선), V2legacy(로그 분산), V4(deficit-VFLS, tau=0.2)

### 실행당 출력물
- `run_log.json` — 전체 지표(FID, IS±std, KID, precision, recall, diversity)
- `rep.png` — 대표 생성 이미지 그리드

### 설정 중심 실행 구조
모든 파이프라인은 `configs/suite_config_final.json`에서 시작한다.
`configs/shards/`의 샤드 설정 파일은 `split_config.py`가 자동 생성하므로 직접 편집하지 않는다.

## Known Limitations
- 샤드 분할이 실행 횟수 기준(equal-count)이라 실행 비용이 다른 샤드 간 불균형 발생
- 이미지 해상도 32×32 하드코딩 (64×64는 향후 과제)
- 단일 pod 전용; 멀티 pod 분산 학습 미지원

## Documentation
- `docs/최종_국문_통합논문.md` — 공개용 단일 국문 통합 논문 본문
- `docs/마지막.md` — V5A/V5B 실패 원인 및 표(표1~표6) 근거 문서
- `RUNPOD_SUITE/README.md` — RunPod 운영 매뉴얼 (업로드, 실행, 모니터링, 결과 수거)
- `결과정리본/VFLS_evolution.md` — V0→V5 설계 변천사 및 실패 실험 기록
- `결과정리본/버전별_실험기록_정리.md` — 버전/데이터셋/모델군별 정량 요약
