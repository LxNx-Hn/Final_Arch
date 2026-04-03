# V5 Final 인수인계 README

작성일: 2026-04-03
대상: 다음 채팅 세션(모델 무관)에서 현재 세션 맥락을 손실 없이 이어서 작업하기 위한 인수인계 문서

---

## 1) 한 줄 요약

V5 final 84-run 수집·분석 완료 후, V5A(이중 EMA delta 기반)·V5B(ratio 기반) 컨트롤러를 구현하고 48-run 벤치마크 설정(suite_config_v5.json)을 완성한 상태이다. 다음 단계는 RunPod에서 48-run 실행 및 결과 분석이다.

### 1-1) V5 로그 감사 요약 (간략)

- 실행 완결성: run 84개 기준 로그/산출물 매칭이 84/84로 확인됨.
- 로그 구성: `logs.zip`은 run 로그 84개와 운영 로그 7개(shard/aggregate)를 함께 포함함.
- 파라미터 추적성: 핵심 설정 22개 중 run 단위 파일에서 직접 확인 가능한 항목은 `epochs` 1개.
- 즉시 개선 우선순위: run_log 설정 스냅샷 저장(P0), run/운영 로그 패키지 분리(P0), 집계 로그에 config hash 유지(P1).

---

## 2) 현재 상태 스냅샷

### V5 Final (완료)
- 기준 실행 프로파일: RUNPOD_SUITE/configs/suite_config_final.json
- 실행 방식(권장): 1팟 4GPU
- 회수 방식(권장): outputs_vfls_final_benchmark 단일 폴더
- 분석 산출물: 결과정리본/V5로그/V5_로그전체_심층분석.md
- 저장소 정리 상태:
  - RUNPOD_SUITE/configs/shards = final shard 4개만 유지 (suite_config_final.json 기준)
  - RUNPOD_SUITE/logs = 비어 있음
  - RUNPOD_SUITE/outputs = 비어 있음

### V5A/V5B 실험 (구현 완료, 실행 대기)
- 구현 파일: RUNPOD_SUITE/trainers/train_gan_family.py (VFLSV5AController, VFLSV5BController 추가)
- 실험 config: RUNPOD_SUITE/configs/suite_config_v5.json
- 실험 매트릭스: 8모델 × 2데이터셋 × 3시드 = 48 run
- 압축 파일: RUNPOD_SUITE.zip 재생성 필요 (변경사항 반영 전)
- 상태: RunPod 실행 대기 중

---

## 3) 폴더 구조와 역할

### 최상위

- RUNPOD_SUITE/
  - RunPod 실행/집계 파이프라인 본체
- docs/
  - 원고/설명/가이드 문서
- 결과정리본/
  - 과거 버전 로그 패키지 및 버전별 정리 문서
- RUNPOD_SUITE.zip
  - RunPod 업로드용 배포 아카이브

### RUNPOD_SUITE 내부

- configs/suite_config_final.json
  - V5 final 단일 기준 config
- configs/shards/suite_config_final_shard01~04.json
  - 4-way 샤드 config
- scripts/
  - 실행/분할/다운로드/집계/패키징 스크립트
- trainers/train_gan_family.py
  - 단일 run 학습/평가 엔진
- README.md
  - RunPod 운영 매뉴얼(최신)

### 결과정리본 내부(버전 히스토리 핵심)

- 결과정리본/VFLS_evolution.md
  - V0~V5 설계 변화, 실패 원인, 정책 전환 기록
- 결과정리본/버전별_실험기록_정리.md
  - 버전/데이터셋/모델군 기준 FID/IS/KID 정리표
- 결과정리본/baseline_reference.md
  - baseline 및 주요 비교 수치 요약
- 결과정리본/*.zip
  - 과거 실험 산출물 패키지(분석 재현용)

---

## 4) 버전 용어 사전 (반드시 이 정의 사용)

- V0 (TDAN/GAN-ATS): 절대분산 + 자기참조 EMA 기반 초기 제어
- V1 (VFLS): baseline anchor, 비대칭 감쇠, emergency brake 도입
- V2: log1p 분산 신호 기반 개선
- V3 (RS-VFLS): ratio + sigmoid + auto-tuning(실패 케이스 포함)
- V3.1 (Direction C): 고정 tau + ratio clipping
- V4 (Deficit-VFLS): real-fake 결손값 기반 제어, tau=0.2
- V5 (Final84): 아키텍처 정합화 + 84-run 통합 운영 체계
  - SNGAN 판별기 정합화(Miyato 32x32)
  - V1/V2legacy/V4 동시 비교
  - 1팟 4GPU 샤딩 및 최종 통합 집계
- V5A (delta-VFLS): 이중 EMA(fast=0.95, slow=0.99) 차이(delta)로 s_fake 하락 추세 감지
  - V4의 "D 자연 학습 vs 모드 붕괴 구분 불가" 문제를 delta 신호로 우회
  - tau 범위: 0.005 / 0.010 / 0.020
- V5B (ratio-VFLS): s_fake_ema / s_real_ema 비율로 G 상대 다양성 감지
  - V3의 sigmoid 포화 문제를 logit 분산 공간으로 회피
  - MNIST 안정 ratio: ~0.44~0.51 / CIFAR 안정 ratio: ~0.63
  - tau 범위: 0.35 / 0.40 (MNIST용) + 0.50 / 0.55 / 0.60 (CIFAR용)

주의: 문서/대화에서 "final", "V5/final", "Final84"는 V5(84-run) 맥락으로만 사용됨.
V5A/V5B는 별도 실험 단계로 구분한다.

---

## 5) 이번 세션 시행착오와 해결 내역 (중요)

1. 샤딩 실행 실패(초기)
- 원인: 다운로드 중복/동시 실행, 경로 해석 혼선
- 조치:
  - download_data.sh를 config 스코프 다운로드로 정리
  - 샤드 실행에서는 다운로드 skip

2. CIFAR-10 손상 오류
- 증상: pickle data was truncated
- 조치:
  - download_data.sh에 검증/재시도/손상 아티팩트 정리 로직 추가

3. data_root 경로 불일치
- 증상: base config는 ./data인데 stale shard json이 ../data
- 조치:
  - split_config 재실행으로 shard 재생성
  - 현재 shard 4개 모두 data_root=./data

4. precheck 게이트 비용/복잡도 문제
- 증상: 사용자 비용 부담 증가, 운영 복잡성 증가
- 조치:
  - run_final.sh / run_shards_onepod.sh에서 precheck 흐름 제거
  - README도 precheck 기반 설명 제거

5. one-pod 결과 회수 복잡성
- 요구: FID 샘플 정리 후 "한 폴더 다운로드"
- 조치:
  - run_shards_onepod.sh 완료 단계에서 shard outputs를 base outputs로 통합
  - manifest_merged_from_shards.json 생성 후 단일 aggregate 수행

6. 런타임 호환성 이슈
- 증상 A: python 명령 부재 환경
- 조치: python3 우선, python fallback 자동 감지
- 증상 B: macOS bash3에서 mapfile 미지원
- 조치: run_final.sh에서 mapfile 제거(TSV 파일 기반으로 대체)
- 증상 C: set -u + 빈 배열 참조
- 조치: 빈 PID 배열 안전 루프로 수정

7. 문서 혼선
- 증상: 멀티팟 회수 안내가 1팟처럼 보임
- 조치:
  - RUNPOD_SUITE/README.md에 "멀티팟 전용" 명시
  - 1팟 4GPU는 단일 폴더 회수로 분리 표기

8. 샤드 부하 불균형(운영 관찰)
- 증상: 4번 GPU(shard04) 조기 종료 후 나머지 shard만 장시간 실행
- 원인: split_config.py가 models/datasets 축을 순차 등분(개수 기준)하여 run별 소요시간 편차를 흡수하지 못함
- 후속 정책:
  - 다음 병렬 실행부터 분할 기준을 "크기 기반 균등 분할"로 적용
  - 모델별 예상 실행시간 가중치를 사용해 shard별 총량(est_cost)을 균등화
  - shard 생성 직후 shard별 est_cost 합계를 로그로 출력해 사전 점검

---

## 6) 현재 파이프라인 동작 설명 (As-Is)

### 권장 실행

1) 데이터 준비
- bash scripts/download_data.sh --config configs/suite_config_final.json

2) 1팟 4GPU 실행
- NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
- SHARD_MAX_PARALLEL 기본값은 2로 운영
- 작업이 무거워질 때(고해상도/큰 배치/메모리 압박)는 SHARD_MAX_PARALLEL=1로 조정 권장

3) 1팟 가변 GPU 운영 체크(필수)
- GPU 개수 변경 시 `NUM_SHARDS`와 `GPU_IDS`를 같은 기준으로 함께 수정(예: 2GPU 사용 시 `NUM_SHARDS=2 GPU_IDS=0,1`)
- `NUM_SHARDS` 변경 시 shard를 다시 생성해야 하므로 `SKIP_SPLIT=0` 기본 유지(재사용 시에는 shard 파일 개수/번호를 직접 확인)
- 병렬도는 `SHARD_MAX_PARALLEL`로 제어(기본 2, 메모리 압박 시 1, 여유 시 3으로 단계 조정)

### 내부 동작

 - split_config.py로 4 shard 생성(현재: 순차 등분, 개수 기준)
 - 다음 운영 정책: 크기 기반 균등 분할로 shard별 총 est_cost 균등화
- base config 기준 데이터 1회 다운로드
- shard01~04를 GPU0~3에 병렬 실행
- 각 shard 완료 후 manifest를 합쳐 merged manifest 생성
- shard run 디렉토리를 outputs_vfls_final_benchmark/runs로 통합
- aggregate_outputs.py를 한 번 실행해 최종 요약 생성

### 최종 확인 대상

- outputs_vfls_final_benchmark/RESULTS_SUMMARY.md
- outputs_vfls_final_benchmark/final_log.json
- outputs_vfls_final_benchmark/manifest_merged_from_shards.json

### 경량 회수

- fid_samples 삭제 후 package_results.sh 사용

---

## 7) 핵심 파일 인벤토리 (무엇을 보는 파일인가)

### 실행/집계 계층

- RUNPOD_SUITE/scripts/run_shards_onepod.sh
  - 1팟 4GPU 샤딩 오케스트레이션, shard 결과 통합, 최종 집계
- RUNPOD_SUITE/scripts/run_final.sh
  - 단일 config 기준 병렬 학습 + manifest 생성 + 집계
- RUNPOD_SUITE/scripts/download_data.sh
  - config 기반 데이터셋 선택 다운로드 + 검증/재시도
- RUNPOD_SUITE/scripts/split_config.py
  - base config를 shard config로 분할
- RUNPOD_SUITE/scripts/aggregate_outputs.py
  - run_log를 모아 final_log/final_montage/RESULTS_SUMMARY 생성
- RUNPOD_SUITE/scripts/package_results.sh
  - 결과 폴더 압축(경량 모드 지원)

### 학습 엔진

- RUNPOD_SUITE/trainers/train_gan_family.py
  - 모델명 파싱(v1/v2legacy/v4/v5a/v5b), 학습/로그/지표 산출 핵심
  - VFLSV5AController: 이중 EMA(fast/slow) delta 신호 (line ~786)
  - VFLSV5BController: s_fake/s_real ratio 신호 (line ~875)

### 설정/문서

- RUNPOD_SUITE/configs/suite_config_final.json
  - V5 final(84-run) 실험 매트릭스 단일 소스
- RUNPOD_SUITE/configs/suite_config_v5.json
  - V5A/V5B 48-run 실험 config (신규)
- RUNPOD_SUITE/README.md
  - RunPod 운영 문서(최신)
- 결과정리본/VFLS_evolution.md
  - 버전 연혁 + 시행착오 사유
- 결과정리본/버전별_실험기록_정리.md
  - 수치 정리표
- 결과정리본/baseline_reference.md
  - baseline 참조표
- docs/Final.md
  - 본문 원고(결과 반영 전 상태 항목 포함)

---

## 8) 파일 생성/변경 시점 (git 기준)

형식: 경로 | 최초 커밋일/해시 | 최신 커밋일/해시

- README.md | 2026-03-04 / 7911522 | 2026-04-02 / 841b01d
- RUNPOD_SUITE/README.md | 2026-03-26 / 81e7a5d | 2026-04-02 / b91154f
- RUNPOD_SUITE/configs/suite_config_final.json | 2026-04-02 / 0342523 | 2026-04-02 / 1ddb46a
- RUNPOD_SUITE/scripts/run_final.sh | 2026-04-02 / 0e46f5e | 2026-04-02 / b91154f
- RUNPOD_SUITE/scripts/run_shards_onepod.sh | 2026-04-02 / 1ddb46a | 2026-04-02 / b91154f
- RUNPOD_SUITE/scripts/download_data.sh | 2026-03-31 / ee4f6a3 | 2026-04-02 / b91154f
- RUNPOD_SUITE/scripts/split_config.py | 2026-04-02 / 1ddb46a | 2026-04-02 / 1ddb46a
- RUNPOD_SUITE/scripts/aggregate_outputs.py | 2026-03-26 / 81e7a5d | 2026-04-02 / 3f70f98
- RUNPOD_SUITE/scripts/package_results.sh | 2026-04-02 / 0342523 | 2026-04-02 / 0e46f5e
- RUNPOD_SUITE/trainers/train_gan_family.py | 2026-03-26 / 81e7a5d | 2026-04-02 / 1ddb46a
- docs/Final.md | 2026-03-29 / 1bfac75 | 2026-04-02 / 1ddb46a
- 결과정리본/VFLS_evolution.md | 2026-03-31 / f447526 | 2026-04-02 / 0e46f5e
- 결과정리본/버전별_실험기록_정리.md | 2026-04-02 / 0790f23 | 2026-04-02 / 0e46f5e
- 결과정리본/baseline_reference.md | 2026-03-31 / f447526 | 2026-04-02 / 841b01d

---

## 9) 메모리/가드레일 요약

### 저장된 레포 메모(핵심)

- /memories/repo/paper_writing_guardrails.md
  - 열역학적 등가 주장 금지, gradient 기반 정당화 유지
  - multi-seed mean±std 우선 보고
  - label smoothing은 main claim과 분리
  - RunPod 문서/출력 경로 일치 유지
  - 다운로드 SSL fallback은 opt-in
  - 샤드 실행 시 데이터 1회 다운로드 정책

- /memories/repo/runpod_suite_execution_notes.md
  - base data_root 변경 후 split_config 재실행 필수
  - stale shard의 ../data는 suite 밖 경로로 벗어날 수 있음
  - 배포 전 shard data_root=./data 확인 권장

### 사용자 작성 선호(지속)

- 논문 문체는 중립적/정책형 진술 선호
- 구현 식별자(모델 id 문자열)의 본문 노출 최소화 선호

---

## 10) 다음 세션에서 할 일 (우선순위)

1. **[즉시] V5A/V5B 48-run 실행** (suite_config_v5.json 기준)
  - RUNPOD_SUITE.zip 재생성 후 RunPod 업로드
  - 실행: `NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_v5.json`
  - 결과 회수: `outputs_vfls_v5_benchmark` 단일 폴더 (run_shards_onepod.sh의 out_dir 자동 생성)
2. **[실행 후] V5A/V5B 결과 분석**
  - V5B tau별 트리거 빈도 확인 (MNIST: 0.35/0.40, CIFAR: 0.50/0.55/0.60)
  - V5A delta 신호 실효성 검증: 안정 구간에서 오개입 여부
  - 베이스라인(sngan FID: CIFAR 26.90, MNIST 13.66) 대비 비교
3. split_config.py 분할 전략 개선 (크기 기반 균등 분할)
4. 집계 포맷 확장 (t_mean, t_gt1_ratio, brake_trigger_count 요약 컬럼)
5. 문서 유지보수
  - 결과정리본/버전별_실험기록_정리.md, VFLS_evolution.md를 V5A/V5B 결과로 갱신
  - docs/Final.md는 사용자 확정 전까지 보류
6. 비교 프레임 확장 (baseline vs VFLS vs label smoothing 3축)

---

## 11) 다음 세션에서 바로 쓰는 체크 명령

- 실행
  - 섹션 6의 "권장 실행" 명령 사용 (중복 기재 생략)
- 진행 모니터링
  - RUNPOD_SUITE/README.md의 "실시간 진행 모니터링(단일 팟 4GPU)" 단축 명령 사용
- 완료 확인
  - cat outputs_vfls_final_benchmark/RESULTS_SUMMARY.md
- 경량 회수
  - find outputs_vfls_final_benchmark -type d -name fid_samples -prune -exec rm -rf {} +
  - bash scripts/package_results.sh outputs_vfls_final_benchmark

---

## 12) 결정 완료 사항 (사용자 확정)

1. docs/Final.md는 논문 톤으로 유지하며, 시행착오 결과 없이 최종 결과만 반영한다.
2. docs/Final.md 동기화는 사용자 최종 선택 이후에 진행한다.
3. V5 결과는 결과정리본/V5로그/V5_로그전체_심층분석.md에 우선 정리하고, 이후 label smoothing 비교 실험까지 확장한다.
4. 최종 본문 비교 프레임은 baseline vs VFLS vs label smoothing 중심으로 구성한다.
5. 운영 문서는 1팟 4GPU 경로만 유지한다(멀티팟 문서 미유지).
6. 인수인계 문서 파일명은 `HANDOVER_README_V5.md`를 유지한다.
7. 결과 서술은 해석 우선으로 작성한다.
8. 비용/시간 추정 표는 추가하지 않는다.
9. legacy 단일 시드 수치는 참고(부록)용으로만 유지하고, 본문/핵심 비교에서는 제외한다.

---

## 13) 새 세션 추천 진입 순서

1. RUNPOD_SUITE/README.md
2. RUNPOD_SUITE/configs/suite_config_final.json
3. RUNPOD_SUITE/scripts/run_shards_onepod.sh
4. RUNPOD_SUITE/scripts/run_final.sh
5. 결과정리본/VFLS_evolution.md
6. 결과정리본/버전별_실험기록_정리.md
7. 결과정리본/V5로그/V5_로그전체_심층분석.md
8. docs/parameter_tuning_guide.md

이 순서로 읽으면 이번 세션을 거의 그대로 이어받아 작업할 수 있다.
