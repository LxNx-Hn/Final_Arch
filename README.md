# GAN-VFLS (V5 Final)

본 저장소는 Deficit-VFLS 기반 GAN 학습 안정화 연구의 최종 실행 체계를 포함합니다.
현재 운영 기준은 V5 final 프로파일이며, RunPod 1팟 4GPU 샤딩 실행을 기본 경로로 사용합니다.

---

## 프로젝트 구조

- `RUNPOD_SUITE/`: V5 final 벤치마크 실행 스위트 (권장 실행 경로)
- `docs/`: 원고/설명 문서
- `CODE/`: 초기 로컬 PoC 코드(보조)
- 루트: 배포용 압축(`RUNPOD_SUITE.zip`)과 프로젝트 메타 파일

---

## V5 Final 실행 기준

- 기본 config: `RUNPOD_SUITE/configs/suite_config_final.json`
- 데이터셋: CIFAR10, MNIST
- 모델군: DCGAN/SNGAN baseline + V1/V2legacy/V4 fixed variants
- 시드: 42, 123, 456
- 입력 해상도: 32x32
- FID 샘플 수: 10,000

---

## RunPod 실행 진입점

실행/다운로드/결과 회수는 아래 문서를 기준으로 진행합니다.

- `RUNPOD_SUITE/README.md`

핵심 실행 커맨드:

```bash
cd /workspace/RUNPOD_SUITE
NUM_SHARDS=4 GPU_IDS=0,1,2,3 bash scripts/run_shards_onepod.sh configs/suite_config_final.json
```

완료 후에는 `outputs_vfls_final_benchmark` 폴더만 회수하면 됩니다.
필요 시 `fid_samples`만 삭제 후 경량 압축해서 다운로드합니다.

---

## 문서 정책

- 현재 버전 설명은 V5 final 기준으로 유지합니다.
- 결과 수치가 필요한 표/서술은 실제 집계 이후에만 갱신합니다.
