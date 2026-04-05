# physicsML

Graph Network Simulator (GNS) — 브라우저에서 실시간으로 실행되는 ML 기반 물리 시뮬레이션.

Python으로 학습한 GNS 모델을 ONNX로 내보내고, Rust/WASM이 피처 계산과 Euler 적분을 담당하며, onnxruntime-web이 브라우저에서 추론을 실행한다.

## 아키텍처

```
Python (학습/export)
  └─ GNS 모델 (Encoder → Processor ×10 → Decoder)
  └─ ONNX export + model_config.json

Rust/WASM (physics-infer)
  └─ 반경 그래프 구성 (brute-force O(N²))
  └─ 노드 피처: 속도 시퀀스 + boundary 거리 + type embedding
  └─ 엣지 피처: displacement/radius + distance/radius
  └─ semi-implicit Euler 적분

Web (Vite + Three.js)
  └─ Web Worker: Rust WASM + onnxruntime-web (WASM SIMD, 4 threads)
  └─ SharedArrayBuffer: 위치 데이터 zero-copy 공유
  └─ Three.js InstancedMesh + OrbitControls
```

## 빠른 시작

### 1. 의존성 설치

```bash
# Python
pip install -e ".[dev]"

# Rust/WASM
cargo install wasm-pack

# Web
cd web && npm install
```

### 2. 데이터 다운로드 및 학습

```bash
# WaterDropSample 데이터셋 다운로드
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('geoelements/gns', 'WaterDropSample.zip', repo_type='dataset', local_dir='data/raw')
"
cd data/raw && unzip WaterDropSample.zip && cd ../..

# 학습
python scripts/train.py \
  --data_dir data/raw/WaterDropSample \
  --epochs 20 --batch_size 2 \
  --num_mp_steps 10 --latent_dim 128 \
  --checkpoint_dir checkpoints/

# ONNX export
python scripts/export_model.py \
  --data_dir data/raw/WaterDropSample \
  --checkpoint checkpoints/gns_epoch0020.pt \
  --output_dir export/onnx
```

### 3. Web 빌드 및 실행

```bash
# WASM 빌드
cd web && npm run build:wasm

# ort-web 런타임 파일 복사 (1회)
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm public/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs public/

# 모델 파일 복사
cp ../export/onnx/gns_model.onnx public/
cp ../export/onnx/model_config.json public/

# 개발 서버 실행
npm run dev
```

브라우저에서 http://localhost:5173 접속.  
마우스 드래그로 회전, 스크롤로 줌.

## 테스트

```bash
# Python
pytest tests/ -v

# Rust
cd rust && cargo test -p physics-infer
```

## 구조

```
physicsml/          Python 패키지
  config/           하이퍼파라미터 설정
  data/             데이터 로딩 (GNS NPZ 포맷)
  models/           GNS 모델 (encoder, processor, decoder)
  training/         학습 루프, loss, rollout 평가
  export/           ONNX export, INT8 양자화

rust/
  physics-infer/    WASM 엔진
    src/
      config.rs     model_config.json 파싱
      state.rs      위치 히스토리 링 버퍼, 반경 그래프
      lib.rs        PhysicsEngine (wasm-bindgen 공개 API)

web/
  src/
    main.ts         Three.js 씬, 카메라, 애니메이션 루프
    worker.ts       Web Worker (Rust WASM + onnxruntime-web)
    renderer.ts     InstancedMesh 파티클 렌더러
    bridge.ts       SharedArrayBuffer 프로토콜
  public/           정적 파일 (모델, ort WASM 런타임)
  vite.config.ts    COOP/COEP 헤더 (SharedArrayBuffer 필수)

scripts/
  train.py          학습 실행
  export_model.py   ONNX export
  evaluate_rollout.py  롤아웃 MSE 평가
```

## 참고

- [Learning to Simulate Complex Physics with Graph Networks](https://arxiv.org/abs/2002.09405) (Sanchez-Gonzalez et al., 2020)
- 데이터: [geoelements/gns](https://huggingface.co/datasets/geoelements/gns) on Hugging Face
