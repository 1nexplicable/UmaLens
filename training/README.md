# UAF / L'Arc AlphaZero Training & Export Pipeline

## 1. Dual-Track C++ Engine Builds

- **DirectML (portable end-user distribution)**: `.gemini/build_ort` using `.gemini/onnxruntime` (DirectML SDK 1.24.4).
- **CUDA 13 (high-throughput local selfplay)**: `.gemini/build_cuda` using `.gemini/onnxruntime_cuda` (ORT CUDA 13 SDK 1.32.0):

```powershell
cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake -S . -B .gemini/build_cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DUMA_ENABLE_ONNXRUNTIME=ON -DUMA_ENABLE_CUDA=ON -DONNXRUNTIME_ROOT=C:/Users/jin/Desktop/umatools/ai/.gemini/onnxruntime_cuda -DCMAKE_EXE_LINKER_FLAGS="/MANIFEST:NO /INCREMENTAL:NO" && cmake --build .gemini/build_cuda --clean-first'
```

*(Ensure CUDA 13 & cuDNN 9 `bin` directories are on `PATH` when launching the CUDA engine; `training/run_selfplay_loop.py` prepends the default cuDNN 9.24 path automatically on Windows.)*

## 2. Generate Binary Selfplay Shards (C++)

With the CUDA 13 engine and multi-game interleaved batching (~410k–434k `sims/s` on RTX 5080, `avg_batch_size ~900`):

```powershell
.\.gemini\build_cuda\uma_engine.exe --selfplay --scenario uaf --games 4000 --sims 512 --threads 15 --concurrent-games 24 --eval-batch-size 1024 --model models/uaf_standard_fp16.onnx --out .gemini/uaf_train_v4/r3_shards
```

Additional selfplay flags:
- `--backend auto|cuda|dml|cpu` (default `auto`; INT8 models auto-route to parallel CPU EP).
- `--concurrent-games N` (in-flight game slots per CPU worker thread; default auto `24` on CUDA, `1` on CPU).
- `--eval-batch-size N` (max GPU micro-batch size; default auto `1024` on CUDA, `64` on DML).

Verify shards:

```powershell
.\.gemini\venv_train\python.exe -c "from training.dataset import UafSelfplayShardReader; print(UafSelfplayShardReader('.gemini/uaf_train_v4/r3_shards').summary())"
```

## 3. Train Primary Model (`UafStandardNet`, ~1.23M params)

GPU-saturated training (`UafTensorBatcher` + TF32 + BF16 autocast + fused AdamW; all losses strictly remain FP32 outside autocast; train/val strictly split by complete game):

```powershell
.\.gemini\venv_train\python.exe training/train.py --data .gemini/uaf_train_v3/r1_shards .gemini/uaf_train_v3/r2_shards .gemini/uaf_train_v4/r3_shards --init-ckpt .gemini/uaf_train_v3/uaf_r2_merged.pt --out .gemini/uaf_train_v4/uaf_r3.pt --epochs 15 --batch-size 2048 --lr 8e-4 --warmup-epochs 1 --amp bf16 --preload gpu
```

Key flags & stability notes:
- `--preload auto|gpu|cpu` (`gpu` pins packed tensors in VRAM; `cpu` falls back to pinned host memory).
- `--amp auto|bf16|fp16|off` (`bf16` is recommended on RTX 40/50 GPUs).
- `--warmup-epochs N` (linear warmup from `0.1x` to `1.0x` LR before cosine decay).
- **Post-LN LR note**: `UafStandardNet` uses Post-LN Transformer blocks (`norm_first=False`). At `--batch-size 1024~2048`, keep `--lr <= 1e-3` (prefer `8e-4` when warm-starting with `--warmup-epochs 1`) to avoid gradient collapse.

## 4. Automated Multi-Round AlphaZero Loop

```powershell
.\.gemini\venv_train\python.exe training/run_selfplay_loop.py `
  --engine .gemini/build_cuda/uma_engine.exe `
  --scenario uaf `
  --work-dir .gemini/uaf_train_v4 `
  --base-shards .gemini/uaf_train_v3/r1_shards .gemini/uaf_train_v3/r2_shards `
  --init-model models/uaf_standard_fp16.onnx `
  --init-ckpt .gemini/uaf_train_v3/uaf_r2_merged.pt `
  --start-round 3 --rounds 2 `
  --games 4000 --sims 512 --sims-step 128 `
  --threads 15 --concurrent-games 32 --eval-batch-size 2048 `
  --epochs 15 --batch-size 2048 --lr 8e-4 --warmup-epochs 1 --amp bf16 --preload gpu --cuda-graph auto `
  --compare-games 40 --compare-sims 512 --compare-threads 8 --skip-baselines --async-compare
```

## 5. Tier-1 Offline RL Fine-Tuning (AWR + KL Anchor)

Advantage-weighted cross-entropy (`w = clamp(exp(beta * clip(z - V_ref, -2, 2)), 0.25, 4.0)`) with a masked `KL(pi_ref || pi_theta)` anchor to a frozen reference policy, strictly computed in FP32 outside autocast:

```powershell
.\.gemini\venv_train\python.exe training/train.py `
  --data .gemini/uaf_train_v3/r2_shards .gemini/uaf_train_v4/r3_shards .gemini/uaf_train_v4/r4_shards `
  --init-ckpt .gemini/uaf_train_v4/uaf_r4.pt `
  --out .gemini/uaf_train_v4/uaf_rl_awr.pt `
  --rl-finetune --awr-beta 1.0 --kl-coef 0.05 `
  --epochs 8 --batch-size 2048 --lr 2e-4 --warmup-epochs 1 --amp bf16 --preload gpu
```

## 6. Export ONNX (FP32 / FP16 / INT8) & Verification

```powershell
.\.gemini\venv_train\python.exe training/export_onnx.py --arch standard --ckpt .gemini/uaf_train_v4/uaf_r4.pt --out .gemini/uaf_train_v4/uaf_r4.onnx --fp16 --int8
```

Verifies float32 IO contracts across dynamic batches (`B=1, 4, 16`) on `CPUExecutionProvider`, plus `DmlExecutionProvider` / `CUDAExecutionProvider` when available.

## 7. 3-Tier Evaluation & Promotion Gate

```powershell
.\.gemini\build_cuda\uma_engine.exe --compare --scenario uaf --games 40 --sims 512 --threads 8 --model-high models/uaf_standard_fp16.onnx --model-balanced models/uaf_standard_int8.onnx
```

Useful comparison / diagnostic flags:
- `--root-select visits|lcb` (default `visits`: standard AlphaZero visit-count selection when `risk_lambda == 0`).
- `--c-puct <float>` (default `1.4`).
- `--skip-baselines` (skips Random / Heuristic / PureMCTS for fast NN sweeps).
- `--trace --mode rating|custom --sims 0|512 --seed <seed>` (per-turn policy/Q/sigma trace).

Promote a candidate into `models/uaf_standard{,_fp16,_int8}.onnx` only when it beats or matches the prior baseline across **all 3 tiers** (`NN-High`, `NN-Bal`, `NN-0Search`) on **both** Mode A (Rating) and Mode B (CustomWeights).

*(Optional legacy distillation script `training/distill.py` for `UafLiteMlpNet` remains available if a pure-MLP student is needed later.)*
