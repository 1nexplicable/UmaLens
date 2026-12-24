# UAF AlphaZero Training & Export Pipeline

## 1. Generate Binary Selfplay Shards (C++)

```powershell
.\.gemini\build_ort\uma_engine.exe --selfplay --games 2000 --sims 256 --threads 14 --out .gemini/selfplay_data
```

Verify shards:

```powershell
.\.gemini\venv_train\python.exe -c "from training.dataset import UafSelfplayShardReader; print(UafSelfplayShardReader('.gemini/selfplay_data').summary())"
```

## 2. Train Primary Model (`UafStandardNet`, ~1.23M params)

```powershell
.\.gemini\venv_train\python.exe training/train.py --data .gemini/selfplay_data --out checkpoints/uaf_standard.pt --epochs 25 --batch-size 512
```

## 3. Export ONNX (FP32 / FP16 for DirectML / INT8 for Balanced & Low-end CPU)

```powershell
.\.gemini\venv_train\python.exe training/export_onnx.py --ckpt checkpoints/uaf_standard.pt --out models/uaf_standard.onnx --fp16 --int8
```

*(Optional legacy distillation script `training/distill.py` for `UafLiteMlpNet` remains available if a pure-MLP student is needed later.)*
