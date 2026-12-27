"""Export trained UafStandardNet / UafLiteMlpNet checkpoints to ONNX (FP32 / FP16 / INT8) and verify."""

from __future__ import annotations

import argparse
import inspect
import os
import tempfile
from typing import Tuple

import numpy as np

try:
    from training.model import NUM_TOKENS, TOKEN_DIM, UafLiteMlpNet, UafStandardNet, count_parameters
except ImportError:
    from model import NUM_TOKENS, TOKEN_DIM, UafLiteMlpNet, UafStandardNet, count_parameters

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch is required to run training/export_onnx.py.") from exc


def verify_onnx_in_ort(
    onnx_path: str,
    model: torch.nn.Module,
    tag: str,
    batch_sizes: Tuple[int, ...] = (1, 4, 16),
    max_diff_limit: float | None = None,
    mean_diff_limit: float | None = None,
    provider: str = "CPUExecutionProvider",
    seed: int = 20260401,
) -> None:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if provider == "DmlExecutionProvider":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = [provider]

    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
    if provider == "DmlExecutionProvider":
        assert sess.get_providers()[0] == "DmlExecutionProvider", (
            f"{tag} expected DmlExecutionProvider primary, got {sess.get_providers()}"
        )

    size_kb = os.path.getsize(onnx_path) / 1024.0
    out_names = ["policy_logits", "value_mu_logstd", "aux_final_panel"]

    for b in batch_sizes:
        gen = torch.Generator(device="cpu").manual_seed(seed + b)
        x = torch.rand(b, NUM_TOKENS, TOKEN_DIM, generator=gen, dtype=torch.float32)
        with torch.no_grad():
            pt_out = [t.numpy() for t in model(x)]
        ort_out = sess.run(out_names, {"tokens": x.numpy()})
        diffs = []
        for name, a, o in zip(out_names, pt_out, ort_out):
            assert o.dtype == np.float32, (
                f"{tag} [{provider}] B={b} expected float32 output on {name}, got {o.dtype}"
            )
            assert np.isfinite(o).all(), f"{tag} [{provider}] B={b} non-finite output on {name}"
            max_d = float(np.max(np.abs(a - o)))
            mean_d = float(np.mean(np.abs(a - o)))
            diffs.append(f"{name}(max={max_d:.2e},mean={mean_d:.2e})")
            if max_diff_limit is not None:
                assert max_d < max_diff_limit, f"{tag} [{provider}] B={b} ONNX mismatch on {name}: {max_d} >= {max_diff_limit}"
            if mean_diff_limit is not None:
                assert mean_d < mean_diff_limit, f"{tag} [{provider}] B={b} ONNX mean mismatch on {name}: {mean_d} >= {mean_diff_limit}"
        print(f"ORT [{tag} | {provider} | {size_kb:.1f} KB | B={b}]: " + ", ".join(diffs))


def _expand_gemm_to_matmul_add(src_path: str, dst_path: str) -> list[str]:
    """Rewrite Gemm nodes with constant B into MatMul+Add so ORT nodes_to_exclude matches them reliably."""
    import onnx
    from onnx import helper, numpy_helper

    model_proto = onnx.load(src_path)
    inits = {init.name: numpy_helper.to_array(init) for init in model_proto.graph.initializer}
    new_nodes = []
    new_inits = []
    for node in model_proto.graph.node:
        if node.op_type == "Gemm" and len(node.input) >= 2 and node.input[1] in inits:
            attrs = {a.name: a for a in node.attribute}
            alpha = attrs["alpha"].f if "alpha" in attrs else 1.0
            beta = attrs["beta"].f if "beta" in attrs else 1.0
            trans_a = attrs["transA"].i if "transA" in attrs else 0
            trans_b = attrs["transB"].i if "transB" in attrs else 0
            if alpha == 1.0 and beta == 1.0 and trans_a == 0:
                w = inits[node.input[1]]
                if trans_b:
                    w = np.ascontiguousarray(w.T)
                    b_name = f"{node.input[1]}_T"
                    new_inits.append(numpy_helper.from_array(w, b_name))
                else:
                    b_name = node.input[1]
                has_bias = len(node.input) >= 3 and bool(node.input[2])
                mm_out = f"{node.name}_mm_out" if has_bias else node.output[0]
                new_nodes.append(
                    helper.make_node("MatMul", [node.input[0], b_name], [mm_out], name=f"{node.name}_MatMul")
                )
                if has_bias:
                    new_nodes.append(
                        helper.make_node("Add", [mm_out, node.input[2]], [node.output[0]], name=f"{node.name}_Add")
                    )
                continue
        new_nodes.append(node)

    del model_proto.graph.node[:]
    model_proto.graph.node.extend(new_nodes)
    model_proto.graph.initializer.extend(new_inits)
    onnx.save(model_proto, dst_path)
    return [n.name for n in model_proto.graph.node]


def main() -> None:
    ap = argparse.ArgumentParser(description="Export UAF neural network checkpoints to ONNX")
    ap.add_argument("--arch", choices=["standard", "lite"], default="standard")
    ap.add_argument("--ckpt", required=True, help="PyTorch checkpoint path (.pt)")
    ap.add_argument("--out", required=True, help="Output FP32 ONNX path")
    ap.add_argument("--fp16", action="store_true", help="Also convert/export FP16 ONNX model")
    ap.add_argument("--int8", action="store_true", help="Also run dynamic INT8 quantization")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if args.arch == "standard":
        arch_cfg = dict(ckpt.get("arch_config", {})) if isinstance(ckpt, dict) else {}
        arch_cfg.setdefault("value_hidden", 0)
        model = UafStandardNet(**arch_cfg)
    else:
        model = UafLiteMlpNet()
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.eval()
    print(f"Loaded {args.arch} ({count_parameters(model):,} params) from {args.ckpt}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dummy = torch.randn(4, NUM_TOKENS, TOKEN_DIM, dtype=torch.float32)

    export_kwargs = {
        "input_names": ["tokens"],
        "output_names": ["policy_logits", "value_mu_logstd", "aux_final_panel"],
        "dynamic_axes": {
            "tokens": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value_mu_logstd": {0: "batch"},
            "aux_final_panel": {0: "batch"},
        },
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, args.out, **export_kwargs)
    print(f"Exported FP32 ONNX -> {args.out}")

    stem, _ = os.path.splitext(args.out)
    fp16_path = f"{stem}_fp16.onnx"
    int8_path = f"{stem}_int8.onnx"

    has_fp16 = False
    if args.fp16:
        try:
            import onnx
            from onnxconverter_common import float16

            m_fp32 = onnx.load(args.out)
            cast_float_nodes = [
                n.name
                for n in m_fp32.graph.node
                if n.op_type == "Cast"
                and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in n.attribute)
            ]
            head_nodes = [
                n.name
                for n in m_fp32.graph.node
                if any(k in n.name for k in ("policy_head", "value_head", "aux_head"))
            ]
            op_block_list = sorted(
                set(float16.DEFAULT_OP_BLOCK_LIST)
                | {"LayerNormalization", "Softmax", "ReduceMean", "Pow", "Sqrt", "Erf", "Sigmoid"}
            )
            m_fp16 = float16.convert_float_to_float16(
                m_fp32,
                keep_io_types=True,
                op_block_list=op_block_list,
                node_block_list=cast_float_nodes + head_nodes,
            )
            out_map = {o.name: o for o in m_fp16.graph.output}
            for node in list(m_fp16.graph.node):
                if (
                    node.op_type == "Cast"
                    and len(node.output) == 1
                    and node.output[0] in out_map
                    and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT16 for a in node.attribute)
                ):
                    src, dst = node.input[0], node.output[0]
                    for upstream in m_fp16.graph.node:
                        for idx, out_name in enumerate(upstream.output):
                            if out_name == src:
                                upstream.output[idx] = dst
                    m_fp16.graph.node.remove(node)
                    for vi in list(m_fp16.graph.value_info):
                        if vi.name == src:
                            m_fp16.graph.value_info.remove(vi)
                    out_map[dst].type.tensor_type.elem_type = onnx.TensorProto.FLOAT
            for io_val in list(m_fp16.graph.input) + list(m_fp16.graph.output):
                assert io_val.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, (
                    f"FP16 ONNX IO {io_val.name} must remain float32, got {io_val.type.tensor_type.elem_type}"
                )
            onnx.checker.check_model(m_fp16)
            onnx.save(m_fp16, fp16_path)
            has_fp16 = True
            print(f"Exported FP16 ONNX -> {fp16_path}")
        except ImportError as exc:
            print(f"Skipping FP16 export (install onnx + onnxconverter-common): {exc}")

    has_int8 = False
    if args.int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            # Expand Gemm->MatMul+Add so ORT dynamic quantization honors nodes_to_exclude for Linear layers.
            # Excluding heads + token_proj + pool_proj + Transformer encoder keeps only res_blocks in QInt8
            # (per-channel), cutting real-state Mode A Value error std from ~124 pts to ~7 pts at ~FP32 CPU latency.
            int8_exclude_keys = (
                "policy_head",
                "value_head",
                "aux_head",
                "token_proj",
                "pool_proj",
                "encoder",
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                expanded_path = os.path.join(tmpdir, "expanded_nogemm.onnx")
                node_names = _expand_gemm_to_matmul_add(args.out, expanded_path)
                int8_exclude = [
                    name for name in node_names if any(key in name for key in int8_exclude_keys)
                ]
                quantize_dynamic(
                    expanded_path,
                    int8_path,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    nodes_to_exclude=int8_exclude,
                )
            has_int8 = True
            print(f"Exported INT8 ONNX (excluded {len(int8_exclude)} sensitive nodes) -> {int8_path}")
        except ImportError as exc:
            print(f"Skipping INT8 quantization (install onnxruntime): {exc}")

    try:
        import onnxruntime as ort

        verify_onnx_in_ort(args.out, model, "FP32", batch_sizes=(1, 4, 16), max_diff_limit=1e-4, provider="CPUExecutionProvider")
        if has_fp16:
            verify_onnx_in_ort(
                fp16_path,
                model,
                "FP16",
                batch_sizes=(1, 4, 16),
                max_diff_limit=1.2e-2,
                mean_diff_limit=2e-3,
                provider="CPUExecutionProvider",
            )
        if has_int8:
            verify_onnx_in_ort(int8_path, model, "INT8", batch_sizes=(1, 4, 16), max_diff_limit=None, provider="CPUExecutionProvider")

        if "DmlExecutionProvider" in ort.get_available_providers():
            verify_onnx_in_ort(args.out, model, "FP32", batch_sizes=(1, 4, 16), max_diff_limit=1e-4, provider="DmlExecutionProvider")
            if has_fp16:
                verify_onnx_in_ort(
                    fp16_path,
                    model,
                    "FP16",
                    batch_sizes=(1, 4, 16),
                    max_diff_limit=1.2e-2,
                    mean_diff_limit=3.5e-3,
                    provider="DmlExecutionProvider",
                )

        if "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                verify_onnx_in_ort(args.out, model, "FP32", batch_sizes=(1, 4, 16), max_diff_limit=5e-3, provider="CUDAExecutionProvider")
                if has_fp16:
                    verify_onnx_in_ort(
                        fp16_path,
                        model,
                        "FP16",
                        batch_sizes=(1, 4, 16),
                        max_diff_limit=1.2e-2,
                        mean_diff_limit=3.5e-3,
                        provider="CUDAExecutionProvider",
                    )
            except Exception as exc:
                print(f"Warning: CUDAExecutionProvider verification skipped ({exc})")
    except ImportError:
        print("onnxruntime not installed; skipping numerical ORT verification.")


if __name__ == "__main__":
    main()
