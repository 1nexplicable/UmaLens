"""Export trained UafStandardNet / UafLiteMlpNet checkpoints to ONNX (FP32 / FP16 / INT8) and verify."""

from __future__ import annotations

import argparse
from collections import deque
import inspect
import os
import tempfile
from typing import Dict, List, Set, Tuple

import numpy as np

try:
    from training.dataset import apply_afterstate_mask
    from training.model import (
        TOKEN_DIM,
        UafLiteMlpNet,
        UafStandardNet,
        V1_NUM_TOKENS,
        V2_NUM_TOKENS,
        build_onnx_metadata,
        count_parameters,
        infer_ckpt_metadata,
    )
except ImportError:
    from dataset import apply_afterstate_mask
    from model import (
        TOKEN_DIM,
        UafLiteMlpNet,
        UafStandardNet,
        V1_NUM_TOKENS,
        V2_NUM_TOKENS,
        build_onnx_metadata,
        count_parameters,
        infer_ckpt_metadata,
    )

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch is required to run training/export_onnx.py.") from exc


INT8_EXCLUDE_KEYS: Tuple[str, ...] = (
    "policy_head",
    "value_head",
    "afterstate_value_head",
    "aux_head",
    "token_proj",
    "pool_proj",
    "encoder",
)

OUTPUT_NAMES_3: Tuple[str, ...] = ("policy_logits", "value_mu_logstd", "aux_final_panel")
OUTPUT_NAMES_4: Tuple[str, ...] = (
    "policy_logits",
    "value_mu_logstd",
    "afterstate_value_mu_logstd",
    "aux_final_panel",
)


def _output_names_for_afterstate(has_afterstate: bool) -> Tuple[str, ...]:
    return OUTPUT_NAMES_4 if has_afterstate else OUTPUT_NAMES_3

QUANT_OP_TYPES: Set[str] = {
    "DynamicQuantizeLinear",
    "QuantizeLinear",
    "DequantizeLinear",
    "MatMulInteger",
    "QLinearMatMul",
    "QLinearConv",
    "ConvInteger",
    "QLinearAdd",
}


def write_onnx_metadata(onnx_path: str, metadata: Dict[str, str]) -> None:
    """Write/overwrite custom metadata_props on an ONNX file (safe after FP16/INT8 rewrites)."""
    import onnx

    model_proto = onnx.load(onnx_path)
    kept = [p for p in model_proto.metadata_props if p.key not in metadata]
    del model_proto.metadata_props[:]
    model_proto.metadata_props.extend(kept)
    for k, v in metadata.items():
        entry = model_proto.metadata_props.add()
        entry.key = str(k)
        entry.value = str(v)
    onnx.save(model_proto, onnx_path)


def assert_ort_metadata(onnx_path: str, expected_metadata: Dict[str, str]) -> None:
    """Load ONNX with onnxruntime and assert all required custom metadata entries match verbatim."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    actual = dict(sess.get_modelmeta().custom_metadata_map or {})
    missing = [k for k in expected_metadata if k not in actual]
    mismatched = {
        k: (expected_metadata[k], actual.get(k))
        for k in expected_metadata
        if k in actual and actual[k] != expected_metadata[k]
    }
    if missing or mismatched:
        raise AssertionError(
            f"ONNX metadata verification failed for {onnx_path}: "
            f"missing={missing}, mismatched={mismatched}, actual={actual}"
        )


def _make_sentinel_batch(b: int, num_tokens: int, seed: int) -> torch.Tensor:
    """Build deterministic inputs containing -1.0 NPC sentinels (both active and post-fanfest)."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000 + b)
    x = torch.rand(b, num_tokens, TOKEN_DIM, generator=gen, dtype=torch.float32)
    if num_tokens >= V2_NUM_TOKENS:
        # Row 0 (and alternating rows): director+reporter masked during fanfest window (slot 37 = -1.0).
        x[::2, 12, 41] = 1.0
        x[::2, 12, 36] = -1.0
        x[::2, 12, 37] = -1.0
        x[::2, 12, 38:40] = -1.0
        if b > 1:
            # Post-fanfest masked row (slot 37 must remain 0.0).
            x[1::2, 12, 41] = 0.0
            x[1::2, 12, 36] = -1.0
            x[1::2, 12, 37] = 0.0
            x[1::2, 12, 38:40] = -1.0
    else:
        # Legacy 12-token stress probe with negative sentinel entries.
        x[0, :, :4] = -1.0
    if b >= 4:
        # Full -1.0 sentinel stress row to verify stability across all heads.
        x[-1, :, :] = -1.0
    return x


FP16_POLICY_MAX_ABS_FLOOR = 1.2e-2
FP16_POLICY_MAX_REL_LIMIT = 2.5e-3
FP16_POLICY_MEAN_ABS_LIMIT = 5e-3
FP16_POLICY_KL_LIMIT = 5e-3
FP16_POLICY_TOP1_KL_TOL = 1e-3
FP16_HEAD_MAX_LIMITS: Dict[str, float] = {
    "value_mu_logstd": 5e-3,
    "afterstate_value_mu_logstd": 5e-3,
    "aux_final_panel": 8e-3,
}


def _policy_kl_and_top1(ref: np.ndarray, actual: np.ndarray) -> Tuple[float, bool]:
    """Compute max row-wise KL(softmax(ref) || softmax(actual)) and top-1 agreement in float64."""
    ref_f64 = np.asarray(ref, dtype=np.float64)
    act_f64 = np.asarray(actual, dtype=np.float64)
    ref_shift = ref_f64 - np.max(ref_f64, axis=-1, keepdims=True)
    act_shift = act_f64 - np.max(act_f64, axis=-1, keepdims=True)
    log_p_ref = ref_shift - np.log(np.sum(np.exp(ref_shift), axis=-1, keepdims=True))
    log_p_act = act_shift - np.log(np.sum(np.exp(act_shift), axis=-1, keepdims=True))
    p_ref = np.exp(log_p_ref)
    kl_per_row = np.sum(p_ref * (log_p_ref - log_p_act), axis=-1)
    max_kl = float(np.max(kl_per_row))
    top1_agree = bool(np.array_equal(np.argmax(ref_f64, axis=-1), np.argmax(act_f64, axis=-1)))
    return max_kl, top1_agree


def check_output_parity(
    name: str,
    ref: np.ndarray,
    actual: np.ndarray,
    *,
    max_diff_limit: float | None = None,
    mean_diff_limit: float | None = None,
    head_max_diff_limits: Dict[str, float] | None = None,
    policy_rel_max_limit: float | None = None,
    policy_mean_diff_limit: float | None = None,
    policy_kl_limit: float | None = None,
    policy_top1_kl_tol: float = FP16_POLICY_TOP1_KL_TOL,
    context: str = "",
) -> Dict[str, float]:
    """Assert dtype, finiteness, and output parity (scale-aware for policy_logits when requested)."""
    prefix = f"{context} " if context else ""
    assert actual.dtype == np.float32, (
        f"{prefix}expected float32 output on {name}, got {actual.dtype}"
    )
    assert np.isfinite(ref).all(), f"{prefix}non-finite reference output on {name}"
    assert np.isfinite(actual).all(), f"{prefix}non-finite output on {name}"

    diff = np.abs(ref - actual)
    max_d = float(np.max(diff))
    mean_d = float(np.mean(diff))
    max_ref = float(np.max(np.abs(ref)))
    metrics: Dict[str, float] = {
        "max_d": max_d,
        "mean_d": mean_d,
        "max_ref": max_ref,
    }

    if head_max_diff_limits is not None and name in head_max_diff_limits:
        eff_max_limit: float | None = head_max_diff_limits[name]
    else:
        eff_max_limit = max_diff_limit

    if name == "policy_logits" and policy_rel_max_limit is not None:
        rel_limit = policy_rel_max_limit * max_ref
        eff_max_limit = rel_limit if eff_max_limit is None else max(eff_max_limit, rel_limit)

    if name == "policy_logits" and policy_mean_diff_limit is not None:
        eff_mean_limit: float | None = policy_mean_diff_limit
    else:
        eff_mean_limit = mean_diff_limit

    if eff_max_limit is not None:
        metrics["eff_max_limit"] = eff_max_limit
        assert max_d <= eff_max_limit, (
            f"{prefix}ONNX mismatch on {name}: max={max_d:.6g} > limit={eff_max_limit:.6g} "
            f"(max_ref={max_ref:.4g})"
        )
    if eff_mean_limit is not None:
        metrics["eff_mean_limit"] = eff_mean_limit
        assert mean_d <= eff_mean_limit, (
            f"{prefix}ONNX mean mismatch on {name}: mean={mean_d:.6g} > limit={eff_mean_limit:.6g}"
        )

    if name == "policy_logits" and policy_kl_limit is not None:
        max_kl, top1_agree = _policy_kl_and_top1(ref, actual)
        metrics["max_kl"] = max_kl
        metrics["top1_agree"] = 1.0 if top1_agree else 0.0
        assert max_kl <= policy_kl_limit, (
            f"{prefix}ONNX policy KL mismatch: max_kl={max_kl:.6g} > limit={policy_kl_limit:.6g}"
        )
        assert top1_agree or max_kl <= policy_top1_kl_tol, (
            f"{prefix}ONNX policy top-1 disagreement with non-negligible KL: "
            f"max_kl={max_kl:.6g} > tol={policy_top1_kl_tol:.6g}"
        )

    return metrics


def _build_ort_session(
    onnx_path: str,
    provider: str,
    *,
    tag: str = "",
    cuda_use_tf32: bool | None = None,
):
    """Create an ORT InferenceSession, optionally disabling CUDA TF32 with graceful fallback."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    if provider == "DmlExecutionProvider":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
        assert sess.get_providers()[0] == "DmlExecutionProvider", (
            f"{tag} expected DmlExecutionProvider primary, got {sess.get_providers()}"
        )
        return sess, provider

    if provider == "CUDAExecutionProvider" and cuda_use_tf32 is not None:
        tf32_val = 1 if cuda_use_tf32 else 0
        try:
            sess = ort.InferenceSession(
                onnx_path,
                sess_options=so,
                providers=[("CUDAExecutionProvider", {"use_tf32": tf32_val})],
            )
            assert sess.get_providers()[0] == "CUDAExecutionProvider", (
                f"{tag} expected CUDAExecutionProvider primary, got {sess.get_providers()}"
            )
            return sess, f"CUDAExecutionProvider(use_tf32={tf32_val})"
        except Exception as exc:
            if not isinstance(exc, TypeError) and "use_tf32" not in str(exc).lower():
                raise
            print(
                f"WARNING: {tag} ORT rejected CUDAExecutionProvider option use_tf32={tf32_val} "
                f"({exc}); falling back to default CUDAExecutionProvider options while asserting strict parity."
            )

    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=[provider])
    assert sess.get_providers()[0] == provider, (
        f"{tag} expected {provider} primary, got {sess.get_providers()}"
    )
    return sess, provider


def _make_verify_cases(
    b: int,
    num_tokens: int,
    seed: int,
    *,
    has_afterstate: bool,
) -> List[Tuple[str, torch.Tensor]]:
    """Build deterministic verification cases covering dec/after and -1.0 sentinels."""
    gen = torch.Generator(device="cpu").manual_seed(seed + b)
    normal_x = torch.rand(b, num_tokens, TOKEN_DIM, generator=gen, dtype=torch.float32)
    sentinel_x = _make_sentinel_batch(b, num_tokens, seed)
    if not has_afterstate:
        return [("normal", normal_x), ("sentinel-1", sentinel_x)]

    normal_x[:, 12, 0] = 0.0
    if b == 1:
        sentinel_x[:, 12, 0] = 0.0
        after_normal = apply_afterstate_mask(normal_x)
        after_sentinel = apply_afterstate_mask(sentinel_x)
        return [
            ("dec", normal_x),
            ("after", after_normal),
            ("dec_sentinel-1", sentinel_x),
            ("after_sentinel-1", after_sentinel),
        ]

    mixed_normal = normal_x.clone()
    mixed_normal[1::2] = apply_afterstate_mask(mixed_normal[1::2])

    mixed_sentinel = sentinel_x.clone()
    # Keep even rows as dec (including full -1.0 row when b >= 4); mask odd rows as afterstate.
    if b >= 4:
        mixed_sentinel[:-2:2, 12, 0] = 0.0
        mixed_sentinel[-2, :, :] = -1.0  # dec full -1.0 stress row
        mixed_sentinel[-1, :, :] = -1.0  # masked below -> afterstate with -1.0 preserved slots
    else:
        mixed_sentinel[::2, 12, 0] = 0.0
    mixed_sentinel[1::2] = apply_afterstate_mask(mixed_sentinel[1::2])
    return [("mixed", mixed_normal), ("mixed_sentinel-1", mixed_sentinel)]


def verify_onnx_in_ort(
    onnx_path: str,
    model: torch.nn.Module,
    tag: str,
    *,
    num_tokens: int = V2_NUM_TOKENS,
    batch_sizes: Tuple[int, ...] = (1, 4, 16),
    max_diff_limit: float | None = None,
    mean_diff_limit: float | None = None,
    head_max_diff_limits: Dict[str, float] | None = None,
    policy_rel_max_limit: float | None = None,
    policy_mean_diff_limit: float | None = None,
    policy_kl_limit: float | None = None,
    cuda_use_tf32: bool | None = None,
    provider: str = "CPUExecutionProvider",
    seed: int = 20260401,
    expected_metadata: Dict[str, str] | None = None,
    has_afterstate: bool | None = None,
) -> None:
    sess, provider_label = _build_ort_session(
        onnx_path,
        provider,
        tag=tag,
        cuda_use_tf32=cuda_use_tf32,
    )

    if expected_metadata is not None:
        actual_meta = dict(sess.get_modelmeta().custom_metadata_map or {})
        for k, v in expected_metadata.items():
            assert actual_meta.get(k) == v, (
                f"{tag} [{provider_label}] metadata mismatch for {k}: expected {v!r}, got {actual_meta.get(k)!r}"
            )

    use_afterstate = bool(getattr(model, "has_afterstate", False)) if has_afterstate is None else bool(has_afterstate)
    size_kb = os.path.getsize(onnx_path) / 1024.0
    out_names = list(_output_names_for_afterstate(use_afterstate))

    for b in batch_sizes:
        for case_name, x in _make_verify_cases(b, num_tokens, seed, has_afterstate=use_afterstate):
            with torch.no_grad():
                pt_out = [t.numpy() for t in model(x)]
            ort_out = sess.run(out_names, {"tokens": x.numpy()})
            assert len(pt_out) == len(out_names) and len(ort_out) == len(out_names), (
                f"{tag} [{provider_label}] output count mismatch: expected {len(out_names)}, "
                f"pt={len(pt_out)}, ort={len(ort_out)}"
            )
            dec_mask = (x[:, 12, 0].numpy() < 0.5) if use_afterstate else np.ones((b,), dtype=bool)
            diffs = []
            for name, a, o in zip(out_names, pt_out, ort_out):
                skip_after_policy = (
                    name == "policy_logits"
                    and use_afterstate
                    and (policy_kl_limit is not None or policy_mean_diff_limit is not None)
                    and not bool(dec_mask.all())
                )
                if skip_after_policy:
                    # Always enforce float32 dtype and finiteness across every row, including afterstate.
                    all_metrics = check_output_parity(
                        name,
                        a,
                        o,
                        context=f"{tag} [{provider_label}] B={b} {case_name}",
                    )
                    if bool(dec_mask.any()):
                        # Enforce policy numerical/KL/top-1 thresholds strictly on trained dec rows.
                        dec_metrics = check_output_parity(
                            name,
                            a[dec_mask],
                            o[dec_mask],
                            max_diff_limit=max_diff_limit,
                            mean_diff_limit=mean_diff_limit,
                            head_max_diff_limits=head_max_diff_limits,
                            policy_rel_max_limit=policy_rel_max_limit,
                            policy_mean_diff_limit=policy_mean_diff_limit,
                            policy_kl_limit=policy_kl_limit,
                            context=f"{tag} [{provider_label}] B={b} {case_name}[dec]",
                        )
                        metrics = dec_metrics
                    else:
                        metrics = all_metrics
                        diffs.append(f"{name}(max={metrics['max_d']:.2e},mean={metrics['mean_d']:.2e},skipped-after)")
                        continue
                else:
                    metrics = check_output_parity(
                        name,
                        a,
                        o,
                        max_diff_limit=max_diff_limit,
                        mean_diff_limit=mean_diff_limit,
                        head_max_diff_limits=head_max_diff_limits,
                        policy_rel_max_limit=policy_rel_max_limit,
                        policy_mean_diff_limit=policy_mean_diff_limit,
                        policy_kl_limit=policy_kl_limit if (name == "policy_logits" and policy_kl_limit is not None and bool(dec_mask.all())) else None,
                        context=f"{tag} [{provider_label}] B={b} {case_name}",
                    )
                extra = ""
                if "max_kl" in metrics:
                    extra = (
                        f",ref_max={metrics['max_ref']:.2f}"
                        f",kl={metrics['max_kl']:.2e}"
                        f",top1={int(metrics['top1_agree'])}"
                    )
                diffs.append(f"{name}(max={metrics['max_d']:.2e},mean={metrics['mean_d']:.2e}{extra})")
            print(f"ORT [{tag} | {provider_label} | {size_kb:.1f} KB | B={b} | {case_name}]: " + ", ".join(diffs))


def _materialize_initializer_identities(model_proto) -> int:
    """Replace ``Identity(initializer) -> alias`` nodes with standalone initializers.

    Prevents ``onnxconverter_common.float16`` from emitting cross-type Identity nodes
    when identical weights/biases (e.g. zeroed LayerNorm biases) are shared between
    FP32-blocked nodes (LayerNormalization/heads) and FP16-converted ops.
    """
    from onnx import numpy_helper

    init_map = {init.name: init for init in model_proto.graph.initializer}
    out_names = {o.name for o in model_proto.graph.output}
    kept_nodes = []
    added = 0
    for node in model_proto.graph.node:
        if (
            node.op_type == "Identity"
            and len(node.input) == 1
            and len(node.output) == 1
            and node.input[0] in init_map
            and node.output[0] not in out_names
            and node.output[0] not in init_map
        ):
            arr = numpy_helper.to_array(init_map[node.input[0]]).copy()
            new_init = numpy_helper.from_array(arr, name=node.output[0])
            model_proto.graph.initializer.append(new_init)
            init_map[node.output[0]] = new_init
            added += 1
            continue
        kept_nodes.append(node)
    if added > 0:
        del model_proto.graph.node[:]
        model_proto.graph.node.extend(kept_nodes)
    return added


def _expand_gemm_to_matmul_add(src_path: str, dst_path: str) -> List[str]:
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


def _collect_trunk_boundaries(fp32_proto, arch: str) -> Tuple[Set[str], Set[str]]:
    """Return (trunk_input_tensors, trunk_output_tensors) from the expanded FP32 graph."""
    if arch == "standard":
        trunk_nodes = [n for n in fp32_proto.graph.node if "res_blocks" in n.name]
    else:
        head_keys = ("policy_head", "value_head", "afterstate_value_head", "aux_head")
        trunk_nodes = [n for n in fp32_proto.graph.node if not any(k in n.name for k in head_keys)]
    if not trunk_nodes:
        raise AssertionError(f"Could not locate quantizable trunk nodes for arch={arch!r}")

    trunk_outs: Set[str] = set()
    trunk_ins: Set[str] = set()
    for n in trunk_nodes:
        trunk_outs.update(o for o in n.output if o)
        trunk_ins.update(inp for inp in n.input if inp)

    entry_boundary = trunk_ins - trunk_outs
    exit_boundary = set(trunk_outs)
    # Only keep tensors actually consumed outside the trunk as exit boundaries.
    non_trunk_ins: Set[str] = set()
    trunk_node_ids = {id(n) for n in trunk_nodes}
    for n in fp32_proto.graph.node:
        if id(n) not in trunk_node_ids:
            non_trunk_ins.update(inp for inp in n.input if inp)
    exit_boundary = exit_boundary & non_trunk_ins
    return entry_boundary, exit_boundary


def _collect_head_node_names(fp32_proto, arch: str, output_names: Tuple[str, ...]) -> Set[str]:
    """Collect every node in output head subgraphs via backward BFS to trunk exit boundaries."""
    _, trunk_exits = _collect_trunk_boundaries(fp32_proto, arch)
    producer: Dict[str, object] = {}
    for node in fp32_proto.graph.node:
        for out_t in node.output:
            if out_t:
                producer[out_t] = node

    names: Set[str] = set()
    seen: Set[str] = set()
    q = deque(output_names)
    while q:
        tname = q.popleft()
        if tname in seen or tname in trunk_exits:
            continue
        seen.add(tname)
        node = producer.get(tname)
        if node is None:
            continue
        if node.name:
            names.add(node.name)
        for in_t in node.input:
            if in_t and in_t not in trunk_exits and in_t not in seen:
                q.append(in_t)
    return names


def _eliminate_fp16_head_roundtrip_casts(model_proto, output_names: Tuple[str, ...]) -> int:
    """Remove redundant ``FP32 -> Cast(FP16) -> Cast(FP32)`` round-trips and output FP16 casts."""
    import onnx

    def _cast_to(node) -> int | None:
        if node.op_type != "Cast":
            return None
        for a in node.attribute:
            if a.name == "to":
                return int(a.i)
        return None

    out_set = set(output_names)
    removed = 0
    changed = True
    while changed:
        changed = False
        producer: Dict[str, object] = {}
        consumers: Dict[str, List[object]] = {}
        for node in model_proto.graph.node:
            for o in node.output:
                if o:
                    producer[o] = node
            for inp in node.input:
                if inp:
                    consumers.setdefault(inp, []).append(node)

        for node in list(model_proto.graph.node):
            if _cast_to(node) != onnx.TensorProto.FLOAT16 or len(node.input) != 1 or len(node.output) != 1:
                continue
            src, mid = node.input[0], node.output[0]
            # Case 1: trailing Cast(to=FLOAT16) directly producing a graph output.
            if mid in out_set:
                src_prod = producer.get(src)
                if src_prod is not None and src not in out_set:
                    for idx, o in enumerate(src_prod.output):
                        if o == src:
                            src_prod.output[idx] = mid
                    for c in consumers.get(src, []):
                        if c is not node:
                            for idx, inp in enumerate(c.input):
                                if inp == src:
                                    c.input[idx] = mid
                    model_proto.graph.node.remove(node)
                    removed += 1
                    changed = True
                    break
                continue

            mid_consumers = consumers.get(mid, [])
            if not mid_consumers:
                model_proto.graph.node.remove(node)
                removed += 1
                changed = True
                break

            # Case 2: FP32 -> Cast(FP16) -> {Cast(FP32), ...} (all consumers cast right back to FP32).
            if all(_cast_to(c) == onnx.TensorProto.FLOAT and len(c.output) == 1 for c in mid_consumers):
                can_rewrite = True
                for c in mid_consumers:
                    dst = c.output[0]
                    if dst in out_set and src in out_set:
                        can_rewrite = False
                        break
                if not can_rewrite:
                    continue
                for c in mid_consumers:
                    dst = c.output[0]
                    if dst in out_set:
                        # Output name must remain ``dst``; rename ``src`` only if no other Cast(FP16) handles it.
                        src_prod = producer.get(src)
                        if src_prod is not None:
                            for idx, o in enumerate(src_prod.output):
                                if o == src:
                                    src_prod.output[idx] = dst
                        for other in consumers.get(src, []):
                            if other is not node:
                                for idx, inp in enumerate(other.input):
                                    if inp == src:
                                        other.input[idx] = dst
                        src = dst
                    else:
                        for other in consumers.get(dst, []):
                            for idx, inp in enumerate(other.input):
                                if inp == dst:
                                    other.input[idx] = src
                    model_proto.graph.node.remove(c)
                    removed += 1
                model_proto.graph.node.remove(node)
                removed += 1
                changed = True
                break

    # Clear stale value_info entries so shape_inference recomputes exact types cleanly.
    del model_proto.graph.value_info[:]
    for io_val in list(model_proto.graph.output):
        if io_val.name in out_set:
            io_val.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    return removed


def assert_fp16_heads_fp32_graph(
    fp32_path: str,
    fp16_path: str,
    *,
    arch: str = "standard",
    output_names: Tuple[str, ...] = ("policy_logits", "value_mu_logstd", "aux_final_panel"),
) -> Dict[str, int]:
    """Verify FP16 ONNX keeps all output head subgraphs strictly FP32 (§3.3).

    Traverses backward from ``output_names`` to the FP32 trunk exit boundary using
    ``onnx.shape_inference.infer_shapes`` and asserts zero FLOAT16 compute ops,
    FLOAT16 intermediate/output tensors, FLOAT16 constants, or FLOAT16 initializers
    inside any output head subgraph (only the single trunk-exit boundary input cast
    from FLOAT16 -> FLOAT32 may read a trunk-exit FLOAT16 tensor).
    """
    import onnx
    from onnx import shape_inference

    fp32_proto = onnx.load(fp32_path)
    _, trunk_exits = _collect_trunk_boundaries(fp32_proto, arch)

    fp16_proto = onnx.load(fp16_path)
    onnx.checker.check_model(fp16_proto)
    inferred = shape_inference.infer_shapes(fp16_proto)

    for io_val in list(inferred.graph.input) + list(inferred.graph.output):
        assert io_val.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, (
            f"FP16 ONNX IO {io_val.name} must remain float32, got {io_val.type.tensor_type.elem_type}"
        )

    type_map: Dict[str, int] = {}
    init_types: Dict[str, int] = {}
    for init in inferred.graph.initializer:
        type_map[init.name] = int(init.data_type)
        init_types[init.name] = int(init.data_type)
    for vi in (
        list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    ):
        type_map[vi.name] = int(vi.type.tensor_type.elem_type)

    producer: Dict[str, object] = {}
    for node in inferred.graph.node:
        for o in node.output:
            if o:
                producer[o] = node

    def _cast_to(node) -> int | None:
        if node.op_type != "Cast":
            return None
        for a in node.attribute:
            if a.name == "to":
                return int(a.i)
        return None

    violations: List[str] = []
    visited = 0
    seen: Set[str] = set()
    q = deque(output_names)
    while q:
        tname = q.popleft()
        if tname in seen or tname in trunk_exits:
            continue
        seen.add(tname)
        node = producer.get(tname)
        if node is None:
            continue
        visited += 1
        cto = _cast_to(node)
        if cto == onnx.TensorProto.FLOAT16:
            violations.append(f"{node.name}(Cast->FP16)")
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value" and a.t.data_type == onnx.TensorProto.FLOAT16:
                    violations.append(f"{node.name}(Constant FP16)")
        for out_t in node.output:
            if out_t and type_map.get(out_t) == onnx.TensorProto.FLOAT16:
                violations.append(f"{node.name} output {out_t}(FP16)")
        for in_t in node.input:
            if not in_t:
                continue
            if in_t in init_types and init_types[in_t] == onnx.TensorProto.FLOAT16:
                violations.append(f"{node.name} initializer {in_t}(FP16)")
                continue
            is_boundary_cast = (
                in_t in trunk_exits and cto == onnx.TensorProto.FLOAT
            )
            if not is_boundary_cast and type_map.get(in_t) == onnx.TensorProto.FLOAT16:
                violations.append(f"{node.name} input {in_t}(FP16)")
            if in_t not in trunk_exits and in_t not in seen:
                q.append(in_t)

    if violations:
        raise AssertionError(
            f"FP16 head precision check failed for {fp16_path}: "
            f"found FLOAT16 op/tensor(s) inside FP32 head subgraph: {violations}"
        )
    return {"head_nodes_checked": visited}


def assert_int8_unquantized_graph(
    fp32_expanded_path: str,
    int8_path: str,
    *,
    arch: str = "standard",
    output_names: Tuple[str, ...] = ("policy_logits", "value_mu_logstd", "aux_final_panel"),
    require_trunk_quantized: bool = True,
) -> Dict[str, int]:
    """Traverse the INT8 ONNX graph to verify excluded encoder/projection/head subgraphs are unquantized.

    Checks:
    1. All graph outputs remain float32.
    2. Backward BFS from every output head to the trunk exit boundary contains ZERO quantized ops
       and ZERO INT8/UINT8 initializers (regardless of node renaming).
    3. Forward BFS from model input ``tokens`` to the trunk entry boundary (for ``standard``:
       covers token_proj, token_norm, encoder, pooling, pool_proj, pool_norm) contains ZERO
       quantized ops and ZERO INT8/UINT8 initializers.
    4. Any node matching ``INT8_EXCLUDE_KEYS`` is unquantized.
    5. Optionally asserts the quantizable trunk actually contains quantized ops.
    """
    import onnx

    fp32_proto = onnx.load(fp32_expanded_path)
    int8_proto = onnx.load(int8_path)

    for out_val in int8_proto.graph.output:
        assert out_val.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, (
            f"INT8 ONNX output {out_val.name} must remain float32, got {out_val.type.tensor_type.elem_type}"
        )

    quant_init_types = {onnx.TensorProto.INT8, onnx.TensorProto.UINT8}
    quant_inits = {init.name for init in int8_proto.graph.initializer if init.data_type in quant_init_types}

    producer: Dict[str, object] = {}
    consumers: Dict[str, List[object]] = {}
    for node in int8_proto.graph.node:
        for out_t in node.output:
            if out_t:
                producer[out_t] = node
        for in_t in node.input:
            if in_t:
                consumers.setdefault(in_t, []).append(node)

    def _is_quantized_node(node) -> bool:
        if node.op_type in QUANT_OP_TYPES:
            return True
        if any(in_t in quant_inits for in_t in node.input if in_t):
            return True
        return False

    trunk_entries, trunk_exits = _collect_trunk_boundaries(fp32_proto, arch)

    # 1) Backward traversal from all output heads back to trunk exit tensors.
    head_visited = 0
    q_head_seen: Set[str] = set()
    q_head = deque(output_names)
    violating_head: List[str] = []
    while q_head:
        tname = q_head.popleft()
        if tname in q_head_seen or tname in trunk_exits:
            continue
        q_head_seen.add(tname)
        node = producer.get(tname)
        if node is None:
            continue
        head_visited += 1
        if _is_quantized_node(node):
            violating_head.append(f"{node.name}({node.op_type})")
        for in_t in node.input:
            if in_t and in_t not in trunk_exits and in_t not in q_head_seen:
                q_head.append(in_t)

    if violating_head:
        raise AssertionError(
            f"INT8 graph check failed: quantized node(s) found inside output head subgraph: {violating_head}"
        )

    # 2) Forward traversal from model input through token_proj/encoder/pool_proj up to trunk entry tensors.
    input_visited = 0
    violating_input: List[str] = []
    if arch == "standard":
        q_in_seen: Set[str] = set()
        q_in = deque([inp.name for inp in int8_proto.graph.input])
        while q_in:
            tname = q_in.popleft()
            if tname in q_in_seen or tname in trunk_entries:
                continue
            q_in_seen.add(tname)
            for node in consumers.get(tname, []):
                input_visited += 1
                if _is_quantized_node(node):
                    violating_input.append(f"{node.name}({node.op_type})")
                for out_t in node.output:
                    if out_t and out_t not in trunk_entries and out_t not in q_in_seen:
                        q_in.append(out_t)

    if violating_input:
        raise AssertionError(
            f"INT8 graph check failed: quantized node(s) found inside input/encoder/pool subgraph: {violating_input}"
        )

    # 3) Explicit safety net on excluded name scopes and trunk quantization presence.
    violating_named = [
        f"{n.name}({n.op_type})"
        for n in int8_proto.graph.node
        if any(k in n.name for k in INT8_EXCLUDE_KEYS) and _is_quantized_node(n)
    ]
    if violating_named:
        raise AssertionError(
            f"INT8 graph check failed: excluded-scope node(s) were quantized: {violating_named}"
        )

    total_quant_ops = sum(1 for n in int8_proto.graph.node if n.op_type in QUANT_OP_TYPES)
    if require_trunk_quantized and total_quant_ops == 0:
        raise AssertionError(f"INT8 graph check failed: no quantized ops found in {int8_path}")

    return {
        "head_nodes_checked": head_visited,
        "input_encoder_nodes_checked": input_visited,
        "total_quant_ops": total_quant_ops,
    }


def export_checkpoint(
    ckpt_path: str,
    out_fp32_path: str,
    *,
    arch: str = "standard",
    do_fp16: bool = False,
    do_int8: bool = False,
) -> Dict[str, str]:
    """Export checkpoint to FP32 (+ optional FP16/INT8) with verified metadata and graph checks."""
    import onnx
    import onnxruntime as ort

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if arch == "standard":
        meta_info = infer_ckpt_metadata(ckpt)
        model: torch.nn.Module = UafStandardNet(**meta_info["arch_config"])
        num_tokens = int(meta_info["num_tokens"])
        has_afterstate = bool(meta_info["has_afterstate"])
        aux_mode = str(meta_info["aux_mode"])
    else:
        meta_info = infer_ckpt_metadata(ckpt)
        if int(meta_info["num_tokens"]) != V1_NUM_TOKENS:
            raise ValueError(
                f"--arch lite only supports 12-token legacy checkpoints, got num_tokens={meta_info['num_tokens']}"
            )
        model = UafLiteMlpNet()
        num_tokens = V1_NUM_TOKENS
        has_afterstate = False
        aux_mode = "absolute"

    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.eval()
    expected_metadata = build_onnx_metadata(num_tokens, has_afterstate, aux_mode)
    print(
        f"Loaded {arch} ({count_parameters(model):,} params, metadata={expected_metadata}) from {ckpt_path}"
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_fp32_path)), exist_ok=True)
    dummy = torch.randn(4, num_tokens, TOKEN_DIM, dtype=torch.float32)
    out_names = _output_names_for_afterstate(has_afterstate)

    export_kwargs = {
        "input_names": ["tokens"],
        "output_names": list(out_names),
        "dynamic_axes": {
            "tokens": {0: "batch"},
            **{name: {0: "batch"} for name in out_names},
        },
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, out_fp32_path, **export_kwargs)
    write_onnx_metadata(out_fp32_path, expected_metadata)
    onnx.checker.check_model(onnx.load(out_fp32_path))
    assert_ort_metadata(out_fp32_path, expected_metadata)
    print(f"Exported FP32 ONNX -> {out_fp32_path}")

    outputs: Dict[str, str] = {"fp32": out_fp32_path}
    stem, _ = os.path.splitext(out_fp32_path)
    fp16_path = f"{stem}_fp16.onnx"
    int8_path = f"{stem}_int8.onnx"

    if do_fp16:
        from onnxconverter_common import float16

        m_fp32 = onnx.load(out_fp32_path)
        _materialize_initializer_identities(m_fp32)
        cast_float_nodes = [
            n.name
            for n in m_fp32.graph.node
            if n.op_type == "Cast"
            and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in n.attribute)
        ]
        head_node_names = sorted(_collect_head_node_names(m_fp32, arch, out_names))
        op_block_list = sorted(
            set(float16.DEFAULT_OP_BLOCK_LIST)
            | {"LayerNormalization", "Softmax", "ReduceMean", "Pow", "Sqrt", "Erf", "Sigmoid"}
        )
        m_fp16 = float16.convert_float_to_float16(
            m_fp32,
            keep_io_types=True,
            op_block_list=op_block_list,
            node_block_list=sorted(set(cast_float_nodes) | set(head_node_names)),
        )
        pruned_casts = _eliminate_fp16_head_roundtrip_casts(m_fp16, out_names)
        for io_val in list(m_fp16.graph.input) + list(m_fp16.graph.output):
            assert io_val.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, (
                f"FP16 ONNX IO {io_val.name} must remain float32, got {io_val.type.tensor_type.elem_type}"
            )
        m_fp16 = onnx.shape_inference.infer_shapes(m_fp16)
        onnx.checker.check_model(m_fp16)
        onnx.save(m_fp16, fp16_path)
        # Re-write metadata AFTER FP16 conversion (converters may drop metadata_props).
        write_onnx_metadata(fp16_path, expected_metadata)
        assert_ort_metadata(fp16_path, expected_metadata)
        fp16_gstats = assert_fp16_heads_fp32_graph(
            out_fp32_path, fp16_path, arch=arch, output_names=out_names
        )
        outputs["fp16"] = fp16_path
        print(
            f"Exported FP16 ONNX (blocked {len(head_node_names)} head nodes, "
            f"pruned {pruned_casts} roundtrip casts, fp32_check={fp16_gstats}) -> {fp16_path}"
        )

    if do_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        with tempfile.TemporaryDirectory() as tmpdir:
            expanded_path = os.path.join(tmpdir, "expanded_nogemm.onnx")
            node_names = _expand_gemm_to_matmul_add(out_fp32_path, expanded_path)
            int8_exclude = [name for name in node_names if any(key in name for key in INT8_EXCLUDE_KEYS)]
            quantize_dynamic(
                expanded_path,
                int8_path,
                weight_type=QuantType.QInt8,
                per_channel=True,
                nodes_to_exclude=int8_exclude,
            )
            # Re-write metadata AFTER quantize_dynamic (ORT quantizer can strip metadata_props).
            write_onnx_metadata(int8_path, expected_metadata)
            assert_ort_metadata(int8_path, expected_metadata)
            gstats = assert_int8_unquantized_graph(
                expanded_path, int8_path, arch=arch, output_names=out_names
            )
        outputs["int8"] = int8_path
        print(
            f"Exported INT8 ONNX (excluded {len(int8_exclude)} nodes, graph_check={gstats}) -> {int8_path}"
        )

    # Mandatory ORT numerical + metadata verification (is_afterstate=0/1 when enabled + -1.0 sentinel inputs).
    verify_onnx_in_ort(
        out_fp32_path,
        model,
        "FP32",
        num_tokens=num_tokens,
        batch_sizes=(1, 4, 16),
        max_diff_limit=1e-4,
        provider="CPUExecutionProvider",
        expected_metadata=expected_metadata,
        has_afterstate=has_afterstate,
    )
    if do_fp16:
        verify_onnx_in_ort(
            fp16_path,
            model,
            "FP16",
            num_tokens=num_tokens,
            batch_sizes=(1, 4, 16),
            max_diff_limit=FP16_POLICY_MAX_ABS_FLOOR,
            mean_diff_limit=2e-3,
            head_max_diff_limits=FP16_HEAD_MAX_LIMITS,
            policy_rel_max_limit=FP16_POLICY_MAX_REL_LIMIT,
            policy_mean_diff_limit=FP16_POLICY_MEAN_ABS_LIMIT,
            policy_kl_limit=FP16_POLICY_KL_LIMIT,
            provider="CPUExecutionProvider",
            expected_metadata=expected_metadata,
            has_afterstate=has_afterstate,
        )
    if do_int8:
        verify_onnx_in_ort(
            int8_path,
            model,
            "INT8",
            num_tokens=num_tokens,
            batch_sizes=(1, 4, 16),
            max_diff_limit=None,
            provider="CPUExecutionProvider",
            expected_metadata=expected_metadata,
            has_afterstate=has_afterstate,
        )

    if "DmlExecutionProvider" in ort.get_available_providers():
        verify_onnx_in_ort(
            out_fp32_path,
            model,
            "FP32",
            num_tokens=num_tokens,
            batch_sizes=(1, 4, 16),
            max_diff_limit=1e-4,
            provider="DmlExecutionProvider",
            expected_metadata=expected_metadata,
            has_afterstate=has_afterstate,
        )
        if do_fp16:
            verify_onnx_in_ort(
                fp16_path,
                model,
                "FP16",
                num_tokens=num_tokens,
                batch_sizes=(1, 4, 16),
                max_diff_limit=FP16_POLICY_MAX_ABS_FLOOR,
                mean_diff_limit=3.5e-3,
                head_max_diff_limits=FP16_HEAD_MAX_LIMITS,
                policy_rel_max_limit=FP16_POLICY_MAX_REL_LIMIT,
                policy_mean_diff_limit=FP16_POLICY_MEAN_ABS_LIMIT,
                policy_kl_limit=FP16_POLICY_KL_LIMIT,
                provider="DmlExecutionProvider",
                expected_metadata=expected_metadata,
                has_afterstate=has_afterstate,
            )

    if "CUDAExecutionProvider" in ort.get_available_providers():
        verify_onnx_in_ort(
            out_fp32_path,
            model,
            "FP32",
            num_tokens=num_tokens,
            batch_sizes=(1, 4, 16),
            max_diff_limit=1e-4,
            provider="CUDAExecutionProvider",
            cuda_use_tf32=False,
            expected_metadata=expected_metadata,
            has_afterstate=has_afterstate,
        )
        if do_fp16:
            verify_onnx_in_ort(
                fp16_path,
                model,
                "FP16",
                num_tokens=num_tokens,
                batch_sizes=(1, 4, 16),
                max_diff_limit=FP16_POLICY_MAX_ABS_FLOOR,
                mean_diff_limit=3.5e-3,
                head_max_diff_limits=FP16_HEAD_MAX_LIMITS,
                policy_rel_max_limit=FP16_POLICY_MAX_REL_LIMIT,
                policy_mean_diff_limit=FP16_POLICY_MEAN_ABS_LIMIT,
                policy_kl_limit=FP16_POLICY_KL_LIMIT,
                provider="CUDAExecutionProvider",
                cuda_use_tf32=False,
                expected_metadata=expected_metadata,
                has_afterstate=has_afterstate,
            )

    return outputs


def main() -> None:
    ap = argparse.ArgumentParser(description="Export UAF neural network checkpoints to ONNX")
    ap.add_argument("--arch", choices=["standard", "lite"], default="standard")
    ap.add_argument("--ckpt", required=True, help="PyTorch checkpoint path (.pt)")
    ap.add_argument("--out", required=True, help="Output FP32 ONNX path")
    ap.add_argument("--fp16", action="store_true", help="Also convert/export FP16 ONNX model (fail non-zero on error)")
    ap.add_argument("--int8", action="store_true", help="Also run dynamic INT8 quantization (fail non-zero on error)")
    args = ap.parse_args()

    export_checkpoint(
        args.ckpt,
        args.out,
        arch=args.arch,
        do_fp16=args.fp16,
        do_int8=args.int8,
    )


if __name__ == "__main__":
    main()
