# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FP8 (e4m3, rowwise-dynamic) grouped GEMM for MoE experts on Hopper (sm90).

torchao's ``fp8_grouped_mm`` autograd provides the math (dynamic rowwise/colwise
e4m3 quantization + ``torch._scaled_grouped_mm``), but its Triton quant kernels
fail to compile with Triton 3.9 (``triton_fp8_rowwise_3d_transpose_rhs`` raises
"too many indices for tensor of rank 0"). This module monkeypatches the four
kernels with torch-native equivalents whose semantics were verified numerically
against bf16 references on H200 (rel err ~3%, expected for e4m3):

- forward A / grad-output quant: rowwise along K, scales (M, 1) = absmax/448
- forward B quant: colwise along K of (E, K, N), scales (E, 1, N)
- dgrad B quant: (E, N, K) colwise along K, scales returned as (E, 1, N)
- wgrad: per-group colwise quant-scales, flattened (E*N) / (E*K) group-major

Scale convention note: the patches emit QUANT scales (448/absmax) — matching
the Triton originals — and torchao's autograd ``.reciprocal()`` calls recover
the dequant scales that ``torch._scaled_grouped_mm`` multiplies by. Do NOT
change the kernels to emit dequant scales directly: the reciprocal calls would
then invert the wrong quantity and all three GEMMs go silently wrong.

Scope: routed experts only (w13/w2, ~95% of model FLOPs). Attention and lm_head
stay bf16. Token groups are padded to 16 by the TorchAOTokenDispatcher
(``pad_multiple=16``) as required by FP8 grouped GEMM; the GEMM itself runs
with ``pad_token_groups_for_grouped_mm=False`` (torchao asserts padding happens
in the dispatcher).
"""

import torch
from torchao.prototype.moe_training.config import Float8TrainingOpConfig
from torchao.prototype.moe_training.utils import _quantize_then_scaled_grouped_mm

from torchtitan.config.transform.converter import ModelConfigConverter
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.quantization.utils import swap_token_dispatcher

_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_patched = False


def _col_major_3d(x: torch.Tensor) -> torch.Tensor:
    """(E, K, N) logical with strides (K*N, 1, K)."""
    return x.transpose(1, 2).contiguous().transpose(1, 2)
import os as _os

# instrumentation is OFF by default: each check forces two D2H syncs per quant
# call (~1100+/step), which distorts any timing. Set FP8_H200_DEBUG=1 to enable.
_DEBUG = _os.environ.get("FP8_H200_DEBUG") == "1"
_dbg_count = 0


def _dbg_check(tag, data, scales, extra=""):
    global _dbg_count
    if not _DEBUG or _dbg_count >= 8:
        return
    if not torch.isfinite(data).all() or not torch.isfinite(scales).all():
        _dbg_count += 1
        bad_d = int((~torch.isfinite(data)).sum())
        bad_s = int((~torch.isfinite(scales)).sum())
        print(
            f"FP8DBG {tag}: nonfinite data={bad_d} scales={bad_s} "
            f"data_absmax={float(data.float().abs().max()) if data.numel() else 0.0} "
            f"scales_absmax={float(scales.abs().max())} {extra}",
            flush=True,
        )


# absmax floor: with a 1e-12 floor, a near-zero group column yields scales up to
# 4.5e14; the fp8-subnormal quantization error at that scale, amplified by the
# s_g*s_a product, overflows fp32 in the wgrad accumulation (observed as NaN
# w13 grads in layers with dead expert columns). 1e-6 keeps scales <= 4.5e8;
# columns with absmax < 1e-6 have negligible true wgrad contribution.
_ABSMAX_FLOOR = 1e-6


def _qs(scales_deq: torch.Tensor) -> torch.Tensor:
    """Dequant scale (absmax/448) -> quant scale (448/absmax).

    torchao's autograd calls ``.reciprocal()`` on kernel-emitted scales, so the
    patches emit quant-scales and the reciprocal recovers the dequant scale
    verified numerically against bf16 references."""
    return (1.0 / scales_deq).float()


def _tn_rowwise_2d(hp, output_dtype, round_scales_to_power_of_2=False):
    """Rowwise quant along last dim: (M, K) -> fp8 (M, K), quant-scales (M, 1)."""
    deq = (hp.abs().amax(dim=1, keepdim=True).clamp(min=_ABSMAX_FLOOR) / _FP8_MAX).float()
    data = (hp / deq).to(output_dtype)
    _dbg_check('rowwise_2d', data, _qs(deq))
    return data, _qs(deq)


def _tn_colwise_3d(hp, output_dtype, round_scales_to_power_of_2=False):
    """Colwise quant along dim 1: (E, K, N) -> fp8 col-major, quant-scales (E, 1, N)."""
    deq = (hp.abs().amax(dim=1, keepdim=True).clamp(min=_ABSMAX_FLOOR) / _FP8_MAX).float()
    data = _col_major_3d((hp / deq).to(output_dtype))
    _dbg_check('colwise_3d', data, _qs(deq))
    return data, _qs(deq)


def _tn_rowwise_3d_transpose_rhs(hp, output_dtype, round_scales_to_power_of_2=False):
    """(E, K, N) -> B2=(E, N, K) fp8 (strides (N*K, 1, N)), rowwise-quantized
    along N, quant-scales (E, K) - torch's dgrad rowwise-b convention (scale per
    output column k of grad_A = grad_output @ B)."""
    b2 = hp.transpose(1, 2)
    deq = (b2.abs().amax(dim=1, keepdim=True).clamp(min=_ABSMAX_FLOOR) / _FP8_MAX).float()  # (E,1,K)
    data = (b2 / deq).to(output_dtype)
    data = data.transpose(1, 2).contiguous().transpose(1, 2)
    _dbg_check('rw3d_rhs', data, _qs(deq).squeeze(1))
    return data, _qs(deq).squeeze(1)


def _tn_per_group_colwise_dual(
    grad_out, act, group_end_offsets, output_dtype, round_scales_to_power_of_2=False
):
    """Per-group colwise quant of grad_out (M, N) and act (M, K).

    Returns (grad_out col-major fp8, g_scales (E*N,), act col-major fp8,
    a_scales (E*K,)) — flattened per-group scale vectors in E-major order, as
    required by the 2Dx2D ``torch._scaled_grouped_mm`` wgrad call.
    """
    m = grad_out.shape[0]
    device = grad_out.device
    # searchsorted keeps this sync-free (a per-group slice loop would cost one
    # D2H sync per group; zero-size groups own no rows so the clamp is safe)
    gid = torch.searchsorted(
        group_end_offsets, torch.arange(m, device=device), right=True
    ).clamp(max=group_end_offsets.numel() - 1)
    n, k = grad_out.shape[1], act.shape[1]

    g_scales = torch.zeros(
        group_end_offsets.numel(), n, device=device, dtype=torch.float32
    )
    g_scales.scatter_reduce_(
        0,
        gid[:, None].expand(m, n),
        grad_out.detach().abs().float(),
        reduce="amax",
        include_self=True,
    ).clamp_(min=1e-6).div_(_FP8_MAX)
    a_scales = torch.zeros(
        group_end_offsets.numel(), k, device=device, dtype=torch.float32
    )
    a_scales.scatter_reduce_(
        0,
        gid[:, None].expand(m, k),
        act.detach().abs().float(),
        reduce="amax",
        include_self=True,
    ).clamp_(min=1e-6).div_(_FP8_MAX)

    g_data = (grad_out / g_scales[gid]).to(output_dtype)
    a_data = (act / a_scales[gid]).to(output_dtype)
    # (M, N)/(M, K) col-major: strides (1, N)/(1, K)
    g_data = g_data.t().contiguous().t()
    a_data = a_data.t().contiguous().t()
    _dbg_check('dual_g', g_data, _qs(g_scales))
    _dbg_check('dual_a', a_data, _qs(a_scales))
    return (
        g_data,
        _qs(g_scales).flatten().contiguous(),
        a_data,
        _qs(a_scales).flatten().contiguous(),
    )


def install_torch_native_fp8_kernels() -> None:
    """Replace torchao's broken-on-Triton-3.9 quant kernels with torch-native
    equivalents (verified on H200: rel err ~3% vs bf16, typical e4m3)."""
    global _patched
    if _patched:
        return
    import torchao.prototype.moe_training.fp8_grouped_mm as fp8_gmm

    fp8_gmm.triton_fp8_rowwise_2d_scale_and_cast = _tn_rowwise_2d
    fp8_gmm.triton_fp8_colwise_3d_scale_and_cast = _tn_colwise_3d
    fp8_gmm.triton_fp8_rowwise_3d_transpose_rhs = _tn_rowwise_3d_transpose_rhs
    fp8_gmm.triton_fp8_per_group_colwise_scales_dual = _tn_per_group_colwise_dual
    print("FP8DBG kernels installed", flush=True)

    _orig_mm = torch._scaled_grouped_mm
    _mm_calls = {"n": 0}

    def _checked_mm(mat_a, mat_b, scale_a, scale_b, offs=None, **kw):
        out = _orig_mm(mat_a, mat_b, scale_a, scale_b, offs, **kw)
        _mm_calls["n"] += 1
        if not _DEBUG:
            return out
        if _mm_calls["n"] <= 2:
            print(
                f"MMDBG wrapper active call#{_mm_calls['n']} out={tuple(out.shape)} "
                f"finite={torch.isfinite(out).all().item()}",
                flush=True,
            )
        if _mm_calls["n"] <= 500 and not torch.isfinite(out).all():
            bad = int((~torch.isfinite(out)).sum())
            print(
                f"MMDBG call#{_mm_calls['n']}: out={tuple(out.shape)} nonfinite={bad} "
                f"a={tuple(mat_a.shape)}/{tuple(mat_a.stride())} "
                f"b={tuple(mat_b.shape)}/{tuple(mat_b.stride())} "
                f"sa={tuple(scale_a.shape)} sb={tuple(scale_b.shape)} "
                f"sa_max={float(scale_a.abs().max())} sb_max={float(scale_b.abs().max())}",
                flush=True,
            )
        return out

    torch._scaled_grouped_mm = _checked_mm
    _patched = True


_fp8_grouped_linear_cache: dict[type, type] = {}


def _get_fp8_grouped_linear_cls(parent_cls: type) -> type:
    """FP8-quantized subclass of a GroupedLinear (mirrors the MXFP8 factory)."""
    if parent_cls in _fp8_grouped_linear_cache:
        return _fp8_grouped_linear_cache[parent_cls]

    install_torch_native_fp8_kernels()
    parent_config_cls = parent_cls.Config

    class FP8GroupedLinear(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[misc]
            pass

        def __init__(self, config: Config):
            super().__init__(config)
            self._fp8_op_config = Float8TrainingOpConfig()

        def _grouped_mm(self, *, input_RI, weight_EOI, offsets_E):
            return _quantize_then_scaled_grouped_mm(
                input_RI,
                weight_EOI.bfloat16().transpose(-2, -1),
                config=self._fp8_op_config,
                offs=offsets_E,
            )

    FP8GroupedLinear.__name__ = f"FP8{parent_cls.__name__}"
    FP8GroupedLinear.__qualname__ = f"FP8{parent_cls.__name__}"
    _fp8_grouped_linear_cache[parent_cls] = FP8GroupedLinear
    return FP8GroupedLinear


from dataclasses import dataclass, fields  # noqa: E402


@dataclass(kw_only=True, slots=True)
class FP8GroupedLinearConverter(ModelConfigConverter):
    """Swap routed-expert grouped GEMMs to dynamic rowwise FP8 (e4m3)."""

    pad_multiple: int = 16

    @dataclass(kw_only=True, slots=True)
    class Config(ModelConfigConverter.Config):
        pad_multiple: int = 16

    def __init__(self, config: "FP8GroupedLinearConverter.Config"):
        self.config = config
        try:
            import torchao  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "FP8 grouped GEMM needs torchao (nightly):\n"
                "    USE_CPP=0 pip install --upgrade --pre torchao "
                "--index-url https://download.pytorch.org/whl/nightly/cu130\n"
            ) from e

    def convert(self, model_config):
        print("FP8DBG converter running", flush=True)
        routed_configs: dict[int, RoutedExperts.Config] = {}
        for _fqn, config, parent, attr in model_config.traverse(GroupedLinear.Config):
            if not isinstance(parent, RoutedExperts.Config):
                raise ValueError("GroupedLinear must be owned by RoutedExperts")
            routed_configs[id(parent)] = parent
            base_module_cls = type(config)._owner
            quantized_cls = _get_fp8_grouped_linear_cls(base_module_cls)
            config_cls = quantized_cls.Config
            new_config = config_cls(
                **{f.name: getattr(config, f.name) for f in fields(config)},
            )
            setattr(parent, attr, new_config)

        for routed_config in routed_configs.values():
            swap_token_dispatcher(routed_config, self.config.pad_multiple)
        return model_config
