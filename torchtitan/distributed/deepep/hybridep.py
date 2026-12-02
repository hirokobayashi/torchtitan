# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
HybridEP: Expert Parallel Communication for GB200 NVLink72 Systems.

Provides efficient token dispatch/combine for MoE training via TMA-optimized all-to-all.

Configuration (via HybridEPTokenDispatcher.Config):
    non_blocking_capacity_factor: float | None
        None = blocking mode (default).  HybridEP calls cudaStreamSynchronize
        after dispatch and computes the exact num_permuted_tokens on the host.
        float in (0, 1] = non-blocking mode; num_permuted_tokens is estimated as
        num_tokens * ep_size *
        min(num_local_experts, top_k) * capacity_factor, aligned for MXFP8.
        See _num_permuted_tokens_for_non_blocking().
"""

import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl

# CustomClassBase (opaque types flowing through torch.compile graphs) is a
# torch 2.15 feature; torch 2.13 (nemo:26.08 on GB200) lacks it.
try:
    from torch._library.opaque_object import CustomClassBase, register_opaque_type

    _HAS_OPAQUE = True
except ImportError:
    _HAS_OPAQUE = False
    CustomClassBase = object

    def register_opaque_type(*args, **kwargs):  # type: ignore[misc]
        return None

logger = logging.getLogger(__name__)


_buffer: Any = None  # Global buffer instance
# Sticky "a non-blocking dispatch dropped tokens" flag; see _record_over_budget.
_over_budget: torch.Tensor | None = None


class DispatchHandle(CustomClassBase):
    """Opaque wrapper for HybridEP dispatch handle.

    Wraps the deep_ep dispatch handle as an opaque type so it can be returned
    from custom ops and flow through the torch.compile graph, eliminating
    the need for a global handle cache.
    """

    def __init__(self, value=None):
        self.value = value

    def __eq__(self, other):
        if not isinstance(other, DispatchHandle):
            return False
        return self.value is other.value

    def __hash__(self):
        if self.value is None:
            return 0
        try:
            return hash(self.value)
        except TypeError:
            return id(self.value)

    def __fx_repr__(self):
        return "DispatchHandle()", {"DispatchHandle": DispatchHandle}


if _HAS_OPAQUE:
    register_opaque_type(DispatchHandle, typ="reference")


@dataclass
class DispatchState:
    """State from dispatch needed for combine.

    Attributes:
        handle: Opaque dispatch handle wrapping the deep_ep handle.
        permuted_scores: Routing scores applied to expert outputs in combine.
        num_tokens: Original input token count (for combine fake shape inference).
    """

    handle: DispatchHandle
    permuted_scores: torch.Tensor | None = None
    num_tokens: int = 0


def _num_permuted_tokens_for_non_blocking(
    num_tokens: int,
    ep_size: int,
    num_local_experts: int,
    top_k: int,
    moe_expert_capacity_factor: float,
    pad_multiple: int | None = None,
) -> int:
    """Pre-allocated output buffer size for non-blocking dispatch.

    Formula: num_tokens * ep_size *
    min(num_local_experts, top_k) * capacity_factor, aligned to pad_multiple
    if set.

    capacity_factor=1.0 sizes for the worst case (every token routed to
    every local expert) — no tokens are dropped but memory usage is highest.
    Values < 1.0 reduce memory at the cost of potentially dropping tokens
    when the permuted offset exceeds the buffer capacity.  With forced load
    balancing (e.g. routing_algo="round_robin"), token distribution across experts
    is roughly uniform, so values < 1.0 are safe in practice.
    """
    n = int(
        num_tokens
        * ep_size
        * min(num_local_experts, top_k)
        * moe_expert_capacity_factor
    )
    if pad_multiple is not None:
        n = ((n + pad_multiple - 1) // pad_multiple) * pad_multiple
    return n


# Custom op registration for torch.compile and SAC compatibility
#
# torch 2.13 (nemo:26.08 on GB200) has no opaque-object custom-op support
# (torch._library.opaque_object.CustomClassBase is 2.15+), so the dispatch op
# cannot return a DispatchHandle there. Fallback for 2.13: return only the
# tensors from the op and stash the raw deep_ep handle in _LAST_HANDLE
# (per-rank sequential dispatch->combine pairing makes this safe). The
# combine/bwd ops read _LAST_HANDLE instead of a handle argument, and
# dispatch_tokens/combine_tokens build the DispatchState from the stash.
_LAST_HANDLE: Any = None


def _dispatch_body(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    ep_size: int,
    group_name: str,
    non_blocking: bool = False,
    moe_expert_capacity_factor: float | None = None,
    pad_multiple: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
    """Shared dispatch logic for both op variants.

    Returns (hidden, scores, tokens_per_expert, raw_handle); the raw deep_ep
    handle is also stashed in _LAST_HANDLE for the 2.13 combine/bwd ops.
    """
    global _buffer, _LAST_HANDLE
    # pyrefly: ignore [bad-argument-type]
    group = dist.distributed_c10d._resolve_process_group(group_name)
    assert _buffer is not None, "HybridEP buffer must be initialized before dispatch"
    assert _buffer.group == group
    assert x.shape[0] <= _buffer.configurer.buffer_config.max_num_of_tokens_per_rank
    num_local_experts = num_experts // ep_size

    from deep_ep.hybrid_ep_buffer import indices_to_map

    routing_map, probs = indices_to_map(
        topk_idx, topk_weights.float(), x.shape[0], num_experts
    )

    num_permuted_tokens = None
    if non_blocking:
        assert (
            moe_expert_capacity_factor is not None
        ), "moe_expert_capacity_factor is required for non_blocking dispatch"
        num_permuted_tokens = _num_permuted_tokens_for_non_blocking(
            x.shape[0],
            ep_size,
            num_local_experts,
            topk_idx.shape[1],
            moe_expert_capacity_factor,  # pyrefly: ignore [bad-argument-type]
            pad_multiple=pad_multiple,
        )

    hidden, scores, _, tokens_per_expert, handle = _buffer.dispatch_with_permute(
        hidden=x,
        routing_map=routing_map,
        probs=probs,
        scaling_factor=None,
        num_of_experts_per_rank=num_local_experts,
        pad_multiple=pad_multiple,
        num_permuted_tokens=num_permuted_tokens,
        non_blocking=non_blocking,
    )

    # NOTE: In non_blocking mode, overflow_flag lives on GPU so checking it
    # (.item()) would force cudaStreamSynchronize, defeating the purpose.
    # Overflow is governed by num_permuted_tokens (the output buffer capacity
    # for the fused permute kernel) — tokens whose permuted offset exceeds
    # that limit are silently dropped.  Correct sizing of num_permuted_tokens
    # via _num_permuted_tokens_for_non_blocking is therefore critical:
    # capacity_factor=1.0 → worst-case sizing, no drops, most memory;
    # capacity_factor<1.0 → less memory, but tokens may be dropped.
    # The flag is accumulated on device instead, for reading after the step.
    if non_blocking:
        _record_over_budget(handle[-1])
    _LAST_HANDLE = handle

    if scores is None:
        scores = torch.empty(0, device=x.device, dtype=torch.float32)
    if tokens_per_expert.device != x.device:
        tokens_per_expert = tokens_per_expert.to(x.device)

    return hidden, scores, tokens_per_expert, handle


def _combine_body(
    x: torch.Tensor,
    handle: Any,
    pad_multiple: int | None = None,
) -> torch.Tensor:
    """CUDA combine: reverse dispatch permutation via the deep_ep handle."""
    global _buffer
    if _buffer is None:
        raise RuntimeError("HybridEP buffer not initialized.")

    combined, _ = _buffer.combine_with_unpermute(hidden=x, handle=handle)
    return combined


def _dispatch_bwd_body(
    grad_combined: torch.Tensor,
    handle: Any,
    num_permuted_tokens: int,
    pad_multiple: int | None = None,
) -> torch.Tensor:
    """Backward of combine: scatter gradients via dispatch_with_permute."""
    global _buffer
    if _buffer is None:
        raise RuntimeError("HybridEP buffer not initialized.")

    grad_x, _, _, _, _ = _buffer.dispatch_with_permute(
        hidden=grad_combined,
        scaling_factor=None,
        handle=handle,
        num_permuted_tokens=num_permuted_tokens,
        pad_multiple=pad_multiple,
    )
    return grad_x


def _combine_bwd_body(
    grad_hidden: torch.Tensor,
    grad_scores: torch.Tensor,
    handle: Any,
    num_tokens: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward of dispatch: gather gradients via combine_with_unpermute."""
    global _buffer
    if _buffer is None:
        raise RuntimeError("HybridEP buffer not initialized.")

    grad_x, grad_probs_dense = _buffer.combine_with_unpermute(
        hidden=grad_hidden,
        probs=grad_scores if grad_scores.numel() > 0 else None,
        handle=handle,
    )
    if grad_probs_dense is None:
        grad_probs_dense = torch.empty(
            0, device=grad_hidden.device, dtype=torch.float32
        )
    return grad_x, grad_probs_dense


if _HAS_OPAQUE:

    @torch.library.custom_op("hybridep::dispatch", mutates_args=(), device_types="cuda")
    def _dispatch_impl(
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        ep_size: int,
        group_name: str,
        non_blocking: bool = False,
        moe_expert_capacity_factor: float | None = None,
        pad_multiple: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, DispatchHandle]:
        hidden, scores, tpe, handle = _dispatch_body(
            x, topk_idx, topk_weights, num_experts, ep_size, group_name,
            non_blocking, moe_expert_capacity_factor, pad_multiple,
        )
        return hidden, scores, tpe, DispatchHandle(value=handle)

    @torch.library.custom_op("hybridep::combine", mutates_args=(), device_types="cuda")
    def _combine_impl(
        x: torch.Tensor,
        handle: DispatchHandle,
        num_tokens: int,
        pad_multiple: int | None = None,
    ) -> torch.Tensor:
        del num_tokens
        return _combine_body(x, handle.value, pad_multiple)

    @torch.library.custom_op(
        "hybridep::dispatch_bwd", mutates_args=(), device_types="cuda"
    )
    def _dispatch_bwd_impl(
        grad_combined: torch.Tensor,
        handle: DispatchHandle,
        num_permuted_tokens: int,
        pad_multiple: int | None = None,
    ) -> torch.Tensor:
        return _dispatch_bwd_body(
            grad_combined, handle.value, num_permuted_tokens, pad_multiple
        )

    @torch.library.custom_op(
        "hybridep::combine_bwd", mutates_args=(), device_types="cuda"
    )
    def _combine_bwd_impl(
        grad_hidden: torch.Tensor,
        grad_scores: torch.Tensor,
        handle: DispatchHandle,
        num_tokens: int,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _combine_bwd_body(
            grad_hidden, grad_scores, handle.value, num_tokens, num_experts
        )

    @_dispatch_impl.register_fake
    def _dispatch_fake(
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        ep_size: int,
        group_name: str,
        non_blocking: bool = False,
        moe_expert_capacity_factor: float | None = None,
        pad_multiple: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, DispatchHandle]:
        """Fake dispatch for torch.compile tracing."""
        num_local_experts = num_experts // ep_size
        if non_blocking:
            out_tokens = _num_permuted_tokens_for_non_blocking(
                x.shape[0],
                ep_size,
                num_local_experts,
                topk_idx.shape[1],
                moe_expert_capacity_factor,  # pyrefly: ignore [bad-argument-type]
                pad_multiple=pad_multiple,
            )
        else:
            out_tokens = x.shape[0]
        hidden = x.new_empty(out_tokens, x.shape[1])
        scores = x.new_empty(out_tokens, dtype=torch.float32)
        tpe = x.new_empty(num_local_experts, dtype=torch.int64)
        return hidden, scores, tpe, DispatchHandle()

    @_combine_impl.register_fake
    def _combine_fake(
        x: torch.Tensor,
        handle: DispatchHandle,
        num_tokens: int,
        pad_multiple: int | None = None,
    ) -> torch.Tensor:
        return x.new_empty(num_tokens, x.shape[1])

    @_dispatch_bwd_impl.register_fake
    def _dispatch_bwd_fake(
        grad_combined: torch.Tensor,
        handle: DispatchHandle,
        num_permuted_tokens: int,
        pad_multiple: int | None = None,
    ) -> torch.Tensor:
        """Fake dispatch_bwd for torch.compile tracing."""
        return grad_combined.new_empty(num_permuted_tokens, grad_combined.shape[1])

    @_combine_bwd_impl.register_fake
    def _combine_bwd_fake(
        grad_hidden: torch.Tensor,
        grad_scores: torch.Tensor,
        handle: DispatchHandle,
        num_tokens: int,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fake combine_bwd for torch.compile tracing."""
        hidden_dim = grad_hidden.shape[1]
        grad_x = grad_hidden.new_empty(num_tokens, hidden_dim)
        if grad_scores.numel() > 0:
            grad_probs_dense = grad_hidden.new_empty(
                num_tokens, num_experts, dtype=torch.float32
            )
        else:
            grad_probs_dense = grad_hidden.new_empty(0, dtype=torch.float32)
        return grad_x, grad_probs_dense

else:

    @torch.library.custom_op("hybridep::dispatch", mutates_args=(), device_types="cuda")
    def _dispatch_impl(
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        ep_size: int,
        group_name: str,
        non_blocking: bool = False,
        moe_expert_capacity_factor: float | None = None,
        pad_multiple: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """torch 2.13 variant: 3-tensor return; raw handle in _LAST_HANDLE."""
        hidden, scores, tpe, _ = _dispatch_body(
            x, topk_idx, topk_weights, num_experts, ep_size, group_name,
            non_blocking, moe_expert_capacity_factor, pad_multiple,
        )
        return hidden, scores, tpe

    @torch.library.custom_op("hybridep::combine", mutates_args=(), device_types="cuda")
    def _combine_impl(
        x: torch.Tensor,
        num_tokens: int,
        pad_multiple: int | None = None,
    ) -> torch.Tensor:
        del num_tokens
        assert _LAST_HANDLE is not None, "combine before dispatch"
        return _combine_body(x, _LAST_HANDLE, pad_multiple)

    @torch.library.custom_op(
        "hybridep::dispatch_bwd", mutates_args=(), device_types="cuda"
    )
    def _dispatch_bwd_impl(
        grad_combined: torch.Tensor,
        num_permuted_tokens: int,
        pad_multiple: int | None = None,
    ) -> torch.Tensor:
        assert _LAST_HANDLE is not None, "dispatch_bwd before dispatch"
        return _dispatch_bwd_body(
            grad_combined, _LAST_HANDLE, num_permuted_tokens, pad_multiple
        )

    @torch.library.custom_op(
        "hybridep::combine_bwd", mutates_args=(), device_types="cuda"
    )
    def _combine_bwd_impl(
        grad_hidden: torch.Tensor,
        grad_scores: torch.Tensor,
        num_tokens: int,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert _LAST_HANDLE is not None, "combine_bwd before dispatch"
        return _combine_bwd_body(
            grad_hidden, grad_scores, _LAST_HANDLE, num_tokens, num_experts
        )


# Backward plumbing: on 2.15 the custom ops carry DispatchHandle through
# autograd via register_autograd; on 2.13 the handle lives in _LAST_HANDLE, so
# the eager autograd Functions below capture it at forward time instead.
if _HAS_OPAQUE:

    def _dispatch_backward(ctx, grad_hidden, grad_scores, grad_tpe, grad_handle):
        """Backward: gather gradients via combine_bwd op."""
        if grad_hidden is None:
            return None, None, None, None, None, None, None, None, None

        (topk_idx,) = ctx.saved_tensors
        num_tokens = topk_idx.shape[0]

        grad_x, grad_probs_dense = torch.ops.hybridep.combine_bwd(
            grad_hidden, grad_scores, ctx.dispatch_handle, num_tokens, ctx.num_experts
        )
        grad_x = grad_x.to(ctx.input_dtype)

        grad_weights = (
            grad_probs_dense.gather(dim=1, index=topk_idx)
            if grad_probs_dense.numel() > 0
            else None
        )
        # Gradients for: x, topk_idx, topk_weights, num_experts, ep_size, group,
        #                non_blocking, moe_expert_capacity_factor, pad_multiple
        return grad_x, None, grad_weights, None, None, None, None, None, None

    def _dispatch_setup_context(ctx, inputs, output):
        """Save context for dispatch backward."""
        x, topk_idx, _, num_experts, _, _, _, _, _ = inputs
        _, _, _, dispatch_handle = output
        ctx.dispatch_handle = dispatch_handle
        ctx.input_dtype = x.dtype
        ctx.num_experts = num_experts
        ctx.save_for_backward(topk_idx)

    def _combine_backward(ctx, grad_combined):
        """Backward: scatter gradients via dispatch_bwd op."""
        grad_x = torch.ops.hybridep.dispatch_bwd(
            grad_combined, ctx.dispatch_handle, ctx.num_permuted_tokens, ctx.pad_multiple
        )
        # Gradients for: x, handle, num_tokens, pad_multiple
        return grad_x, None, None, None

    def _combine_setup_context(ctx, inputs, output):
        """Save context for combine backward."""
        x, dispatch_handle, _num_tokens, pad_multiple = inputs
        ctx.dispatch_handle = dispatch_handle
        ctx.num_permuted_tokens = x.shape[0]
        ctx.pad_multiple = pad_multiple

    _dispatch_impl.register_autograd(
        _dispatch_backward, setup_context=_dispatch_setup_context
    )
    _combine_impl.register_autograd(_combine_backward, setup_context=_combine_setup_context)

else:

    def _dispatch_backward(ctx, grad_hidden, grad_scores, grad_tpe):
        """Backward: gather gradients via combine_bwd op (3-output op)."""
        if grad_hidden is None:
            return None, None, None, None, None, None, None, None, None

        (topk_idx,) = ctx.saved_tensors
        num_tokens = topk_idx.shape[0]

        grad_x, grad_probs_dense = torch.ops.hybridep.combine_bwd(
            grad_hidden, grad_scores, num_tokens, ctx.num_experts
        )
        grad_x = grad_x.to(ctx.input_dtype)

        grad_weights = (
            grad_probs_dense.gather(dim=1, index=topk_idx)
            if grad_probs_dense.numel() > 0
            else None
        )
        # Gradients for: x, topk_idx, topk_weights, num_experts, ep_size, group,
        #                non_blocking, moe_expert_capacity_factor, pad_multiple
        return grad_x, None, grad_weights, None, None, None, None, None, None

    def _dispatch_setup_context(ctx, inputs, output):
        """Save context for dispatch backward."""
        x, topk_idx, _, num_experts, _, _, _, _, _ = inputs
        ctx.input_dtype = x.dtype
        ctx.num_experts = num_experts
        ctx.save_for_backward(topk_idx)

    def _combine_backward(ctx, grad_combined):
        """Backward: scatter gradients via dispatch_bwd op."""
        grad_x = torch.ops.hybridep.dispatch_bwd(
            grad_combined, ctx.num_permuted_tokens, ctx.pad_multiple
        )
        # Gradients for: x, num_tokens, pad_multiple
        return grad_x, None, None

    def _combine_setup_context(ctx, inputs, output):
        """Save context for combine backward."""
        x, _num_tokens, pad_multiple = inputs
        ctx.num_permuted_tokens = x.shape[0]
        ctx.pad_multiple = pad_multiple

    _dispatch_impl.register_autograd(
        _dispatch_backward, setup_context=_dispatch_setup_context
    )
    _combine_impl.register_autograd(_combine_backward, setup_context=_combine_setup_context)

_NUM_SMS_DISPATCH = 16
_NUM_SMS_COMBINE = 16


def get_buffer(
    group: dist.ProcessGroup,
    hidden_dim: int,
    num_max_tokens_per_rank: int,
    num_local_experts: int,
    fp8_dispatch: bool = False,
) -> None:
    """Ensure the global HybridEP buffer is initialized, reinitializing if config changed.

    Allocates the all-to-all communication buffers (RDMA inter-node + NVLink IPC
    intra-node) for ``num_max_tokens_per_rank``. No capacity factor is applied
    here -- these buffers hold per-rank input tokens, not the fan-out permuted
    output. Dispatch only creates logical views within this fixed allocation.
    """
    global _buffer

    if fp8_dispatch:
        raise AssertionError("HybridEP FP8 dispatch not yet supported")

    try:
        from deep_ep import HybridEPBuffer
    except ImportError as e:
        raise ImportError(
            "HybridEP requires deep_ep library. "
            "Install from: https://github.com/deepseek-ai/DeepEP, branch: hybrid-ep"
        ) from e

    max_tokens_per_rank = num_max_tokens_per_rank

    needs_reinit = (
        _buffer is None
        or _buffer.group != group
        or _buffer.configurer.buffer_config.hidden_dim < hidden_dim
        or _buffer.configurer.buffer_config.max_num_of_tokens_per_rank
        < max_tokens_per_rank
        or _buffer.configurer.buffer_config.num_of_experts_per_rank < num_local_experts
    )

    if needs_reinit:
        logger.info(
            "Initializing HybridEP buffer: hidden_dim=%d, max_tokens_per_rank=%d, "
            "num_local_experts=%d, ep_size=%d",
            hidden_dim,
            max_tokens_per_rank,
            num_local_experts,
            group.size(),
        )
        _buffer = HybridEPBuffer(
            group=group,
            hidden_dim=hidden_dim,
            max_num_of_tokens_per_rank=max_tokens_per_rank,
            num_local_experts=num_local_experts,
            use_fp8=fp8_dispatch,
            num_sms_dispatch_api=_NUM_SMS_DISPATCH,
            num_sms_combine_api=_NUM_SMS_COMBINE,
            load_cached_kernels=True,
            use_shared_buffer=True,
            enable_custom_allgather=True,
        )


def dispatch_tokens(
    hidden_states: torch.Tensor,
    selected_experts_indices: torch.Tensor,
    top_scores: torch.Tensor,
    num_local_experts: int,
    num_experts: int,
    group: dist.ProcessGroup,
    *,
    non_blocking_expert_capacity_factor: float | None = None,
    pad_multiple: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, DispatchState]:
    """Dispatch tokens to experts via HybridEP all-to-all.

    Routing scores are applied to the expert outputs in ``combine_tokens``,
    after expert computation.

    Args:
        hidden_states: [num_tokens, hidden_dim]
        selected_experts_indices: [num_tokens, top_k]
        top_scores: [num_tokens, top_k]
        num_local_experts: Experts on this EP rank
        num_experts: Total experts across all ranks
        group: EP ProcessGroup
        non_blocking_expert_capacity_factor: None = blocking mode (default).
            float in (0, 1] = non-blocking mode; pre-sizes the permute output
            tensor as num_tokens * ep_size *
            min(num_local_experts, top_k) * capacity_factor, aligned to
            pad_multiple.
        pad_multiple: Pad per-expert token groups to this multiple (e.g. 32 for
            MXFP8). None means no padding.

    Returns:
        (permuted_hidden, tokens_per_expert, state)
    """
    non_blocking = non_blocking_expert_capacity_factor is not None

    selected_experts_indices = selected_experts_indices.contiguous()
    top_scores = top_scores.contiguous()

    ep_size = group.size()
    group_name = group.group_name

    if _HAS_OPAQUE:
        (
            hidden,
            permuted_scores,
            tokens_per_expert,
            dispatch_handle,
        ) = torch.ops.hybridep.dispatch(
            hidden_states,
            selected_experts_indices,
            top_scores,
            num_experts,
            ep_size,
            group_name,
            non_blocking,
            non_blocking_expert_capacity_factor,
            pad_multiple,
        )
    else:
        # torch 2.13: op returns 3 tensors; raw handle stashed in _LAST_HANDLE.
        hidden, permuted_scores, tokens_per_expert = torch.ops.hybridep.dispatch(
            hidden_states,
            selected_experts_indices,
            top_scores,
            num_experts,
            ep_size,
            group_name,
            non_blocking,
            non_blocking_expert_capacity_factor,
            pad_multiple,
        )
        dispatch_handle = _LAST_HANDLE

    # Routing scores are applied to expert outputs in combine_tokens.
    if permuted_scores is not None and permuted_scores.dtype != hidden.dtype:
        permuted_scores = permuted_scores.to(hidden.dtype)

    state = DispatchState(
        handle=dispatch_handle,
        permuted_scores=permuted_scores,
        num_tokens=hidden_states.shape[0],
    )
    return hidden, tokens_per_expert, state


_ROWWISE_SCALE_BLOCK_M = 4
_ROWWISE_SCALE_BLOCK_N = 1024


@triton.jit
def _rowwise_scale_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    num_rows,
    num_cols,
    x_row_stride,
    out_row_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """out[r, :] = x[r, :] * scale[r] in fp32 opmath."""
    row_start = tl.program_id(0).to(tl.int64) * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < num_rows) & (cols[None, :] < num_cols)
    scale = tl.load(scale_ptr + rows, mask=rows < num_rows, other=0.0).to(tl.float32)
    values = tl.load(
        x_ptr + rows[:, None] * x_row_stride + cols[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out_ptr + rows[:, None] * out_row_stride + cols[None, :],
        (values * scale[:, None]).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _rowwise_scale(x_TD: torch.Tensor, scale_T: torch.Tensor) -> torch.Tensor:
    """Vectorized ``x_TD * scale_T.reshape(-1, 1)``.

    Bitwise equal to the eager broadcast multiply (fp32 opmath, one rounding
    to the input dtype) but without TensorIterator's non-vectorized broadcast
    path: on GB200 the eager form ran at ~2.8 TB/s vs ~7 TB/s for the
    vectorized equivalent on the same buffer.
    """
    assert x_TD.stride(-1) == 1 and scale_T.stride(0) == 1
    assert scale_T.numel() == x_TD.shape[0]
    out_TD = torch.empty_like(x_TD)
    num_rows, num_cols = x_TD.shape
    if num_rows == 0:
        return out_TD
    grid = (
        triton.cdiv(num_rows, _ROWWISE_SCALE_BLOCK_M),
        triton.cdiv(num_cols, _ROWWISE_SCALE_BLOCK_N),
    )
    _rowwise_scale_kernel[grid](
        x_TD,
        scale_T,
        out_TD,
        num_rows,
        num_cols,
        x_TD.stride(0),
        out_TD.stride(0),
        BLOCK_M=_ROWWISE_SCALE_BLOCK_M,
        BLOCK_N=_ROWWISE_SCALE_BLOCK_N,
    )
    return out_TD


class _ApplyRoutingScores(torch.autograd.Function):
    """Deferred routing-score application without the broadcast multiply.

    ``combine_tokens`` scales each expert-output row by its routing score
    before the deep_ep combine. Eager lowers that (R, D) x (R, 1) broadcast
    to the non-vectorized TensorIterator path, and it executes three times
    per layer per microbatch group (forward, remat recompute, backward) on
    the capacity-padded dispatch buffer -- 19.7% of GB200 kernel time.

    The backward keeps eager's exact ops for the score gradient
    (``(grad * hidden).sum(-1)``) so training numerics are unchanged.
    """

    @staticmethod
    def forward(ctx, hidden_states_RD: torch.Tensor, scores_R: torch.Tensor):
        scores_R = scores_R.to(hidden_states_RD.dtype)
        ctx.save_for_backward(hidden_states_RD, scores_R)
        return _rowwise_scale(hidden_states_RD, scores_R)

    @staticmethod
    def backward(ctx, grad_out_RD: torch.Tensor):
        hidden_states_RD, scores_R = ctx.saved_tensors
        grad_hidden_RD = _rowwise_scale(grad_out_RD, scores_R)
        grad_scores_R = (grad_out_RD * hidden_states_RD).sum(dim=-1)
        return grad_hidden_RD, grad_scores_R


def combine_tokens(
    hidden_states: torch.Tensor,
    state: DispatchState,
    pad_multiple: int | None = None,
) -> torch.Tensor:
    """Combine expert outputs back to original token order.

    Applies deferred scores (if any), then unpermutes via the opaque dispatch handle.
    """
    if state.permuted_scores is not None:
        hidden_states = _ApplyRoutingScores.apply(
            hidden_states, state.permuted_scores.reshape(-1)
        )

    if _HAS_OPAQUE:
        return torch.ops.hybridep.combine(
            hidden_states, state.handle, state.num_tokens, pad_multiple
        )
    # torch 2.13: combine reads _LAST_HANDLE; num_tokens kept for schema parity.
    return torch.ops.hybridep.combine(hidden_states, state.num_tokens, pad_multiple)


def _record_over_budget(overflow_flag: torch.Tensor) -> None:
    """OR one dispatch's overflow flag into the sticky over-budget flag.

    ``overflow_flag`` is the last element of the dispatch handle (DeepEP keeps
    it last for callers that read ``handle[-1]``): a one-element int32 CUDA
    tensor that each dispatch allocates and zeroes, and that HybridEP's
    preprocess kernel sets to 1 when the permuted token count exceeds
    ``num_permuted_tokens``, i.e. when the non-blocking capacity factor dropped
    tokens. Because every dispatch gets a fresh flag, it is accumulated in place
    into one persistent tensor -- which a CUDA graph capture records and every
    replay updates -- rather than kept by reference, which would only ever see
    the last dispatch.
    """
    global _over_budget
    if _over_budget is None:
        _over_budget = torch.zeros(1, dtype=torch.bool, device=overflow_flag.device)
    _over_budget.logical_or_(overflow_flag)


def check_hybridep_over_budget() -> torch.Tensor | None:
    """Return the device-side flag set when a non-blocking dispatch dropped tokens.

    ``None`` until the first non-blocking dispatch. Reading it on the host
    synchronizes, so read it after the step completes.
    """
    return _over_budget


def reset_hybridep_over_budget() -> None:
    """Clear the over-budget flag, e.g. at the start of a training step."""
    if _over_budget is not None:
        _over_budget.zero_()


__all__ = [
    "dispatch_tokens",
    "combine_tokens",
    "check_hybridep_over_budget",
    "reset_hybridep_over_budget",
    "DispatchState",
    "DispatchHandle",
]
