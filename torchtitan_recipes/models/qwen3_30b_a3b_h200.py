# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3-30B-A3B pretraining recipes for H200 benchmarking.

Parallelism follows the measured Megatron-Bridge H200 results for the same
model (dispatch-latency-bound MoE): EP=8 with node-local expert groups,
bf16 mixed precision, no FP8 on Hopper.

Launch (from the torchtitan repo root):

    # 1 node, 8x H200: FSDP8 + EP8, 131072 tokens/step (== GBS32 x seq4096)
    NGPU=8 MODULE=torchtitan_recipes.models.qwen3_30b_a3b_h200 \
        CONFIG=qwen3_30b_a3b_8gpu_h200_bench ./run_train.sh

    # 2 nodes, 16x H200: FSDP16 + EP8, 4194304 tokens/step (== GBS1024 x seq4096).
    # run_train.sh hardcodes single-node rendezvous, so launch torchrun directly
    # (same flags, plus --nnodes/--node_rank/--master_addr/--master_port):
    #   torchrun --nnodes=2 --node_rank={0,1} --nproc_per_node=8 \
    #     --rdzv_backend c10d --rdzv_endpoint=<head>:29500 \
    #     --local-ranks-filter 0 --role rank --tee 3 \
    #     -m torchtitan.train \
    #     --module torchtitan_recipes.models.qwen3_30b_a3b_h200 \
    #     --config qwen3_30b_a3b_16gpu_h200_2n_bench
    # (PYTORCH_ALLOC_CONF=expandable_segments:True as run_train.sh sets)

Tokenizer (weights not needed for from-scratch pretraining):

    python scripts/download_hf_assets.py --repo_id Qwen/Qwen3-30B-A3B --assets tokenizer

Dry-run topology validation without GPUs:

    NGPU=16 COMM_BACKEND=fake MODULE=torchtitan_recipes.models.qwen3_30b_a3b_h200 \
        CONFIG=qwen3_30b_a3b_16gpu_h200_2n_bench ./run_train.sh
"""

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import c4_document_capacity

_SEQ_LEN = 4096
# FA3 (flash-attn-3 wheel, torch-ABI stable) is installed in the cluster
# venv; "varlen" is torchtitan's default backend and uses FA3 on sm90.
ATTN_BACKEND = "varlen"
# 2 x 4096: same tokens-per-microbatch-per-DP-rank as the Megatron MBS=2 arms
_TOKENS_PER_MICROBATCH_PER_DP_RANK = 2 * _SEQ_LEN
# Megatron anchors: 1-node GBS32 x 4096, 2-node GBS1024 x 4096
_TOKENS_PER_STEP_1N = 32 * _SEQ_LEN
_TOKENS_PER_STEP_2N = 1024 * _SEQ_LEN


def _base(
    *,
    tokens_per_step: int,
    steps: int,
    dataset: str,
    tokens_per_microbatch_per_dp_rank: int = _TOKENS_PER_MICROBATCH_PER_DP_RANK,
    attn_backend: str = ATTN_BACKEND,
) -> Trainer.Config:
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=-1,
        expert_parallel_degree=8,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
    )
    model_config = build_model_config(
        "30B-A3B", seq_len=_SEQ_LEN, attn_backend=attn_backend, parallelism=parallelism
    )
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path="./assets/hf/Qwen3-30B-A3B",
        model=model_config,
        dataloader=GrainDataLoader.Config(
            max_num_documents=c4_document_capacity(
                tokens_per_microbatch_per_dp_rank
            ),
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS[dataset]),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=600),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=(
                tokens_per_microbatch_per_dp_rank
            ),
            num_tokens_per_train_step=tokens_per_step,
            max_context_length=_SEQ_LEN,
            steps=steps,
            # AllToAllTokenDispatcher host-syncs during dispatch; accelerator
            # graphs require the non-blocking HybridEP dispatcher. Disable for
            # the default path (revisit graphs+HybridEP as a later perf arm).
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=FullActivationRematConfig(),
    )


def qwen3_30b_a3b_8gpu_h200(steps: int = 3000) -> Trainer.Config:
    """1 node, 8x H200: FSDP8 + EP8. Requires NGPU=8."""
    return _base(
        tokens_per_step=_TOKENS_PER_STEP_1N,
        steps=steps,
        dataset="c4",
    )


def qwen3_30b_a3b_16gpu_h200_2n(steps: int = 3000) -> Trainer.Config:
    """2 nodes, 16x H200: FSDP16 + EP8, node-local expert groups. Requires NGPU=8 x 2."""
    return _base(
        tokens_per_step=_TOKENS_PER_STEP_2N,
        steps=steps,
        dataset="c4",
    )


def qwen3_30b_a3b_8gpu_h200_bench(steps: int = 50) -> Trainer.Config:
    """Throughput benchmark arm: 1 node, c4_test, 50 steps, no LR decay risk."""
    config = qwen3_30b_a3b_8gpu_h200(steps=steps)
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config


def qwen3_30b_a3b_16gpu_h200_2n_bench(steps: int = 50) -> Trainer.Config:
    """Throughput benchmark arm: 2 nodes, c4_test, 50 steps."""
    config = qwen3_30b_a3b_16gpu_h200_2n(steps=steps)
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config


def _mbs_sweep_arm(tokens_per_microbatch: int, steps: int = 10) -> Trainer.Config:
    """2-node 16x H200, tokens/step fixed at GBS1024x4096, larger microbatch.

    Accumulation shrinks proportionally (32 -> 16 -> 8 -> 4); GBS stays matched
    to the Bridge anchors so s/step is directly comparable across arms.
    """
    assert _TOKENS_PER_STEP_2N % (tokens_per_microbatch * 16) == 0
    config = _base(
        tokens_per_step=_TOKENS_PER_STEP_2N,
        steps=steps,
        dataset="c4_test",
        tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
    )
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs4(steps: int = 10) -> Trainer.Config:
    """16384 tokens/mb/rank = Bridge MBS4-equivalent, accum 16."""
    return _mbs_sweep_arm(4 * _SEQ_LEN, steps)


def qwen3_30b_a3b_16gpu_h200_2n_mbs8(steps: int = 10) -> Trainer.Config:
    """32768 tokens/mb/rank = Bridge MBS8-equivalent, accum 8."""
    return _mbs_sweep_arm(8 * _SEQ_LEN, steps)


def qwen3_30b_a3b_16gpu_h200_2n_mbs16(steps: int = 10) -> Trainer.Config:
    """65536 tokens/mb/rank = Bridge MBS16-equivalent, accum 4."""
    return _mbs_sweep_arm(16 * _SEQ_LEN, steps)


def qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep(steps: int = 10) -> Trainer.Config:
    """mbs4 arm with the HybridEP dispatcher (deep_ep, TMA all-to-all).

    Same GBS/microbatch as the AllToAll mbs4 arm — only the EP token
    dispatch/combine path changes. Non-blocking mode (capacity 1.0) needs
    accelerator graphs enabled, per the dispatcher docs.
    """
    from torchtitan.models.common.moe.token_dispatcher import (
        AllToAllTokenDispatcher,
        HybridEPTokenDispatcher,
    )

    config = qwen3_30b_a3b_16gpu_h200_2n_mbs4(steps=steps)
    model = config.model
    for layer in model.layers:
        experts = layer.feed_forward.routed_experts
        old = experts.token_dispatcher
        # the mbs4 arm carries the plain AllToAll dispatcher (the TorchAO swap
        # happens in the fp8 converter, not in this recipe)
        assert isinstance(old, AllToAllTokenDispatcher.Config)
        experts.token_dispatcher = HybridEPTokenDispatcher.Config(
            num_experts=old.num_experts,
            top_k=old.top_k,
            non_blocking_capacity_factor=1.0,
            pad_multiple=16,
            hidden_dim=model.dim,
            num_max_tokens_per_rank=4 * _SEQ_LEN,
        )
    config.training.disable_accelerator_graphs = False
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep_cap08(steps: int = 10) -> Trainer.Config:
    """HybridEP arm with non-blocking capacity factor 0.8.

    Smaller fused-permute output buffer (0.8 x worst-case) — with the aux-loss
    load balancer keeping expert loads near-uniform, tokens beyond the capacity
    limit should be rare; trades a tiny drop risk for less aux traffic.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep(steps=steps)
    for layer in config.model.layers:
        layer.feed_forward.routed_experts.token_dispatcher.non_blocking_capacity_factor = 0.8
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep_noresh(steps: int = 10) -> Trainer.Config:
    """HybridEP arm with FSDP reshard_after_forward = "never".

    141 GiB H200s run this arm at ~45% memory, so keeping unsharded params
    resident after forward is affordable: removes the backward all-gather
    (latency + 4% collective time). Pure comm policy — loss must be
    bit-identical to the resharding arm.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep(steps=steps)
    config.parallelism.fsdp_reshard_after_forward = "never"
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep_cap08_ep4(steps: int = 10) -> Trainer.Config:
    """cap0.8 best arm with EP4 instead of EP8 (both intra-node groups).

    Correction of an earlier hypothesis: EP8 groups were already intra-node
    (row-major unflatten puts the ep axis innermost — EP groups are
    consecutive rank chunks, {0-7}/{8-15} = one node each). The EP4 win
    (+42.3%) comes from a 4-peer all-to-all instead of 8-peer — fewer
    SendRecv pairs, half-size dispatch buffers, edp_shard 2->4 — not from
    avoiding inter-node hops. Expert-weight FSDP (edp_shard axis) spans both
    nodes in either config.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep_cap08(steps=steps)
    # keep dp_shard=16 (FSDP16); ep=4 -> edp_shard=4, 4-peer all-to-all
    # (vs 8-peer at ep=8), 32 local experts instead of 16.
    config.parallelism.expert_parallel_degree = 4
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs8_ep4_cap06(steps: int = 10) -> Trainer.Config:
    """Best config with capacity factor 0.6 (from 0.8).

    The profile shows the single biggest aux item is the capacity-padded
    permuted buffer: num_permuted_tokens = tokens x ep x top_k x factor =
    838,860 rows x 2048 = 1.72B elements at cap0.8 — the 2.1ms giant
    elementwise copies/fills this buffer several times per layer-microbatch.
    Cap 0.6 shrinks it 25%. Risk: token drops if routing is skewed.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs8_ep4(steps=steps)
    for layer in config.model.layers:
        layer.feed_forward.routed_experts.token_dispatcher.non_blocking_capacity_factor = 0.6
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_pmbgroup(steps: int = 10) -> Trainer.Config:
    """Best arm (mbs16-cap0.8) with per-microbatch-group graph capture.

    The default (False) captures ONE graph for the whole step — already the
    coarsest granularity, so the profile's device_sync slice is not replay
    boundaries. This arm flips to True (one graph per microbatch group): more
    boundaries, but each replay does its own FSDP reduction/reshard, which can
    overlap the next group's compute. Not bitwise identical to single-graph
    accumulation (measured loss agrees to 4 decimals); no HSDP here, so the
    config's "extra all-reduce per group" caveat does not apply. A/B against
    the mbs16-cap0.8 baseline (31.5 s/step, 8,330 tok/s/GPU, loss 7.99).
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4(steps=steps)
    config.training.accelerator_graph_per_microbatch_group = True
    # NOTE: the moe_aux_loss compiled region is a NO-OP for this model —
    # Qwen3 uses aux_loss_type="batch_wise" (BatchWiseLoadBalanceLoss), whose
    # eager [T,E] stats are inline in its forward, not the
    # MicrobatchWiseLoadBalanceLoss path the "moe_aux_loss" region wraps.
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_defremat(steps: int = 10) -> Trainer.Config:
    """NEGATIVE RESULT: library-default remat OOMs at every microbatch size.

    The recipe pins FullActivationRematConfig (recompute everything). Switching
    to DefaultActivationRematConfig (save all regions except the routed-expert
    w13 grouped projection) was probed at mbs16, mbs8 and mbs4 (+per-mb graphs):
    all OOM (137-139.8 GiB). Cause: the MoE-path saves are top_k-expanded — the
    w2-input save (num_permuted x 768) is ~1.2 GiB/layer at mbs8, ~58 GiB over
    48 layers, on top of the 2048-wide routed-input pin during dispatch — and
    with accelerator graphs the saves live inside per-graph private pools
    (108.8 GiB measured). Full remat is memory-REQUIRED at this scale;
    recompute elimination is only viable with a smaller top_k-expansion
    (lower cap shrinks it but drops tokens) or a code-level selective policy
    (e.g. save attention-only, recompute MoE glue).
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_pmbgroup(steps=steps)
    from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
    config.activation_remat = DefaultActivationRematConfig()  # OOMs; see docstring
    return config
def qwen3_30b_a3b_16gpu_h200_2n_mbs8_ep4_cap07(steps: int = 10) -> Trainer.Config:
    """Best-config family between the two known points: cap 0.7.

    cap 0.6 drops tokens (telemetry-confirmed, loss 9.03); cap 0.8 is clean
    (loss 7.99-8.04). 0.7 probes whether the drop boundary sits above 0.7
    while recovering part of the buffer saving (1.51B elements vs 1.72B at
    0.8 / 1.29B at 0.6). The trainer's end-of-run telemetry gives the verdict.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs8_ep4(steps=steps)
    for layer in config.model.layers:
        layer.feed_forward.routed_experts.token_dispatcher.non_blocking_capacity_factor = 0.7
    return config


def _ep4_arm_from_mbs(tokens_per_microbatch: int, steps: int = 10) -> Trainer.Config:
    """Best-arm recipe (HybridEP cap0.8 + FA3 + EP4) at a larger microbatch.

    The original MBS sweep ran at EP8 where comm dominated and MBS scaling
    was flat; at EP4 the all-to-all is 4-peer with half-size buffers, so the
    compute/comm balance may favor larger microbatches now.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep_cap08_ep4(steps=steps)
    assert _TOKENS_PER_STEP_2N % (tokens_per_microbatch * 16) == 0
    config.training.num_tokens_per_microbatch_per_dp_rank = tokens_per_microbatch
    # doc-aware packing: slot count must scale with the microbatch or rows get
    # zero-padded (fewer real loss tokens) — mbs4's 32 slots would cap mbs8/16.
    config.dataloader.max_num_documents = c4_document_capacity(
        tokens_per_microbatch
    )
    for layer in config.model.layers:
        layer.feed_forward.routed_experts.token_dispatcher.num_max_tokens_per_rank = (
            tokens_per_microbatch
        )
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs8_ep4(steps: int = 10) -> Trainer.Config:
    """MBS8 on the EP4 best-arm recipe, accum 8."""
    return _ep4_arm_from_mbs(8 * _SEQ_LEN, steps)


def qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4(steps: int = 10) -> Trainer.Config:
    """MBS16 on the EP4 best-arm recipe, accum 4."""
    return _ep4_arm_from_mbs(16 * _SEQ_LEN, steps)


def qwen3_30b_a3b_gb200_4gpu_bf16(steps: int = 120) -> Trainer.Config:
    """4xGB200 single pod: the H200 best-arm structure at world size 4.

    Mirrors the MB GB200 anchor (gb200_driver_best.py): GBS1024 x 4096,
    MBS4 (16,384 tok/mb/rank; accum = 1,048,576/16,384 = 64 — same as
    MB's GBS1024 / 4 ranks / 4-per-mb), EP4 (all 128 experts across 4
    GPUs), HybridEP non-blocking cap0.8, c4_test data. Attention: SM100
    has neither FA3 nor FA4 wheels in nemo:26.08 (varlen needs FA4,
    flash_attention's FLASH-in-flex needs flash_attn.cute), so this arm
    uses plain "flex" (triton-backed flex_attention). For nemo:26.10
    (torch 2.14, FA4 present) use qwen3_30b_a3b_gb200_4gpu_bf16_2610.
    """
    return _gb200_4gpu_arm(attn_backend="flex", steps=steps)


def qwen3_30b_a3b_gb200_4gpu_bf16_2610(steps: int = 120) -> Trainer.Config:
    """The 26.10 arm: same structure, recipe-default varlen attention.

    nemo:26.10 (torch 2.14.0a0+nv26.09) has flash_attn.cute (FA4), so the
    varlen backend works on SM100 — matching the H200 arms' backend. The
    version-gated compat guards self-adapt on 2.14: dp_mesh_dims
    auto-distribute, opaque-object HybridEP ops, and set_timeout
    activate; graph annotations (2.15-only) and the inductor
    max_complex_pointwise_cat_inputs option (2.15-only) stay off.
    """
    return _gb200_4gpu_arm(attn_backend="varlen", steps=steps)


def qwen3_30b_a3b_gb200_4gpu_bf16_2610_mbs2(steps: int = 120) -> Trainer.Config:
    """The 26.10 arm at MBS2 (2x4096 tok/mb/rank, 128 accum groups) — the
    config MB 0.7.0 used for its 49.5 s/it bf16 run. Same fixed workload
    GBS1024x4096; only the microbatch split changes.
    """
    return _gb200_4gpu_arm(
        attn_backend="varlen",
        steps=steps,
        tokens_per_microbatch_per_dp_rank=2 * _SEQ_LEN,
    )


def qwen3_30b_a3b_gb200_4gpu_bf16_2610_nsys(steps: int = 8) -> Trainer.Config:
    """The 26.10 best arm (MBS4 + varlen + pmb graphs) for external nsys.

    Same as the bench arm — torch profiler stays OFF; nsys wraps the run
    externally in the pod (delay/duration set in the yaml, targeting the
    steady-state window after compile+graph capture). steps=8 bounds the
    trace; log_freq=1 for per-step alignment with the nsys timeline.
    """
    config = qwen3_30b_a3b_gb200_4gpu_bf16_2610(steps=steps)
    config.metrics.log_freq = 1
    return config


def qwen3_30b_a3b_gb200_4gpu_bf16_2608_nsys(steps: int = 8) -> Trainer.Config:
    """The 26.08 arm (MBS4 + flex + pmb graphs) for external nsys — the
    torch-2.13 counterpart of the 2610_nsys arm, for the version-diff
    kernel comparison. Same wrapper contract: torch profiler OFF, nsys
    wraps externally, steps=8, log_freq=1.
    """
    config = qwen3_30b_a3b_gb200_4gpu_bf16(steps=steps)
    config.metrics.log_freq = 1
    return config


def qwen3_30b_a3b_gb200_8gpu_2pods_bf16_2610(steps: int = 120) -> Trainer.Config:
    """8-GPU GB200 = 2 pods x 4 GPUs (K8s torchrun, FSDP8 + EP4).

    Same recipe shape as the 4-GPU best arm (MBS4 = 4x4096 tok/mb/rank,
    HybridEP cap0.8, varlen/FA4, pmb graphs) — only the world size
    changes: data_parallel_shard stays -1 (resolves to 8 at runtime),
    expert_parallel_degree stays 4 (4-peer all-to-all, 32 local experts,
    edp_shard=2) mirroring the H200 finding that EP4 beats EP8 at this
    scale. GBS1024x4096 fixed workload unchanged.
    """
    return _gb200_4gpu_arm(attn_backend="varlen", steps=steps)


def qwen3_30b_a3b_gb200_8gpu_2pods_bf16_2610_reshardnever(steps: int = 120) -> Trainer.Config:
    """8-GPU arm with fsdp_reshard_after_forward='never' — halves the
    cross-pod all-gathers (fwd all-gather only, no bwd re-all-gather) as
    the first comm-reduction lever against the 670 s/step TCP-socket
    bottleneck (memory cost: unsharded params resident; the 4-GPU run
    used 75.3 GiB of 183 GiB so headroom exists)."""
    config = qwen3_30b_a3b_gb200_8gpu_2pods_bf16_2610(steps=steps)
    config.parallelism.fsdp_reshard_after_forward = "never"
    return config


def qwen3_30b_a3b_gb200_8gpu_2pods_bf16_2610_mbs16(steps: int = 120) -> Trainer.Config:
    """8-GPU arm at MBS16 (16x4096 tok/mb/rank, 8 accum groups) — cuts the
    cross-pod collective count 4x vs MBS4 (32 groups -> 8) while keeping
    GBS1024x4096. Combines with reshard-never for the fewest possible
    cross-pod collectives per step on the 10GbE pod fabric."""
    config = qwen3_30b_a3b_gb200_8gpu_2pods_bf16_2610(steps=steps)
    config.training.num_tokens_per_microbatch_per_dp_rank = 16 * _SEQ_LEN
    config.dataloader.max_num_documents = c4_document_capacity(16 * _SEQ_LEN)
    model = config.model
    from torchtitan.models.common.moe.token_dispatcher import (
        HybridEPTokenDispatcher,
    )
    for layer in model.layers:
        experts = layer.feed_forward.routed_experts
        dispatcher = experts.token_dispatcher
        assert isinstance(dispatcher, HybridEPTokenDispatcher.Config)
        dispatcher.num_max_tokens_per_rank = 16 * _SEQ_LEN
    return config


def qwen3_30b_a3b_gb200_4gpu_bf16_2610_mbs16(steps: int = 120) -> Trainer.Config:
    """4-GPU GB200 arm at MBS16 — the never-run datapoint for TT's flat-MBS
    scaling on the fat chip. 16x4096 tok/mb/rank matches the H200 mbs16
    winning config's per-rank microbatch; 4 accumulation groups.

    Memory is the expected blocker: FSDP4 holds 4x the params of the H200
    FSDP16 arm, the varlen/FA4 path saves ~2.3x flex's activations, and the
    HybridEP capacity buffers scale with the microbatch (num_permuted ~1.68M
    rows). Expect ~300 GiB needed vs 184 available — probe with the
    mbs16_probe config first.
    """
    config = _gb200_4gpu_arm(
        attn_backend="varlen",
        steps=steps,
        tokens_per_microbatch_per_dp_rank=16 * _SEQ_LEN,
    )
    config.dataloader.max_num_documents = c4_document_capacity(16 * _SEQ_LEN)
    return config


def qwen3_30b_a3b_gb200_4gpu_bf16_2610_mbs16_probe(steps: int = 10) -> Trainer.Config:
    """Short probe: does MBS16 even fit in 184 GiB (capture or OOM)."""
    config = qwen3_30b_a3b_gb200_4gpu_bf16_2610_mbs16(steps=steps)
    config.metrics.log_freq = 1
    return config


def qwen3_30b_a3b_gb200_4gpu_mxfp8_2610(steps: int = 120) -> Trainer.Config:
    """GB200 4-GPU MXFP8 experts arm — TT's like-for-like answer to MB's mxfp8.

    The 26.10 best-arm chain (MBS4 + varlen/FA4 + HybridEP cap0.8 + pmb
    graphs) with routed-expert w13/w2 grouped GEMMs quantized to MXFP8 via
    torchao (mxfp8_rceil: dynamic 1x32 activation scales, bf16 master
    weights, torch._scaled_grouped_mm on sm_100). Dense attention/router
    linears stay bf16 — the MXFP8LinearConverter path needs a torchao
    newer than nemo:26.10's bundled 0.19.0+git (missing the 32x32
    swizzled cast kernels), while the grouped-GEMM path works with it
    as-is (verified on-device 2026-12-02).

    MXFP8GroupedLinearConverter.convert() re-creates the HybridEP
    dispatcher config with pad_multiple=128 (the sm_100 CuTeDSL quant
    kernel's alignment requirement; was 16 for bf16) while preserving
    non_blocking_capacity_factor / hidden_dim / num_max_tokens_per_rank.
    """
    from torchtitan.config.transform import MXFP8GroupedLinearTransform
    from torchtitan.config.transform.apply import apply_transforms
    from torchtitan.models.common.linear import GroupedLinear

    config = _gb200_4gpu_arm(attn_backend="varlen", steps=steps)
    config = apply_transforms(
        config, [MXFP8GroupedLinearTransform(pad_multiple=128)]
    )
    # torchao's mxfp8 WGRAD (fp8 quantized operands + blocked-scale layout)
    # produces 2^127-scale corrupted weight grads from step 2 under the
    # HybridEP oversized capacity view (see RESULTS.md MXFP8 section);
    # wgrad_with_hp computes the weight gradient in bf16 via plain
    # torch._grouped_mm — the same path the bf16 arms run cleanly.
    for _fqn, grouped_config, _parent, _attr in config.model.traverse(
        GroupedLinear.Config
    ):
        grouped_config.recipe_name = "mxfp8_rceil_wgrad_with_hp"
    return config


def qwen3_30b_a3b_gb200_4gpu_mxfp8_2610_debug(steps: int = 5) -> Trainer.Config:
    """Debug variant of the MXFP8 arm: graphs off, per-step logging.

    Isolates NaN-under-graph-capture from eager numerics: if this runs
    clean, the quant path breaks under CUDA graph replay, not in eager.
    """
    config = qwen3_30b_a3b_gb200_4gpu_mxfp8_2610(steps=steps)
    config.training.disable_accelerator_graphs = True
    config.training.accelerator_graph_per_microbatch_group = False
    config.metrics.log_freq = 1
    return config


def qwen3_30b_a3b_gb200_4gpu_bf16_2610_upstream_probe(steps: int = 10) -> Trainer.Config:
    """Short probe on the upstream-latest branch: config builds, deps OK,
    steps run (catches API drift from the 318-commit gap fast)."""
    config = qwen3_30b_a3b_gb200_4gpu_bf16_2610(steps=steps)
    config.metrics.log_freq = 1
    return config


def _gb200_4gpu_arm(
    *,
    attn_backend: str,
    steps: int,
    tokens_per_microbatch_per_dp_rank: int = 4 * _SEQ_LEN,
) -> Trainer.Config:
    from torchtitan.models.common.moe.token_dispatcher import (
        AllToAllTokenDispatcher,
        HybridEPTokenDispatcher,
    )

    config = _base(
        tokens_per_step=_TOKENS_PER_STEP_2N,
        steps=steps,
        dataset="c4_test",
        tokens_per_microbatch_per_dp_rank=tokens_per_microbatch_per_dp_rank,
        attn_backend=attn_backend,
    )
    config.parallelism.expert_parallel_degree = 4
    model = config.model
    for layer in model.layers:
        experts = layer.feed_forward.routed_experts
        old = experts.token_dispatcher
        assert isinstance(old, AllToAllTokenDispatcher.Config)
        experts.token_dispatcher = HybridEPTokenDispatcher.Config(
            num_experts=old.num_experts,
            top_k=old.top_k,
            non_blocking_capacity_factor=0.8,
            pad_multiple=16,
            hidden_dim=model.dim,
            num_max_tokens_per_rank=tokens_per_microbatch_per_dp_rank,
        )
    config.dataloader.max_num_documents = c4_document_capacity(4 * _SEQ_LEN)
    # _base leaves accelerator graphs disabled (bf16 default); pmb graphs
    # require them enabled or the trainer raises at init.
    config.training.disable_accelerator_graphs = False
    config.training.accelerator_graph_per_microbatch_group = True
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_long(steps: int = 200) -> Trainer.Config:
    """Final best config at 200 steps — long-run convergence validation.

    Everything else in this file is 10-step runs; this one proves loss
    parity, drop-freedom and throughput stability over real training.
    ~1.7 h on 2 nodes (31.2 s/step); the end-of-run HybridEP drop telemetry
    covers all ~38,400 dispatches (48 layers x 4 groups x 200 steps).
    """
    return qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_pmbgroup(steps=steps)


def qwen3_30b_a3b_32gpu_h200_4n_mbs16_ep4_bench(steps: int = 50) -> Trainer.Config:
    """4 nodes (32x H200), tokens/step fixed at GBS1024x4096, best-arm structure.

    Same recipe chain as the 2-node best arm (mbs16 + HybridEP cap0.8 + FA3
    + EP4 + per-mb graphs); dp_shard=-1 auto-sizes to 32, so accum drops
    4 -> 2 groups. tokens/step stays 4,194,304 for like-for-like comparison
    against the 2-node 31.2 s/step anchor and MB's GBS1024 arms. EP groups
    stay intra-node (consecutive rank chunks, 8 GPUs/node); edp_shard 8
    spans all 4 nodes.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_long(steps=steps)
    return config


def qwen3_30b_a3b_32gpu_h200_4n_mbs4_ep4_bench(steps: int = 50) -> Trainer.Config:
    """4 nodes, MBS4 (Bridge-comparable): accum 8, same best-arm structure."""
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs4_hybridep_cap08_ep4(steps=steps)
    config.dataloader.max_num_documents = c4_document_capacity(4 * _SEQ_LEN)
    config.training.disable_accelerator_graphs = False
    config.training.accelerator_graph_per_microbatch_group = True
    return config


def qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_nsys(steps: int = 8) -> Trainer.Config:
    """Final best config (mbs16 + cap0.8 + per-mb graphs) for external nsys.

    Fresh profile of the current best arm — the existing nsys reports are
    from the pre-per-mb-graphs mbs8 config, so the aux/sync split may have
    shifted. Same as the bench arm (torch profiler stays OFF) — nsys wraps
    the run externally. steps=8 bounds report size; capture window is set
    in the sbatch (delay/duration), not here.
    """
    return qwen3_30b_a3b_16gpu_h200_2n_mbs16_ep4_pmbgroup(steps=steps)


def qwen3_30b_a3b_16gpu_h200_2n_mbs8_ep4_nsys(steps: int = 8) -> Trainer.Config:
    """Best config (mbs8 + HybridEP cap0.8 + FA3 + EP4) for external nsys.

    Same as the bench arm (torch profiler stays OFF) — nsys wraps the run
    externally. steps=8 to bound report size; capture window is set in the
    sbatch (delay/duration), not here.
    """
    return qwen3_30b_a3b_16gpu_h200_2n_mbs8_ep4(steps=steps)


def qwen3_30b_a3b_16gpu_h200_2n_mbs4_nsys(steps: int = 8) -> Trainer.Config:
    """mbs4 arm wrapped for external nsys: model built but torch profiler OFF.

    nsys (in the nemo container) wraps torchrun and captures CUDA/NVTX;
    steps kept small so the trace stays manageable.
    """
    config = qwen3_30b_a3b_16gpu_h200_2n_mbs4(steps=steps)
    config.metrics.log_freq = 1
    return config


def _fp8_experts(config: Trainer.Config) -> Trainer.Config:
    """Convert routed-expert grouped GEMMs to dynamic rowwise FP8 (e4m3).

    Experts only (~95% of FLOPs); attention/lm_head stay bf16. Requires the
    torchao nightly in the venv and the torch-native kernel patch in
    torchtitan_recipes.overrides.fp8_grouped_h200 (torchao's Triton kernels
    are broken on Triton 3.9).
    """
    from torchtitan_recipes.overrides.fp8_grouped_h200 import (
        FP8GroupedLinearConverter,
    )

    config.model = build_model_config(
        "30B-A3B",
        seq_len=_SEQ_LEN,
        attn_backend=ATTN_BACKEND,
        parallelism=config.parallelism,
        converters=[FP8GroupedLinearConverter.Config()],
    )
    return config


def qwen3_30b_a3b_8gpu_h200_fp8_bench(steps: int = 50) -> Trainer.Config:
    """FP8-experts benchmark arm: 1 node, c4_test, 50 steps."""
    return _fp8_experts(qwen3_30b_a3b_8gpu_h200_bench(steps=steps))


def qwen3_30b_a3b_16gpu_h200_2n_fp8_bench(steps: int = 50) -> Trainer.Config:
    """FP8-experts benchmark arm: 2 nodes, c4_test, 50 steps."""
    return _fp8_experts(qwen3_30b_a3b_16gpu_h200_2n_bench(steps=steps))
