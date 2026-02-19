from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from torch.distributed.fsdp import (
        CPUOffload,
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
    )
except Exception:  # pragma: no cover - handled at runtime based on installed torch
    FSDP = None
    MixedPrecision = None
    ShardingStrategy = None
    CPUOffload = None


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    mode: str  # "none" | "ddp" | "fsdp"
    rank: int
    local_rank: int
    world_size: int

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def init_distributed(
    *,
    requested_mode: str,
    default_device: int,
) -> DistributedContext:
    world_size = _env_int("WORLD_SIZE", 1)
    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", default_device)

    mode = requested_mode
    if mode == "auto":
        mode = "fsdp" if world_size > 1 else "none"
    if mode not in {"none", "ddp", "fsdp"}:
        raise ValueError(f"Unsupported distributed_mode={requested_mode}.")
    if mode == "none" and world_size > 1:
        raise ValueError(
            "WORLD_SIZE>1 but distributed_mode=none. Use distributed_mode=auto/ddp/fsdp under torchrun."
        )

    enabled = mode in {"ddp", "fsdp"} and world_size > 1
    if enabled:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed training requires CUDA.")
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                timeout=timedelta(minutes=30),
            )
    else:
        mode = "none"
        rank = 0
        world_size = 1
        if torch.cuda.is_available():
            torch.cuda.set_device(default_device)
            local_rank = default_device

    return DistributedContext(
        enabled=enabled,
        mode=mode,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )


def cleanup_distributed(ctx: DistributedContext) -> None:
    if not ctx.enabled:
        return
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def barrier(ctx: DistributedContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.barrier()


def reduce_mean(value: torch.Tensor, ctx: DistributedContext) -> torch.Tensor:
    if not ctx.enabled or not dist.is_initialized():
        return value
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    value = value / float(ctx.world_size)
    return value


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "module"):
        return model.module  # DDP
    if hasattr(model, "_fsdp_wrapped_module"):
        return model._fsdp_wrapped_module  # FSDP
    return model


def wrap_model_for_distributed(
    model: torch.nn.Module,
    *,
    ctx: DistributedContext,
    dtype: torch.dtype,
    ddp_find_unused_parameters: bool,
    fsdp_sharding_strategy: str,
    fsdp_use_orig_params: bool,
    fsdp_cpu_offload: bool,
) -> torch.nn.Module:
    if ctx.mode == "none":
        return model

    if ctx.mode == "ddp":
        return DDP(
            model,
            device_ids=[ctx.local_rank],
            output_device=ctx.local_rank,
            find_unused_parameters=ddp_find_unused_parameters,
        )

    if FSDP is None or ShardingStrategy is None:
        raise RuntimeError("FSDP is not available in this torch build.")

    sharding_map = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    if fsdp_sharding_strategy not in sharding_map:
        raise ValueError(
            "fsdp_sharding_strategy must be one of: full_shard, shard_grad_op, no_shard."
        )

    mixed_precision = None
    if dtype in {torch.bfloat16, torch.float16} and MixedPrecision is not None:
        mixed_precision = MixedPrecision(
            param_dtype=dtype,
            reduce_dtype=dtype,
            buffer_dtype=dtype,
        )

    cpu_offload = CPUOffload(offload_params=True) if fsdp_cpu_offload and CPUOffload is not None else None

    return FSDP(
        model,
        sharding_strategy=sharding_map[fsdp_sharding_strategy],
        mixed_precision=mixed_precision,
        cpu_offload=cpu_offload,
        use_orig_params=fsdp_use_orig_params,
        sync_module_states=True,
        device_id=torch.device("cuda", ctx.local_rank),
    )


@contextmanager
def maybe_no_sync(model: torch.nn.Module, *, enabled: bool):
    if enabled and hasattr(model, "no_sync"):
        with model.no_sync():
            yield
        return
    with nullcontext():
        yield
