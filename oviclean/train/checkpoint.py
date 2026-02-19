from __future__ import annotations

from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        StateDictType,
    )
except Exception:  # pragma: no cover - runtime guarded
    FSDP = None
    StateDictType = None
    FullStateDictConfig = None


def _is_fsdp(model: torch.nn.Module) -> bool:
    return FSDP is not None and isinstance(model, FSDP)


def _is_ddp(model: torch.nn.Module) -> bool:
    return isinstance(model, DDP)


def _model_state_dict_for_save(model: torch.nn.Module) -> dict:
    if _is_ddp(model):
        return model.module.state_dict()
    if _is_fsdp(model):
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            return model.state_dict()
    return model.state_dict()


def _load_model_state_dict(model: torch.nn.Module, state_dict: dict) -> None:
    if _is_ddp(model):
        model.module.load_state_dict(state_dict, strict=False)
        return
    if _is_fsdp(model):
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            model.load_state_dict(state_dict, strict=False)
        return
    model.load_state_dict(state_dict, strict=False)


def load_training_payload(
    checkpoint_path: str,
    *,
    map_location: str = "cpu",
) -> dict:
    return torch.load(checkpoint_path, map_location=map_location, weights_only=False)


def save_training_state(
    *,
    output_dir: str,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    extra: dict | None = None,
    is_main_process: bool = True,
    save_optimizer: bool = True,
) -> str:
    model_state = _model_state_dict_for_save(model)
    if not is_main_process:
        return ""

    path = Path(output_dir) / f"checkpoint-{step}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model_state,
        "optimizer": optimizer.state_dict() if save_optimizer else {},
        "extra": extra or {},
    }
    torch.save(payload, path)
    return str(path)


def load_training_state(
    *,
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str = "cpu",
) -> tuple[int, dict]:
    payload = load_training_payload(checkpoint_path, map_location=map_location)
    _load_model_state_dict(model, payload["model"])
    if optimizer is not None and payload.get("optimizer"):
        optimizer.load_state_dict(payload["optimizer"])
    step = int(payload.get("step", 0))
    extra = payload.get("extra", {})
    return step, extra
