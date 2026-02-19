#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ovi fusion model with YUME-aligned AV dataset.")
    parser.add_argument("--train-root", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="960x960_10s")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-train-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trainable-scope", type=str, default="fusion_only", choices=["fusion_only", "full"])
    parser.add_argument("--distributed-mode", type=str, default="auto", choices=["auto", "none", "ddp", "fsdp"])
    parser.add_argument("--ddp-find-unused-parameters", action="store_true")
    parser.add_argument("--fsdp-sharding-strategy", type=str, default="full_shard", choices=["full_shard", "shard_grad_op", "no_shard"])
    parser.set_defaults(fsdp_use_orig_params=True)
    parser.add_argument("--fsdp-use-orig-params", dest="fsdp_use_orig_params", action="store_true")
    parser.add_argument("--no-fsdp-use-orig-params", dest="fsdp_use_orig_params", action="store_false")
    parser.add_argument("--fsdp-cpu-offload", action="store_true")
    parser.set_defaults(save_code_snapshot=True)
    parser.add_argument("--save-code-snapshot", dest="save_code_snapshot", action="store_true")
    parser.add_argument("--no-save-code-snapshot", dest="save_code_snapshot", action="store_false")
    parser.add_argument("--code-snapshot-max-file-mb", type=int, default=0, help="0 means unlimited")
    parser.add_argument("--use-tensorboard", action="store_true")
    parser.add_argument("--tensorboard-subdir", type=str, default="tensorboard")
    parser.add_argument("--tensorboard-flush-secs", type=int, default=30)
    parser.add_argument("--tensorboard-log-every", type=int, default=1)
    parser.add_argument("--caption-dropout", type=float, default=0.0)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--video-loss-weight", type=float, default=1.0)
    parser.add_argument("--flow-snr-type", type=str, default="lognorm", choices=["uniform", "lognorm"])
    parser.add_argument("--flow-shift", type=float, default=3.0)
    parser.add_argument("--flow-reverse", dest="flow_reverse", action="store_true", default=True)
    parser.add_argument("--flow-forward", dest="flow_reverse", action="store_false")
    parser.add_argument("--flow-min-t", type=float, default=0.0)
    parser.add_argument("--flow-max-t", type=float, default=1.0)
    parser.add_argument("--video-supervision-tail", type=int, default=9)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--audio-seconds", type=float, default=10.0)
    parser.add_argument("--use-structured-control", action="store_true")
    parser.add_argument("--enable-gradient-checkpointing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from oviclean.train import FusionTrainer, FusionTrainingConfig

    cfg = FusionTrainingConfig(
        train_root=args.train_root,
        ckpt_dir=args.ckpt_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_train_steps=args.max_train_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        log_every=args.log_every,
        save_every=args.save_every,
        resume=args.resume,
        seed=args.seed,
        trainable_scope=args.trainable_scope,
        distributed_mode=args.distributed_mode,
        ddp_find_unused_parameters=args.ddp_find_unused_parameters,
        fsdp_sharding_strategy=args.fsdp_sharding_strategy,
        fsdp_use_orig_params=args.fsdp_use_orig_params,
        fsdp_cpu_offload=args.fsdp_cpu_offload,
        save_code_snapshot=args.save_code_snapshot,
        code_snapshot_max_file_mb=args.code_snapshot_max_file_mb,
        use_tensorboard=args.use_tensorboard,
        tensorboard_subdir=args.tensorboard_subdir,
        tensorboard_flush_secs=args.tensorboard_flush_secs,
        tensorboard_log_every=args.tensorboard_log_every,
        caption_dropout=args.caption_dropout,
        audio_loss_weight=args.audio_loss_weight,
        video_loss_weight=args.video_loss_weight,
        flow_snr_type=args.flow_snr_type,
        flow_shift=args.flow_shift,
        flow_reverse=args.flow_reverse,
        flow_min_t=args.flow_min_t,
        flow_max_t=args.flow_max_t,
        video_supervision_tail=args.video_supervision_tail,
        frames=args.frames,
        frame_step=args.frame_step,
        height=args.height,
        width=args.width,
        audio_seconds=args.audio_seconds,
        use_structured_control=args.use_structured_control,
        enable_gradient_checkpointing=args.enable_gradient_checkpointing,
    )

    trainer = FusionTrainer(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            "Training config:",
            {
                "steps": cfg.max_train_steps,
                "batch_size": cfg.batch_size,
                "grad_accum_steps": cfg.grad_accum_steps,
                "trainable_scope": cfg.trainable_scope,
                "model_name": cfg.model_name,
                "distributed_mode": cfg.distributed_mode,
                "fsdp_sharding_strategy": cfg.fsdp_sharding_strategy,
                "save_code_snapshot": cfg.save_code_snapshot,
                "code_snapshot_max_file_mb": cfg.code_snapshot_max_file_mb,
                "use_tensorboard": cfg.use_tensorboard,
                "tensorboard_subdir": cfg.tensorboard_subdir,
                "flow_snr_type": cfg.flow_snr_type,
                "flow_shift": cfg.flow_shift,
                "flow_reverse": cfg.flow_reverse,
                "video_supervision_tail": cfg.video_supervision_tail,
            },
        )
    trainer.train()


if __name__ == "__main__":
    main()
