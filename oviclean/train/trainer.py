from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..config import MODEL_SPECS
from ..data import MMAudioPreprocessConfig, MMAudioPreprocessor, YumeAlignedAVDataset, collate_yume_av
from .checkpoint import load_training_payload, save_training_state
from .distributed import (
    DistributedContext,
    barrier,
    cleanup_distributed,
    init_distributed,
    maybe_no_sync,
    reduce_mean,
    unwrap_model,
    wrap_model_for_distributed,
)
from .flow_matching import YumeFlowMatchingConfig, add_yume_transport_noise


def _fusion_ckpt_name(model_name: str) -> str:
    mapping = {
        "720x720_5s": "model.safetensors",
        "960x960_5s": "model_960x960.safetensors",
        "960x960_10s": "model_960x960_10s.safetensors",
    }
    if model_name not in mapping:
        raise ValueError(f"Unsupported model_name={model_name}")
    return mapping[model_name]


def _format_prompt_for_model(model_name: str, prompt: str) -> str:
    if model_name == "720x720_5s":
        return re.sub(r"Audio:\s*(.*)", r"<AUDCAP>\1<ENDAUDCAP>", prompt, flags=re.S)
    return re.sub(r"<AUDCAP>(.*?)<ENDAUDCAP>", r"Audio: \1", prompt, flags=re.S)


@dataclass
class FusionTrainingConfig:
    train_root: str
    ckpt_dir: str
    output_dir: str
    model_name: str = "960x960_10s"
    device: int = 0
    dtype: str = "bf16"  # "bf16" | "fp32"
    num_workers: int = 2
    batch_size: int = 1
    grad_accum_steps: int = 1
    max_train_steps: int = 1000
    lr: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    log_every: int = 10
    save_every: int = 200
    resume: str | None = None
    seed: int = 42
    trainable_scope: str = "fusion_only"  # "fusion_only" | "full"
    distributed_mode: str = "auto"  # "auto" | "none" | "ddp" | "fsdp"
    ddp_find_unused_parameters: bool = False
    fsdp_sharding_strategy: str = "full_shard"  # "full_shard" | "shard_grad_op" | "no_shard"
    fsdp_use_orig_params: bool = True
    fsdp_cpu_offload: bool = False
    save_code_snapshot: bool = True
    code_snapshot_max_file_mb: int = 0  # <=0 means unlimited
    use_tensorboard: bool = False
    tensorboard_subdir: str = "tensorboard"
    tensorboard_flush_secs: int = 30
    tensorboard_log_every: int = 1
    caption_dropout: float = 0.0
    audio_loss_weight: float = 1.0
    video_loss_weight: float = 1.0
    flow_snr_type: str = "lognorm"  # "uniform" | "lognorm"
    flow_shift: float = 3.0
    flow_reverse: bool = True
    flow_min_t: float = 0.0
    flow_max_t: float = 1.0
    video_supervision_tail: int = 9  # YUME-style tail supervision, <=0 disables.
    frames: int = 33
    frame_step: int = 1
    height: int = 704
    width: int = 1280
    audio_seconds: float = 10.0
    use_structured_control: bool = False
    enable_gradient_checkpointing: bool = False

    def validate(self) -> None:
        if self.model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model_name={self.model_name}.")
        if self.batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("batch_size and grad_accum_steps must be > 0.")
        if self.max_train_steps <= 0:
            raise ValueError("max_train_steps must be > 0.")
        if self.trainable_scope not in {"fusion_only", "full"}:
            raise ValueError("trainable_scope must be 'fusion_only' or 'full'.")
        if self.distributed_mode not in {"auto", "none", "ddp", "fsdp"}:
            raise ValueError("distributed_mode must be one of: auto, none, ddp, fsdp.")
        if self.fsdp_sharding_strategy not in {"full_shard", "shard_grad_op", "no_shard"}:
            raise ValueError("fsdp_sharding_strategy must be one of: full_shard, shard_grad_op, no_shard.")
        if self.code_snapshot_max_file_mb < 0:
            raise ValueError("code_snapshot_max_file_mb must be >= 0.")
        if self.tensorboard_flush_secs <= 0:
            raise ValueError("tensorboard_flush_secs must be > 0.")
        if self.tensorboard_log_every <= 0:
            raise ValueError("tensorboard_log_every must be > 0.")
        if self.flow_snr_type not in {"uniform", "lognorm"}:
            raise ValueError("flow_snr_type must be 'uniform' or 'lognorm'.")
        if self.flow_shift <= 0:
            raise ValueError("flow_shift must be > 0.")
        if self.flow_max_t <= self.flow_min_t:
            raise ValueError("flow_max_t must be > flow_min_t.")


class FusionTrainer:
    def __init__(self, cfg: FusionTrainingConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        if not torch.cuda.is_available():
            raise RuntimeError("Fusion training currently requires CUDA, but no CUDA device is available.")
        self.dist: DistributedContext = init_distributed(
            requested_mode=cfg.distributed_mode,
            default_device=cfg.device,
        )
        self.device_id = self.dist.local_rank
        self.device = torch.device(f"cuda:{self.device_id}")
        self.dtype = torch.bfloat16 if cfg.dtype == "bf16" else torch.float32
        self.spec = MODEL_SPECS[cfg.model_name]
        self.use_amp = self.dtype != torch.float32
        self.autocast_dtype = torch.bfloat16
        self.flow_cfg = YumeFlowMatchingConfig(
            snr_type=cfg.flow_snr_type,
            shift=cfg.flow_shift,
            reverse=cfg.flow_reverse,
            min_t=cfg.flow_min_t,
            max_t=cfg.flow_max_t,
        )
        self.project_root = Path(__file__).resolve().parents[2]
        self.log_dir = Path(cfg.output_dir) / "logs"
        self.train_log_path = self.log_dir / "train.log"
        self.run_config_path = self.log_dir / "run_config.json"
        self.code_snapshot_path = self.log_dir / "code_snapshot.log"
        self.tensorboard_dir = self.log_dir / cfg.tensorboard_subdir
        self.tb_writer = None
        self._setup_logging()

        self.global_step = 0
        self.resume_extra: dict[str, Any] = {}
        self.resume_payload: dict | None = None
        if cfg.resume:
            self.resume_payload = load_training_payload(cfg.resume, map_location="cpu")
            self.global_step = int(self.resume_payload.get("step", 0))
            self.resume_extra = dict(self.resume_payload.get("extra", {}))

        seed = cfg.seed + self.dist.rank
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        self.model, self.text_model, self.video_vae, self.audio_preprocessor = self._build_models()
        self._set_trainable_parameters()
        if self.resume_payload is not None:
            self.model.load_state_dict(self.resume_payload["model"], strict=False)

        self.model = wrap_model_for_distributed(
            self.model,
            ctx=self.dist,
            dtype=self.dtype,
            ddp_find_unused_parameters=cfg.ddp_find_unused_parameters,
            fsdp_sharding_strategy=cfg.fsdp_sharding_strategy,
            fsdp_use_orig_params=cfg.fsdp_use_orig_params,
            fsdp_cpu_offload=cfg.fsdp_cpu_offload,
        )
        self.dataset, self.loader, self.train_sampler = self._build_data()
        self.data_epoch = 0
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(self.data_epoch)
        self.optimizer = self._build_optimizer()
        if self.resume_payload is not None and "optimizer" in self.resume_payload:
            if self.dist.mode in {"none", "ddp"}:
                self.optimizer.load_state_dict(self.resume_payload["optimizer"])
            elif self.dist.is_main_process:
                print("Skipping optimizer state restore in FSDP mode (skeleton implementation).")

        self._save_reproducibility_artifacts()
        barrier(self.dist)

        self._log(
            "[runtime]",
            {
                "mode": self.dist.mode,
                "world_size": self.dist.world_size,
                "rank": self.dist.rank,
                "local_rank": self.dist.local_rank,
                "device": str(self.device),
                "resume_step": self.global_step,
            },
        )

    def _setup_logging(self) -> None:
        if not self.dist.is_main_process:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.train_log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n=== Training Session {datetime.now().isoformat()} ===\n")
        if self.cfg.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except Exception as e:
                raise RuntimeError(
                    "TensorBoard is enabled but unavailable. Install with `pip install tensorboard`."
                ) from e
            self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
            self.tb_writer = SummaryWriter(
                log_dir=str(self.tensorboard_dir),
                flush_secs=self.cfg.tensorboard_flush_secs,
            )

    def _log(self, *args, **kwargs) -> None:
        if self.dist.is_main_process:
            msg = " ".join(str(x) for x in args)
            print(msg, **kwargs)
            with self.train_log_path.open("a", encoding="utf-8") as f:
                f.write(msg + "\n")

    def _tb_add_scalar(self, name: str, value: float, step: int) -> None:
        if self.tb_writer is None or not self.dist.is_main_process:
            return
        self.tb_writer.add_scalar(name, float(value), step)

    def _save_reproducibility_artifacts(self) -> None:
        if not self.dist.is_main_process:
            return
        run_config = {
            "time": datetime.now().isoformat(),
            "config": self.cfg.__dict__,
            "distributed": {
                "mode": self.dist.mode,
                "rank": self.dist.rank,
                "local_rank": self.dist.local_rank,
                "world_size": self.dist.world_size,
            },
            "env": {
                "WORLD_SIZE": os.environ.get("WORLD_SIZE"),
                "RANK": os.environ.get("RANK"),
                "LOCAL_RANK": os.environ.get("LOCAL_RANK"),
            },
        }
        self.run_config_path.write_text(
            json.dumps(run_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._log(f"[repro] wrote run config -> {self.run_config_path}")
        if self.tb_writer is not None:
            self.tb_writer.add_text("run/config_json", json.dumps(run_config, ensure_ascii=False, indent=2), global_step=0)
        if self.cfg.save_code_snapshot:
            self._write_code_snapshot_log()

    def _write_code_snapshot_log(self) -> None:
        include_root = self.project_root
        max_bytes = (
            int(self.cfg.code_snapshot_max_file_mb * 1024 * 1024)
            if self.cfg.code_snapshot_max_file_mb > 0
            else None
        )
        binary_suffixes = {
            ".pt",
            ".pth",
            ".safetensors",
            ".bin",
            ".mp4",
            ".mov",
            ".avi",
            ".mkv",
            ".webm",
            ".wav",
            ".flac",
            ".mp3",
            ".ogg",
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".zip",
            ".tar",
            ".gz",
            ".bz2",
            ".xz",
            ".7z",
            ".pdf",
            ".npy",
            ".npz",
            ".ckpt",
            ".onnx",
            ".so",
            ".dylib",
            ".DS_Store",
        }
        excluded_dir_names = {
            "__pycache__",
            ".git",
            ".idea",
            ".vscode",
            ".mypy_cache",
            ".pytest_cache",
            ".ruff_cache",
        }
        output_dir_resolved = Path(self.cfg.output_dir).resolve()
        log_dir_resolved = self.log_dir.resolve()
        lines: list[str] = []
        lines.append(f"# Code Snapshot\n")
        lines.append(f"# generated_at: {datetime.now().isoformat()}\n")
        lines.append(f"# project_root: {self.project_root}\n")
        lines.append(f"# max_file_mb: {self.cfg.code_snapshot_max_file_mb}\n\n")

        file_count = 0
        skipped_count = 0

        for p in sorted(include_root.rglob("*")):
            if not p.is_file():
                continue
            if any(part in excluded_dir_names for part in p.parts):
                continue

            p_resolved = p.resolve()
            if output_dir_resolved in p_resolved.parents:
                continue
            if log_dir_resolved in p_resolved.parents:
                continue

            if p.suffix.lower() in binary_suffixes:
                skipped_count += 1
                continue

            try:
                stat = p.stat()
            except OSError:
                skipped_count += 1
                continue
            if max_bytes is not None and stat.st_size > max_bytes:
                skipped_count += 1
                continue

            try:
                data = p.read_bytes()
            except OSError:
                skipped_count += 1
                continue
            if b"\x00" in data:
                skipped_count += 1
                continue

            try:
                text = data.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                try:
                    text = data.decode("utf-8", errors="replace")
                except Exception:
                    skipped_count += 1
                    continue

            rel = p.relative_to(self.project_root)
            sha = hashlib.sha256(data).hexdigest()
            lines.append(f"## FILE: {rel}\n")
            lines.append(f"## SHA256: {sha}\n")
            lines.append("```text\n")
            lines.append(text)
            if not text.endswith("\n"):
                lines.append("\n")
            lines.append("```\n\n")
            file_count += 1

        lines.append(f"# summary: files={file_count}, skipped={skipped_count}\n")
        self.code_snapshot_path.write_text("".join(lines), encoding="utf-8")
        self._log(f"[repro] wrote code snapshot -> {self.code_snapshot_path} (files={file_count}, skipped={skipped_count})")

    def shutdown(self) -> None:
        if self.tb_writer is not None and self.dist.is_main_process:
            self.tb_writer.flush()
            self.tb_writer.close()
            self.tb_writer = None
        cleanup_distributed(self.dist)

    def _build_models(self):
        from ovi.utils.model_loading_utils import (
            init_fusion_score_model_ovi,
            init_text_model,
            init_wan_vae_2_2,
            load_fusion_checkpoint,
        )

        model, _, _ = init_fusion_score_model_ovi(rank=self.device_id, meta_init=False)
        ckpt_path = os.path.join(self.cfg.ckpt_dir, "Ovi", _fusion_ckpt_name(self.cfg.model_name))
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Fusion checkpoint not found: {ckpt_path}")
        load_fusion_checkpoint(model, checkpoint_path=ckpt_path, from_meta=False)
        model = model.to(device=self.device, dtype=self.dtype).train()
        if hasattr(model, "set_gradient_checkpointing"):
            model.set_gradient_checkpointing(self.cfg.enable_gradient_checkpointing)

        text_model = init_text_model(self.cfg.ckpt_dir, rank=self.device_id, cpu_offload=False)
        text_model.model = text_model.model.to(device=self.device, dtype=torch.bfloat16).eval()
        text_model.model.requires_grad_(False)

        video_vae = init_wan_vae_2_2(self.cfg.ckpt_dir, rank=self.device_id)
        video_vae.model = video_vae.model.to(device=self.device, dtype=torch.bfloat16).eval()
        video_vae.model.requires_grad_(False)

        audio_preprocessor = MMAudioPreprocessor.from_ckpt_dir(
            ckpt_dir=self.cfg.ckpt_dir,
            device=self.device_id,
            dtype=torch.bfloat16,
            config=MMAudioPreprocessConfig(
                sample_rate=16_000,
                duration_seconds=self.cfg.audio_seconds,
                target_latent_length=self.spec.audio_latent_length,
            ),
        )
        return model, text_model, video_vae, audio_preprocessor

    def _build_data(self):
        dataset = YumeAlignedAVDataset(
            root_dir=self.cfg.train_root,
            height=self.cfg.height,
            width=self.cfg.width,
            n_sample_frames=self.cfg.frames,
            sample_rate=self.cfg.frame_step,
            audio_duration_seconds=self.cfg.audio_seconds,
            include_yume_prompt=True,
            return_audio_latents=False,
        )
        sampler = None
        shuffle = True
        if self.dist.enabled:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.dist.world_size,
                rank=self.dist.rank,
                shuffle=True,
                drop_last=True,
            )
            shuffle = False

        loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            persistent_workers=self.cfg.num_workers > 0,
            drop_last=True,
            collate_fn=collate_yume_av,
        )
        return dataset, loader, sampler

    def _set_trainable_parameters(self) -> None:
        if self.cfg.trainable_scope == "full":
            for p in self.model.parameters():
                p.requires_grad_(True)
            return

        # Default: train only fusion-related parameters for stable finetuning.
        found = 0
        for name, p in self.model.named_parameters():
            req = "fusion" in name
            p.requires_grad_(req)
            if req and p.requires_grad:
                found += 1
        if found == 0:
            raise RuntimeError("No trainable parameters selected (fusion_only).")

    def _build_optimizer(self) -> torch.optim.Optimizer:
        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not self.trainable_params:
            raise RuntimeError("No trainable parameters found when building optimizer.")
        return torch.optim.AdamW(self.trainable_params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

    def _maybe_drop_captions(self, captions: list[str]) -> list[str]:
        if self.cfg.caption_dropout <= 0.0:
            return captions
        probs = torch.rand(len(captions))
        return ["" if float(probs[i]) < self.cfg.caption_dropout else captions[i] for i in range(len(captions))]

    def _encode_video_latents(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: [B, T, C, H, W] in [-1, 1]
        frames = int(pixel_values.size(1))
        aligned_frames = (frames // 4) * 4 + 1
        if aligned_frames > frames:
            aligned_frames -= 4
        if aligned_frames > 0 and aligned_frames != frames:
            pixel_values = pixel_values[:, :aligned_frames]

        video = pixel_values.permute(0, 2, 1, 3, 4).contiguous().to(device=self.device, dtype=self.dtype)
        latents = self.video_vae.wrapped_encode(video).to(self.dtype)  # [B, C, F, H, W]
        if latents.size(2) > self.spec.video_latent_length:
            latents = latents[:, :, : self.spec.video_latent_length]
        elif latents.size(2) < self.spec.video_latent_length:
            pad = latents.new_zeros(
                (latents.size(0), latents.size(1), self.spec.video_latent_length - latents.size(2), latents.size(3), latents.size(4))
            )
            latents = torch.cat([latents, pad], dim=2)
        return latents

    def _encode_audio_latents(self, audio_waveform: torch.Tensor) -> torch.Tensor:
        # audio_waveform: [B, 1, T]
        return self.audio_preprocessor.encode_waveform(audio_waveform.squeeze(1))  # [B, L, C]

    def _build_control_inputs(self, batch: dict[str, Any]) -> Any:
        if not self.cfg.use_structured_control:
            return None
        keys = batch["keys"]
        mouse = batch["mouse"]
        # Build an in-dim control tensor [B, C] so it works with current checkpoints
        # without requiring new control projection weights.
        key_ids = torch.tensor([self._stable_unit_value(k) for k in keys], device=self.device, dtype=self.dtype)
        mouse_ids = torch.tensor([self._stable_unit_value(m) for m in mouse], device=self.device, dtype=self.dtype)
        model_core = unwrap_model(self.model)
        dim = int(model_core.video_model.dim)
        control = torch.zeros((len(keys), dim), device=self.device, dtype=self.dtype)
        control[:, 0] = key_ids
        control[:, 1] = mouse_ids
        return control

    @staticmethod
    def _stable_unit_value(text: str | None) -> float:
        if not text:
            return 0.0
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest()
        value = int.from_bytes(digest, "big")
        return float(value) / float(2**32 - 1)

    def _compute_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        with torch.no_grad():
            video_latents = self._encode_video_latents(batch["pixel_values"])
            audio_latents = self._encode_audio_latents(batch["audio_waveform"])

            captions = self._maybe_drop_captions(batch["caption"])
            captions = [_format_prompt_for_model(self.cfg.model_name, t) for t in captions]
            text_embeddings = self.text_model(captions, self.text_model.device)
            text_embeddings = [emb.to(self.dtype).to(self.device) for emb in text_embeddings]

        bsz = video_latents.size(0)
        t, noisy_video, noisy_audio, target_video, target_audio = add_yume_transport_noise(
            video_latents,
            audio_latents,
            cfg=self.flow_cfg,
        )
        model_t = t * 1000.0

        model_core = unwrap_model(self.model)
        patch_h, patch_w = model_core.video_model.patch_size[1], model_core.video_model.patch_size[2]
        video_seq_len = noisy_video.shape[2] * noisy_video.shape[3] * noisy_video.shape[4] // (patch_h * patch_w)
        audio_seq_len = noisy_audio.shape[1]

        pred_video, pred_audio = self.model(
            vid=[noisy_video[i] for i in range(bsz)],
            audio=[noisy_audio[i] for i in range(bsz)],
            t=model_t.to(device=self.device, dtype=torch.float32),
            vid_context=text_embeddings,
            audio_context=text_embeddings,
            vid_seq_len=video_seq_len,
            audio_seq_len=audio_seq_len,
            first_frame_is_clean=False,
            control_inputs=self._build_control_inputs(batch),
        )
        pred_video = torch.stack(pred_video, dim=0)
        pred_audio = torch.stack(pred_audio, dim=0)

        if self.cfg.video_supervision_tail > 0:
            tail = min(self.cfg.video_supervision_tail, pred_video.size(2))
            pred_video = pred_video[:, :, -tail:]
            target_video = target_video[:, :, -tail:]

        loss_video = F.mse_loss(pred_video, target_video)
        loss_audio = F.mse_loss(pred_audio, target_audio)
        return self.cfg.video_loss_weight * loss_video + self.cfg.audio_loss_weight * loss_audio

    def train(self) -> None:
        self.model.train()
        loader_iter = iter(self.loader)

        running_loss = 0.0
        try:
            while self.global_step < self.cfg.max_train_steps:
                self.optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                for micro_step in range(self.cfg.grad_accum_steps):
                    try:
                        batch = next(loader_iter)
                    except StopIteration:
                        self.data_epoch += 1
                        if self.train_sampler is not None:
                            self.train_sampler.set_epoch(self.data_epoch)
                        loader_iter = iter(self.loader)
                        batch = next(loader_iter)

                    should_sync = micro_step == (self.cfg.grad_accum_steps - 1)
                    with maybe_no_sync(self.model, enabled=(self.dist.enabled and not should_sync)):
                        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.autocast_dtype):
                            loss = self._compute_loss(batch) / self.cfg.grad_accum_steps
                        loss.backward()
                    accum_loss += float(loss.detach().item())

                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.cfg.max_grad_norm)
                self.optimizer.step()

                self.global_step += 1

                step_loss = torch.tensor([accum_loss], device=self.device, dtype=torch.float32)
                step_loss = reduce_mean(step_loss, self.dist)
                step_loss_value = float(step_loss.item())
                running_loss += step_loss_value

                if self.global_step % self.cfg.tensorboard_log_every == 0:
                    self._tb_add_scalar("train/loss_step", step_loss_value, self.global_step)
                    self._tb_add_scalar("train/lr", float(self.optimizer.param_groups[0]["lr"]), self.global_step)

                if self.global_step % self.cfg.log_every == 0:
                    avg = running_loss / self.cfg.log_every
                    running_loss = 0.0
                    self._log(f"[step {self.global_step}] loss={avg:.6f}")
                    self._tb_add_scalar("train/loss_avg", avg, self.global_step)

                if self.global_step % self.cfg.save_every == 0:
                    ckpt = save_training_state(
                        output_dir=self.cfg.output_dir,
                        step=self.global_step,
                        model=self.model,
                        optimizer=self.optimizer,
                        extra={
                            "model_name": self.cfg.model_name,
                            "distributed_mode": self.dist.mode,
                            "world_size": self.dist.world_size,
                            "optimizer_saved": self.dist.mode != "fsdp",
                        },
                        is_main_process=self.dist.is_main_process,
                        save_optimizer=self.dist.mode != "fsdp",
                    )
                    if self.dist.is_main_process and ckpt:
                        self._log(f"Saved checkpoint: {ckpt}")
                    barrier(self.dist)
        finally:
            self.shutdown()
