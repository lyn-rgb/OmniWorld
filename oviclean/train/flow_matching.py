from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class YumeFlowMatchingConfig:
    """
    YUME-style transport sampling knobs.

    The default values align with YUME's `load_denoiser()` setup:
    - snr_type=lognorm
    - shift=3.0
    - reverse=True
    """

    snr_type: str = "lognorm"  # "uniform" | "lognorm"
    shift: float = 3.0
    reverse: bool = True
    min_t: float = 0.0
    max_t: float = 1.0


def sample_yume_timesteps(
    batch_size: int,
    *,
    device: torch.device,
    cfg: YumeFlowMatchingConfig,
) -> torch.Tensor:
    if cfg.snr_type == "uniform":
        t = torch.rand((batch_size,), device=device, dtype=torch.float32)
    elif cfg.snr_type == "lognorm":
        u = torch.randn((batch_size,), device=device, dtype=torch.float32)
        t = torch.sigmoid(u)
    else:
        raise ValueError(f"Unsupported snr_type={cfg.snr_type}.")

    if cfg.max_t <= cfg.min_t:
        raise ValueError(f"Invalid t range: min_t={cfg.min_t}, max_t={cfg.max_t}.")
    t = t * (cfg.max_t - cfg.min_t) + cfg.min_t

    if cfg.shift != 1.0:
        if cfg.reverse:
            # YUME reverse transport: xt=(1-t)*x1 + t*x0
            t = (cfg.shift * t) / (1.0 + (cfg.shift - 1.0) * t)
        else:
            # Forward-form shift
            t = t / (cfg.shift - (cfg.shift - 1.0) * t)
    return t.clamp(0.0, 1.0)


def add_flow_matching_noise(
    clean_video: torch.Tensor,
    clean_audio: torch.Tensor,
    *,
    sigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Flow matching noising:
    x_t = (1 - sigma) * x_0 + sigma * eps
    target velocity v = eps - x_0

    clean_video: [B, C, F, H, W]
    clean_audio: [B, L, C]
    sigma: [B] in [0, 1]
    """
    if sigma.ndim != 1:
        raise ValueError(f"sigma must be [B], got shape={tuple(sigma.shape)}")
    if clean_video.size(0) != sigma.size(0) or clean_audio.size(0) != sigma.size(0):
        raise ValueError("Batch size mismatch between clean latents and sigma.")

    noise_video = torch.randn_like(clean_video)
    noise_audio = torch.randn_like(clean_audio)

    s_video = sigma.view(-1, 1, 1, 1, 1)
    s_audio = sigma.view(-1, 1, 1)

    noisy_video = (1.0 - s_video) * clean_video + s_video * noise_video
    noisy_audio = (1.0 - s_audio) * clean_audio + s_audio * noise_audio

    target_video = noise_video - clean_video
    target_audio = noise_audio - clean_audio
    return noisy_video, noisy_audio, target_video, target_audio


def add_yume_transport_noise(
    clean_video: torch.Tensor,
    clean_audio: torch.Tensor,
    *,
    cfg: YumeFlowMatchingConfig,
    t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    YUME-style linear transport plan.

    For reverse=True (YUME default):
      xt = (1 - t) * x1 + t * x0
      ut = x0 - x1
    """
    if clean_video.size(0) != clean_audio.size(0):
        raise ValueError("Batch size mismatch between clean_video and clean_audio.")
    bsz = clean_video.size(0)
    if t is None:
        t = sample_yume_timesteps(bsz, device=clean_video.device, cfg=cfg)
    if t.ndim != 1 or t.size(0) != bsz:
        raise ValueError(f"t must be [B], got shape={tuple(t.shape)} for B={bsz}.")

    x0_video = torch.randn_like(clean_video)
    x0_audio = torch.randn_like(clean_audio)

    t_video = t.to(dtype=clean_video.dtype).view(-1, 1, 1, 1, 1)
    t_audio = t.to(dtype=clean_audio.dtype).view(-1, 1, 1)

    if cfg.reverse:
        alpha_video, sigma_video = 1.0 - t_video, t_video
        alpha_audio, sigma_audio = 1.0 - t_audio, t_audio
        d_alpha = -1.0
        d_sigma = 1.0
    else:
        alpha_video, sigma_video = t_video, 1.0 - t_video
        alpha_audio, sigma_audio = t_audio, 1.0 - t_audio
        d_alpha = 1.0
        d_sigma = -1.0

    noisy_video = alpha_video * clean_video + sigma_video * x0_video
    noisy_audio = alpha_audio * clean_audio + sigma_audio * x0_audio
    target_video = d_alpha * clean_video + d_sigma * x0_video
    target_audio = d_alpha * clean_audio + d_sigma * x0_audio
    return t, noisy_video, noisy_audio, target_video, target_audio
