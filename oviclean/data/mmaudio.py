from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import signal


@dataclass(frozen=True)
class MMAudioPreprocessConfig:
    sample_rate: int = 16_000
    duration_seconds: float = 10.0
    peak_norm_eps: float = 1e-6
    expected_latent_channels: int = 20
    target_latent_length: int | None = None

    @property
    def target_num_samples(self) -> int:
        return int(round(self.sample_rate * self.duration_seconds))


class MMAudioPreprocessor:
    """
    Audio preprocessing and encoding adapter aligned with Ovi's MMAudio VAE input contract.

    Input to encoder:
    - shape: [B, T]
    - dtype: float32/bfloat16
    - range: [-1, 1]
    """

    def __init__(
        self,
        *,
        encoder: torch.nn.Module | None = None,
        config: MMAudioPreprocessConfig | None = None,
        device: int = 0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.config = config or MMAudioPreprocessConfig()
        self.device = device
        self.dtype = dtype
        self.encoder = encoder

    @classmethod
    def from_ckpt_dir(
        cls,
        *,
        ckpt_dir: str,
        device: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        config: MMAudioPreprocessConfig | None = None,
    ) -> "MMAudioPreprocessor":
        from ovi.utils.model_loading_utils import init_mmaudio_vae

        model = init_mmaudio_vae(ckpt_dir, rank=device).to(device=device, dtype=dtype).eval()
        model.requires_grad_(False)
        return cls(encoder=model, config=config, device=device, dtype=dtype)

    def _to_mono(self, audio: np.ndarray) -> np.ndarray:
        if audio.ndim == 1:
            return audio
        if audio.ndim == 2:
            # Keep time-major [T, C] and downmix to mono.
            if audio.shape[0] < audio.shape[1]:
                audio = audio.T
            return np.mean(audio, axis=1)
        raise ValueError(f"Unsupported audio shape: {audio.shape}")

    def _resample(self, audio: np.ndarray, source_sr: int) -> np.ndarray:
        if source_sr == self.config.sample_rate:
            return audio
        gcd = math.gcd(source_sr, self.config.sample_rate)
        up = self.config.sample_rate // gcd
        down = source_sr // gcd
        return signal.resample_poly(audio, up, down).astype(np.float32, copy=False)

    def _normalize(self, audio: np.ndarray) -> np.ndarray:
        audio = audio.astype(np.float32, copy=False)
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        if peak > self.config.peak_norm_eps:
            audio = audio / peak
        return np.clip(audio, -1.0, 1.0)

    def _align_num_samples(self, audio: np.ndarray) -> np.ndarray:
        target = self.config.target_num_samples
        if target <= 0:
            return audio
        if audio.shape[0] == target:
            return audio
        if audio.shape[0] > target:
            return audio[:target]
        pad = target - audio.shape[0]
        return np.pad(audio, (0, pad), mode="constant")

    def prepare_waveform(self, audio: np.ndarray | torch.Tensor, *, source_sr: int) -> torch.Tensor:
        if torch.is_tensor(audio):
            audio_np = audio.detach().cpu().float().numpy()
        else:
            audio_np = np.asarray(audio)

        audio_np = self._to_mono(audio_np)
        audio_np = self._resample(audio_np, source_sr)
        audio_np = self._normalize(audio_np)
        audio_np = self._align_num_samples(audio_np)
        return torch.from_numpy(audio_np).unsqueeze(0)  # [1, T]

    def _align_latent_length(self, latents: torch.Tensor) -> torch.Tensor:
        target_len = self.config.target_latent_length
        if target_len is None:
            return latents
        if latents.size(1) == target_len:
            return latents
        if latents.size(1) > target_len:
            return latents[:, :target_len]
        pad = latents.new_zeros((latents.size(0), target_len - latents.size(1), latents.size(2)))
        return torch.cat([latents, pad], dim=1)

    def encode_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.encoder is None:
            raise RuntimeError("MMAudio encoder is not initialized. Use from_ckpt_dir(...) first.")
        # waveform: [B, T]
        waveform = waveform.to(device=self.device, dtype=self.dtype)
        latents = self.encoder.wrapped_encode(waveform)
        if latents.ndim != 3:
            raise ValueError(f"Unexpected latent shape: {tuple(latents.shape)}")

        # FeaturesUtils returns [B, C, L] in practice; convert to Ovi fusion layout [B, L, C].
        if latents.size(1) == self.config.expected_latent_channels:
            latents = latents.transpose(1, 2)
        latents = self._align_latent_length(latents)
        return latents
