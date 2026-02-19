from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class EncodedConditioning:
    video_pos: torch.Tensor
    video_neg: torch.Tensor
    audio_pos: torch.Tensor
    audio_neg: torch.Tensor


class Backend(ABC):
    """
    Backend contract for dual-branch (video/audio) generation.
    OviClean engine only talks to this interface.
    """

    def __init__(self, *, device: int, dtype: torch.dtype) -> None:
        self.device = device
        self.dtype = dtype

    @property
    @abstractmethod
    def video_in_dim(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def audio_in_dim(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def video_patch_hw(self) -> tuple[int, int]:
        raise NotImplementedError

    @abstractmethod
    def encode_conditioning(
        self,
        *,
        text_prompt: str,
        video_negative_prompt: str,
        audio_negative_prompt: str,
        control_prompt_text: str,
        yume_keys: str | None,
        yume_mouse: str | None,
    ) -> EncodedConditioning:
        raise NotImplementedError

    @abstractmethod
    def encode_first_frame(
        self,
        *,
        image_path: str,
        target_area: int,
    ) -> torch.Tensor:
        """
        Returns [C, 1, H, W] latent for first frame conditioning.
        """
        raise NotImplementedError

    @abstractmethod
    def predict_noise(
        self,
        *,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        timestep: torch.Tensor,
        conditioning: EncodedConditioning,
        is_i2v: bool,
        slg_layer: int,
        video_guidance_scale: float,
        audio_guidance_scale: float,
        control_inputs: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns guided prediction pair:
        - video prediction [C, F, H, W]
        - audio prediction [L, C]
        """
        raise NotImplementedError

    @abstractmethod
    def decode_video(self, video_latent: torch.Tensor) -> torch.Tensor:
        """
        Input: [C, F, H, W]
        Output: [3, F, H, W] in [-1, 1] or [0, 1]
        """
        raise NotImplementedError

    @abstractmethod
    def decode_audio(self, audio_latent: torch.Tensor) -> torch.Tensor:
        """
        Input: [L, C]
        Output: [T]
        """
        raise NotImplementedError
