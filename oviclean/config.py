from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final


@dataclass(frozen=True)
class ModelSpec:
    video_latent_length: int
    audio_latent_length: int
    video_area: int


MODEL_SPECS: Final[dict[str, ModelSpec]] = {
    "720x720_5s": ModelSpec(video_latent_length=31, audio_latent_length=157, video_area=720 * 720),
    "960x960_5s": ModelSpec(video_latent_length=31, audio_latent_length=157, video_area=960 * 960),
    "960x960_10s": ModelSpec(video_latent_length=61, audio_latent_length=314, video_area=960 * 960),
}


@dataclass
class RuntimeConfig:
    ckpt_dir: str = "./ckpts"
    model_name: str = "960x960_10s"
    device: int = 0
    target_dtype: str = "bf16"  # "bf16" | "fp32"


@dataclass
class GenerationRequest:
    text_prompt: str
    image_path: str | None = None
    video_frame_height: int = 704
    video_frame_width: int = 1280
    seed: int = 100
    sample_steps: int = 50
    shift: float = 5.0
    video_guidance_scale: float = 4.0
    audio_guidance_scale: float = 3.0
    slg_layer: int = 11
    video_negative_prompt: str = ""
    audio_negative_prompt: str = ""
    control_prompt_text: str = ""
    yume_keys: str | None = None
    yume_mouse: str | None = None
    control_inputs: Any = None

    def validate(self) -> None:
        if not self.text_prompt or not self.text_prompt.strip():
            raise ValueError("text_prompt must be non-empty.")
        if self.sample_steps <= 0:
            raise ValueError("sample_steps must be > 0.")
        if self.video_frame_height <= 0 or self.video_frame_width <= 0:
            raise ValueError("video_frame_height and video_frame_width must be > 0.")
