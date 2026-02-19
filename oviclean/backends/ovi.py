from __future__ import annotations

import os
import re
from typing import Any

import torch

from ..config import MODEL_SPECS
from .base import Backend, EncodedConditioning

YUME_KEY_TO_TEXT: dict[str, str] = {
    "W": "Person moves forward (W).",
    "A": "Person moves left (A).",
    "S": "Person moves backward (S).",
    "D": "Person moves right (D).",
    "W+A": "Person moves forward and left (W+A).",
    "W+D": "Person moves forward and right (W+D).",
    "S+D": "Person moves backward and right (S+D).",
    "S+A": "Person moves backward and left (S+A).",
    "None": "Person stands still (·).",
    "·": "Person stands still (·).",
}

YUME_MOUSE_TO_TEXT: dict[str, str] = {
    "→": "Camera turns right (→).",
    "←": "Camera turns left (←).",
    "↑": "Camera tilts up (↑).",
    "↓": "Camera tilts down (↓).",
    "↑→": "Camera tilts up and turns right (↑→).",
    "↑←": "Camera tilts up and turns left (↑←).",
    "↓→": "Camera tilts down and turns right (↓→).",
    "↓←": "Camera tilts down and turns left (↓←).",
    "·": "Camera remains still (·).",
}


def _format_prompt_for_model(model_name: str, prompt: str) -> str:
    if model_name == "720x720_5s":
        return re.sub(r"Audio:\s*(.*)", r"<AUDCAP>\1<ENDAUDCAP>", prompt, flags=re.S)
    return re.sub(r"<AUDCAP>(.*?)<ENDAUDCAP>", r"Audio: \1", prompt, flags=re.S)


def _compose_prompt_controls(
    *,
    control_prompt_text: str,
    yume_keys: str | None,
    yume_mouse: str | None,
) -> str:
    parts: list[str] = []
    if control_prompt_text.strip():
        parts.append(control_prompt_text.strip())
    if yume_keys:
        parts.append(YUME_KEY_TO_TEXT.get(yume_keys, f"Person control keys: {yume_keys}."))
    if yume_mouse:
        parts.append(YUME_MOUSE_TO_TEXT.get(yume_mouse, f"Camera control: {yume_mouse}."))
    return " ".join(parts)


def _fusion_ckpt_name(model_name: str) -> str:
    mapping = {
        "720x720_5s": "model.safetensors",
        "960x960_5s": "model_960x960.safetensors",
        "960x960_10s": "model_960x960_10s.safetensors",
    }
    if model_name not in mapping:
        raise ValueError(f"Unsupported model_name={model_name}")
    return mapping[model_name]


class OviBackend(Backend):
    """
    Real Ovi backend: reuses Ovi model code and checkpoint format.
    """

    def __init__(
        self,
        *,
        ckpt_dir: str,
        model_name: str,
        device: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(device=device, dtype=dtype)

        from ovi.utils.model_loading_utils import (
            init_fusion_score_model_ovi,
            init_mmaudio_vae,
            init_text_model,
            init_wan_vae_2_2,
            load_fusion_checkpoint,
        )

        self.model_name = model_name
        self.model_spec = MODEL_SPECS[model_name]

        model, video_config, audio_config = init_fusion_score_model_ovi(rank=device, meta_init=False)
        ckpt_path = os.path.join(ckpt_dir, "Ovi", _fusion_ckpt_name(model_name))
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Fusion checkpoint not found: {ckpt_path}")
        load_fusion_checkpoint(model, checkpoint_path=ckpt_path, from_meta=False)
        self.model = model.to(device=device, dtype=dtype).eval()
        self.model.set_rope_params()

        self.text_model = init_text_model(ckpt_dir, rank=device, cpu_offload=False)
        self.text_model.model = self.text_model.model.to(device=device, dtype=torch.bfloat16).eval()

        self.vae_video = init_wan_vae_2_2(ckpt_dir, rank=device)
        self.vae_video.model = self.vae_video.model.to(device=device, dtype=torch.bfloat16).eval()
        self.vae_video.model.requires_grad_(False)

        self.vae_audio = init_mmaudio_vae(ckpt_dir, rank=device).to(device=device, dtype=torch.bfloat16).eval()
        self.vae_audio.requires_grad_(False)

        self._video_in_dim = int(video_config["in_dim"])
        self._audio_in_dim = int(audio_config["in_dim"])

    @property
    def video_in_dim(self) -> int:
        return self._video_in_dim

    @property
    def audio_in_dim(self) -> int:
        return self._audio_in_dim

    @property
    def video_patch_hw(self) -> tuple[int, int]:
        return (
            int(self.model.video_model.patch_size[1]),
            int(self.model.video_model.patch_size[2]),
        )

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
        prompt_controls = _compose_prompt_controls(
            control_prompt_text=control_prompt_text,
            yume_keys=yume_keys,
            yume_mouse=yume_mouse,
        )
        if prompt_controls:
            text_prompt = f"{text_prompt.rstrip()} {prompt_controls}".strip()
        prompt = _format_prompt_for_model(self.model_name, text_prompt)
        text_embeddings = self.text_model(
            [prompt, video_negative_prompt, audio_negative_prompt],
            self.text_model.device,
        )
        text_embeddings = [emb.to(self.dtype).to(self.device) for emb in text_embeddings]
        return EncodedConditioning(
            video_pos=text_embeddings[0],
            video_neg=text_embeddings[1],
            audio_pos=text_embeddings[0],
            audio_neg=text_embeddings[2],
        )

    def encode_first_frame(
        self,
        *,
        image_path: str,
        target_area: int,
    ) -> torch.Tensor:
        from ovi.utils.processing_utils import preprocess_image_tensor

        first_frame = preprocess_image_tensor(
            image_path,
            self.device,
            self.dtype,
            resize_total_area=target_area,
        )
        return self.vae_video.wrapped_encode(first_frame[:, :, None]).to(self.dtype).squeeze(0)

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
        patch_h, patch_w = self.video_patch_hw
        video_seq_len = video_latent.shape[1] * video_latent.shape[2] * video_latent.shape[3] // (patch_h * patch_w)
        audio_seq_len = audio_latent.shape[0]

        pos_args = {
            "audio_context": [conditioning.audio_pos],
            "vid_context": [conditioning.video_pos],
            "vid_seq_len": video_seq_len,
            "audio_seq_len": audio_seq_len,
            "first_frame_is_clean": is_i2v,
            "control_inputs": control_inputs,
        }
        pred_vid_pos, pred_audio_pos = self.model(
            vid=[video_latent],
            audio=[audio_latent],
            t=timestep,
            **pos_args,
        )

        neg_args = {
            "audio_context": [conditioning.audio_neg],
            "vid_context": [conditioning.video_neg],
            "vid_seq_len": video_seq_len,
            "audio_seq_len": audio_seq_len,
            "first_frame_is_clean": is_i2v,
            "slg_layer": slg_layer,
            "control_inputs": control_inputs,
        }
        pred_vid_neg, pred_audio_neg = self.model(
            vid=[video_latent],
            audio=[audio_latent],
            t=timestep,
            **neg_args,
        )

        pred_video = pred_vid_neg[0] + video_guidance_scale * (pred_vid_pos[0] - pred_vid_neg[0])
        pred_audio = pred_audio_neg[0] + audio_guidance_scale * (pred_audio_pos[0] - pred_audio_neg[0])
        return pred_video, pred_audio

    def decode_video(self, video_latent: torch.Tensor) -> torch.Tensor:
        return self.vae_video.wrapped_decode(video_latent.unsqueeze(0)).squeeze(0).to(torch.float32).cpu()

    def decode_audio(self, audio_latent: torch.Tensor) -> torch.Tensor:
        x = self.vae_audio.wrapped_decode(audio_latent.unsqueeze(0).transpose(1, 2))
        return x.squeeze().to(torch.float32).cpu()
