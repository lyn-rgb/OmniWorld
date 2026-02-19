from __future__ import annotations

from dataclasses import dataclass

import torch

from .backends.base import Backend, EncodedConditioning
from .backends.ovi import OviBackend
from .config import GenerationRequest, MODEL_SPECS, RuntimeConfig


@dataclass
class LatentState:
    video: torch.Tensor
    audio: torch.Tensor
    first_frame_latent: torch.Tensor | None


@dataclass
class GenerationOutput:
    video: torch.Tensor
    audio: torch.Tensor


class OviCleanEngine:
    """
    Independent dual-branch sampler.

    Key simplifications vs original Ovi implementation:
    - Backend interface hides model-specific details.
    - One latent state object instead of many parallel variables.
    - Straight pipeline: prepare -> sample -> decode.
    """

    def __init__(self, runtime: RuntimeConfig):
        if runtime.model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model_name={runtime.model_name}. Choices: {sorted(MODEL_SPECS.keys())}")
        self.runtime = runtime
        self.spec = MODEL_SPECS[runtime.model_name]
        self.device = runtime.device
        self.dtype = torch.bfloat16 if runtime.target_dtype == "bf16" else torch.float32
        self.backend = OviBackend(
            ckpt_dir=runtime.ckpt_dir,
            model_name=runtime.model_name,
            device=runtime.device,
            dtype=self.dtype,
        )

    @torch.inference_mode()
    def generate(self, request: GenerationRequest) -> GenerationOutput:
        request.validate()

        cond = self.backend.encode_conditioning(
            text_prompt=request.text_prompt,
            video_negative_prompt=request.video_negative_prompt,
            audio_negative_prompt=request.audio_negative_prompt,
            control_prompt_text=request.control_prompt_text,
            yume_keys=request.yume_keys,
            yume_mouse=request.yume_mouse,
        )
        latents = self._prepare_latents(request)
        sched_v, ts_v = self._build_scheduler(request)
        sched_a, ts_a = self._build_scheduler(request)

        self._sample_loop(
            request=request,
            cond=cond,
            latents=latents,
            scheduler_video=sched_v,
            timesteps_video=ts_v,
            scheduler_audio=sched_a,
            timesteps_audio=ts_a,
        )

        video = self.backend.decode_video(latents.video)
        audio = self.backend.decode_audio(latents.audio)
        return GenerationOutput(video=video, audio=audio)

    def _prepare_latents(self, request: GenerationRequest) -> LatentState:
        from math import sqrt

        first_frame_latent = None
        if request.image_path:
            first_frame_latent = self.backend.encode_first_frame(
                image_path=request.image_path,
                target_area=self.spec.video_area,
            )
            _, _, vh, vw = first_frame_latent.shape
        else:
            # Scale to target area and map to latent resolution (÷16)
            area = max(1, request.video_frame_height * request.video_frame_width)
            scale = sqrt(self.spec.video_area / area)
            h = max(32, int(round(request.video_frame_height * scale / 32) * 32))
            w = max(32, int(round(request.video_frame_width * scale / 32) * 32))
            vh, vw = h // 16, w // 16

        video = torch.randn(
            (self.backend.video_in_dim, self.spec.video_latent_length, vh, vw),
            device=self.device,
            dtype=self.dtype,
            generator=torch.Generator(device=self.device).manual_seed(request.seed),
        )
        audio = torch.randn(
            (self.spec.audio_latent_length, self.backend.audio_in_dim),
            device=self.device,
            dtype=self.dtype,
            generator=torch.Generator(device=self.device).manual_seed(request.seed),
        )
        return LatentState(video=video, audio=audio, first_frame_latent=first_frame_latent)

    def _sample_loop(
        self,
        *,
        request: GenerationRequest,
        cond: EncodedConditioning,
        latents: LatentState,
        scheduler_video,
        timesteps_video,
        scheduler_audio,
        timesteps_audio,
    ) -> None:
        is_i2v = latents.first_frame_latent is not None
        with torch.amp.autocast("cuda", enabled=self.dtype != torch.float32, dtype=self.dtype):
            for t_v, t_a in zip(timesteps_video, timesteps_audio):
                if is_i2v:
                    latents.video[:, :1] = latents.first_frame_latent.squeeze(1)

                t = torch.full((1,), t_v, device=self.device)
                pred_video, pred_audio = self.backend.predict_noise(
                    video_latent=latents.video,
                    audio_latent=latents.audio,
                    timestep=t,
                    conditioning=cond,
                    is_i2v=is_i2v,
                    slg_layer=request.slg_layer,
                    video_guidance_scale=request.video_guidance_scale,
                    audio_guidance_scale=request.audio_guidance_scale,
                    control_inputs=request.control_inputs,
                )

                latents.video = scheduler_video.step(
                    pred_video.unsqueeze(0),
                    t_v,
                    latents.video.unsqueeze(0),
                    return_dict=False,
                )[0].squeeze(0)
                latents.audio = scheduler_audio.step(
                    pred_audio.unsqueeze(0),
                    t_a,
                    latents.audio.unsqueeze(0),
                    return_dict=False,
                )[0].squeeze(0)

        if is_i2v:
            latents.video[:, :1] = latents.first_frame_latent.squeeze(1)

    def _build_scheduler(self, request: GenerationRequest):
        from diffusers import FlowMatchEulerDiscreteScheduler
        # Independent baseline: one scheduler implementation.
        # Keep the request field for API stability and future extensions.
        scheduler = FlowMatchEulerDiscreteScheduler(shift=request.shift)
        scheduler.set_timesteps(request.sample_steps, device=self.device)
        return scheduler, scheduler.timesteps
