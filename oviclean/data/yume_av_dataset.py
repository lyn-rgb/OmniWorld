from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile
from torch.utils.data import Dataset

from .mmaudio import MMAudioPreprocessor

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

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


@dataclass(frozen=True)
class YumeAVSample:
    video_path: str
    audio_path: str | None
    caption: str
    keys: str | None
    mouse: str | None
    video_id: str


def _parse_sidecar_txt(path: Path) -> tuple[str | None, str | None, str | None]:
    keys = None
    mouse = None
    caption = None
    if not path.exists():
        return keys, mouse, caption
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("Keys:"):
            keys = line.split(":", 1)[1].strip()
        elif line.startswith("Mouse:"):
            mouse = line.split(":", 1)[1].strip()
        elif line.startswith("Caption:"):
            caption = line.split(":", 1)[1].strip()
    return keys, mouse, caption


def _compose_caption(base_caption: str, keys: str | None, mouse: str | None) -> str:
    parts = [base_caption.strip()]
    if keys:
        parts.append(YUME_KEY_TO_TEXT.get(keys, f"Person control keys: {keys}."))
    if mouse:
        parts.append(YUME_MOUSE_TO_TEXT.get(mouse, f"Camera control: {mouse}."))
    return " ".join([p for p in parts if p])


def _to_float_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 2:
        # scipy wavfile returns [T, C] for multi-channel.
        audio = np.mean(audio.astype(np.float32), axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        scale = float(np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / max(scale, 1.0)
    else:
        audio = audio.astype(np.float32)
    return np.clip(audio, -1.0, 1.0)


class YumeAlignedAVDataset(Dataset):
    """
    Training dataset aligned with YUME-style metadata:
    - video file
    - sidecar txt (Keys/Mouse)
    - caption built from base prompt + control text

    Added for Ovi training:
    - audio loading / resampling / normalization
    - optional MMAudio latent encoding aligned with VAE input format
    """

    def __init__(
        self,
        *,
        root_dir: str,
        height: int = 704,
        width: int = 1280,
        n_sample_frames: int = 33,
        sample_rate: int = 1,
        base_caption: str = "This video depicts a city walk scene with a first-person view (FPV).",
        audio_sample_rate: int = 16_000,
        audio_duration_seconds: float = 10.0,
        random_video_start: bool = True,
        include_yume_prompt: bool = True,
        return_audio_latents: bool = False,
        mmaudio_preprocessor: MMAudioPreprocessor | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.height = height
        self.width = width
        self.n_sample_frames = n_sample_frames
        self.sample_rate = sample_rate
        self.base_caption = base_caption
        self.audio_sample_rate = audio_sample_rate
        self.audio_num_samples = int(round(audio_sample_rate * audio_duration_seconds))
        self.random_video_start = random_video_start
        self.include_yume_prompt = include_yume_prompt
        self.return_audio_latents = return_audio_latents
        self.mmaudio_preprocessor = mmaudio_preprocessor

        if self.return_audio_latents and self.mmaudio_preprocessor is None:
            raise ValueError("return_audio_latents=True requires mmaudio_preprocessor.")

        self.samples = self._build_samples()
        if not self.samples:
            raise RuntimeError(f"No video samples found in {self.root_dir}")

    def _build_samples(self) -> list[YumeAVSample]:
        samples: list[YumeAVSample] = []
        for video_path in sorted(self.root_dir.rglob("*")):
            if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            sidecar = video_path.with_suffix(".txt")
            keys, mouse, sidecar_caption = _parse_sidecar_txt(sidecar)
            caption = sidecar_caption or self.base_caption
            if self.include_yume_prompt:
                caption = _compose_caption(caption, keys, mouse)

            candidate_wav = video_path.with_suffix(".wav")
            audio_path = str(candidate_wav) if candidate_wav.exists() else None
            samples.append(
                YumeAVSample(
                    video_path=str(video_path),
                    audio_path=audio_path,
                    caption=caption,
                    keys=keys,
                    mouse=mouse,
                    video_id=video_path.stem,
                )
            )
        return samples

    def _sample_frame_indices(self, total_frames: int) -> list[int]:
        span = 1 + (self.n_sample_frames - 1) * self.sample_rate
        if total_frames <= span:
            indices = [min(i * self.sample_rate, total_frames - 1) for i in range(self.n_sample_frames)]
            return indices
        if self.random_video_start:
            start = int(torch.randint(0, total_frames - span + 1, size=(1,)).item())
        else:
            start = 0
        return [start + i * self.sample_rate for i in range(self.n_sample_frames)]

    def _load_video(self, video_path: str) -> torch.Tensor:
        from moviepy.editor import VideoFileClip

        clip = VideoFileClip(video_path, audio=False)
        try:
            fps = float(clip.fps or 30.0)
            total_frames = max(1, int(round((clip.duration or 0.0) * fps)))
            frame_indices = self._sample_frame_indices(total_frames)
            frames = [clip.get_frame(i / fps) for i in frame_indices]
        finally:
            clip.close()

        frame_np = np.stack(frames).astype(np.float32) / 255.0  # [T, H, W, C]
        video = torch.from_numpy(frame_np).permute(0, 3, 1, 2).contiguous()  # [T, C, H, W]
        if video.shape[-2:] != (self.height, self.width):
            video = F.interpolate(video, size=(self.height, self.width), mode="bilinear", align_corners=False)
        video = video.clamp(0.0, 1.0) * 2.0 - 1.0  # match VAE expectation
        return video

    def _extract_audio_from_video(self, video_path: str) -> tuple[np.ndarray, int]:
        from moviepy.editor import AudioFileClip

        clip = AudioFileClip(video_path)
        try:
            arr = clip.to_soundarray(fps=self.audio_sample_rate)
            sr = self.audio_sample_rate
        finally:
            clip.close()
        return arr, sr

    def _load_audio(self, sample: YumeAVSample) -> torch.Tensor:
        if sample.audio_path is not None:
            sr, arr = wavfile.read(sample.audio_path)
            audio = _to_float_mono(arr)
        else:
            arr, sr = self._extract_audio_from_video(sample.video_path)
            audio = _to_float_mono(arr)

        if sr != self.audio_sample_rate:
            audio = self._resample(audio, src_sr=sr, dst_sr=self.audio_sample_rate)

        # Peak normalize for MMAudio mel frontend and clamp to [-1, 1].
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        if peak > 1e-6:
            audio = audio / peak
        audio = np.clip(audio, -1.0, 1.0)

        if audio.shape[0] > self.audio_num_samples:
            audio = audio[: self.audio_num_samples]
        elif audio.shape[0] < self.audio_num_samples:
            audio = np.pad(audio, (0, self.audio_num_samples - audio.shape[0]), mode="constant")

        return torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)  # [1, T]

    @staticmethod
    def _resample(audio: np.ndarray, *, src_sr: int, dst_sr: int) -> np.ndarray:
        from scipy import signal

        gcd = int(np.gcd(src_sr, dst_sr))
        up = dst_sr // gcd
        down = src_sr // gcd
        return signal.resample_poly(audio, up, down).astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        video = self._load_video(sample.video_path)
        audio_waveform = self._load_audio(sample)

        out: dict[str, Any] = {
            "pixel_values": video,  # [T, C, H, W], normalized to [-1, 1]
            "pixel_values_ref_img": video[0],  # [C, H, W]
            "audio_waveform": audio_waveform,  # [1, T], normalized to [-1, 1]
            "caption": sample.caption,
            "keys": sample.keys,
            "mouse": sample.mouse,
            "videoid": sample.video_id,
            "video_path": sample.video_path,
            "audio_path": sample.audio_path,
        }

        if self.return_audio_latents and self.mmaudio_preprocessor is not None:
            latents = self.mmaudio_preprocessor.encode_waveform(audio_waveform)
            out["audio_latents"] = latents.squeeze(0)  # [L, C]

        return out

    def __len__(self) -> int:
        return len(self.samples)


def collate_yume_av(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out = {
        "pixel_values": torch.stack([x["pixel_values"] for x in batch], dim=0),
        "pixel_values_ref_img": torch.stack([x["pixel_values_ref_img"] for x in batch], dim=0),
        "audio_waveform": torch.stack([x["audio_waveform"] for x in batch], dim=0),
        "caption": [x["caption"] for x in batch],
        "keys": [x["keys"] for x in batch],
        "mouse": [x["mouse"] for x in batch],
        "videoid": [x["videoid"] for x in batch],
        "video_path": [x["video_path"] for x in batch],
        "audio_path": [x["audio_path"] for x in batch],
    }
    if "audio_latents" in batch[0]:
        out["audio_latents"] = torch.stack([x["audio_latents"] for x in batch], dim=0)
    return out
