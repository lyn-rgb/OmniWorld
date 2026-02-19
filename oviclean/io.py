from __future__ import annotations

import tempfile
from typing import Optional

import numpy as np
from moviepy.editor import AudioFileClip, ImageSequenceClip
from scipy.io import wavfile


def save_video(
    output_path: str,
    video_numpy: np.ndarray,
    audio_numpy: Optional[np.ndarray] = None,
    sample_rate: int = 16000,
    fps: int = 24,
) -> str:
    if video_numpy.ndim != 4:
        raise ValueError("video_numpy must have shape [C, F, H, W]")
    if video_numpy.shape[0] not in (1, 3):
        raise ValueError("video channel must be 1 or 3")

    video = video_numpy.transpose(1, 2, 3, 0)
    if video.max() <= 1.0:
        video = np.clip(video, -1, 1)
        video = ((video + 1) / 2 * 255).astype(np.uint8)
    else:
        video = video.astype(np.uint8)

    clip = ImageSequenceClip(list(video), fps=fps)
    final_clip = clip

    if audio_numpy is not None:
        with tempfile.NamedTemporaryFile(suffix=".wav", mode="wb", delete=False) as temp_audio_file:
            wavfile.write(temp_audio_file.name, sample_rate, (audio_numpy * 32767).astype(np.int16))
            audio_clip = AudioFileClip(temp_audio_file.name)
            final_clip = clip.set_audio(audio_clip)

    final_clip.write_videofile(output_path, codec="libx264", audio_codec="aac", fps=fps, verbose=False, logger=None)
    final_clip.close()
    return output_path
