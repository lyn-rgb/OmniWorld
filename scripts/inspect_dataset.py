#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect YUME-aligned AV dataset sample.")
    parser.add_argument("--root-dir", type=str, required=True, help="Dataset root containing videos and sidecar txt.")
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--audio-seconds", type=float, default=10.0)
    parser.add_argument("--with-audio-latent", action="store_true")
    parser.add_argument("--ckpt-dir", type=str, default=None, help="Required when --with-audio-latent is enabled.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from oviclean.data import MMAudioPreprocessor, YumeAlignedAVDataset

    preprocessor = None
    if args.with_audio_latent:
        if not args.ckpt_dir:
            raise ValueError("--ckpt-dir is required when --with-audio-latent is enabled.")
        preprocessor = MMAudioPreprocessor.from_ckpt_dir(
            ckpt_dir=args.ckpt_dir,
            device=0,
        )

    dataset = YumeAlignedAVDataset(
        root_dir=args.root_dir,
        height=args.height,
        width=args.width,
        n_sample_frames=args.frames,
        sample_rate=args.frame_step,
        audio_duration_seconds=args.audio_seconds,
        return_audio_latents=args.with_audio_latent,
        mmaudio_preprocessor=preprocessor,
    )

    sample = dataset[0]
    print(f"Dataset size: {len(dataset)}")
    print(f"video: {tuple(sample['pixel_values'].shape)}")
    print(f"ref: {tuple(sample['pixel_values_ref_img'].shape)}")
    print(f"audio_waveform: {tuple(sample['audio_waveform'].shape)}")
    print(f"caption: {sample['caption']}")
    print(f"keys/mouse: {sample['keys']} / {sample['mouse']}")
    if "audio_latents" in sample:
        print(f"audio_latents: {tuple(sample['audio_latents'].shape)}")


if __name__ == "__main__":
    main()
