#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one OviClean generation sample.")
    parser.add_argument("--ckpt-dir", type=str, default="./ckpts", help="Ovi checkpoints root.")
    parser.add_argument("--model-name", type=str, default="960x960_10s")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--image", type=str, default=None, help="Optional first frame for i2v.")
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--video-cfg", type=float, default=4.0)
    parser.add_argument("--audio-cfg", type=float, default=3.0)
    parser.add_argument("--slg-layer", type=int, default=11)
    parser.add_argument("--video-negative", type=str, default="")
    parser.add_argument("--audio-negative", type=str, default="")
    parser.add_argument("--control-text", type=str, default="", help="Extra control text appended to prompt.")
    parser.add_argument("--yume-keys", type=str, default=None, help="YUME-style key control, e.g. W, W+A, None.")
    parser.add_argument("--yume-mouse", type=str, default=None, help="YUME-style mouse control, e.g. ←, →, ↑→, ·.")
    parser.add_argument("--out", type=str, required=True, help="Output mp4 path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from oviclean.config import GenerationRequest, RuntimeConfig
    from oviclean.engine import OviCleanEngine
    from oviclean.io import save_video

    runtime = RuntimeConfig(
        ckpt_dir=args.ckpt_dir,
        model_name=args.model_name,
        device=0,
        target_dtype="bf16",
    )
    request = GenerationRequest(
        text_prompt=args.prompt,
        image_path=args.image,
        video_frame_height=args.height,
        video_frame_width=args.width,
        seed=args.seed,
        sample_steps=args.steps,
        shift=args.shift,
        video_guidance_scale=args.video_cfg,
        audio_guidance_scale=args.audio_cfg,
        slg_layer=args.slg_layer,
        video_negative_prompt=args.video_negative,
        audio_negative_prompt=args.audio_negative,
        control_prompt_text=args.control_text,
        yume_keys=args.yume_keys,
        yume_mouse=args.yume_mouse,
    )

    engine = OviCleanEngine(runtime)
    output = engine.generate(request)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_video(
        str(out_path),
        output.video.numpy(),
        output.audio.numpy(),
        fps=24,
        sample_rate=16000,
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
