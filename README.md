# OviClean

OviClean is an independent project for dual-branch audio-video generation.
It reuses Ovi model architecture and checkpoints through a simplified engine.
Required Ovi source code is vendored inside this repo at `OviClean/ovi`.

This project is intended as the new base for:

1. Porting YUME-style control capability (text + keyboard/mouse signals).
2. Adding training pipelines in a standalone codebase.
3. Iterating on streaming generation and faster inference.

## Design goals

- Standalone: no hard dependency on local `Ovi/` repository.
- Make the dual-branch (video/audio) flow explicit and readable.
- Use typed dataclasses for request and latent state.
- Split inference into 3 stages: `prepare -> sample -> decode`.
- Keep one default backend path to reduce code branching.
- Reuse Ovi model and weights with a cleaner orchestration layer.

## Model and Weights

- Reuses Ovi model code and Ovi checkpoints.
- Backend code: `oviclean/backends/ovi.py`
- Required:
  - `--ckpt-dir`: checkpoint root containing `Ovi/`, `Wan2.2-TI2V-5B/`, `MMAudio/`

## Quick start

Run from the workspace root:

```bash
python OviClean/scripts/run_infer.py \
  --ckpt-dir /path/to/ckpts \
  --model-name 960x960_10s \
  --prompt "A person walks down a street. Audio: city ambience." \
  --yume-keys "W+A" \
  --yume-mouse "→" \
  --height 704 \
  --width 1280 \
  --out ./OviClean/output/sample.mp4
```

YUME-compatible prompt control is supported via `--yume-keys/--yume-mouse` (converted to text and appended to prompt) and can be combined with `--control-text`.

## Training Dataset (YUME-aligned + Audio)

`oviclean/data/yume_av_dataset.py` adds a training dataset aligned with YUME conventions:

- scans video files and sidecar `.txt` (`Keys:` / `Mouse:`),
- builds YUME-style control text into caption,
- loads audio from sidecar `.wav` (or extracts from video),
- resamples + peak-normalizes audio to `[-1, 1]`,
- aligns waveform length for MMAudio VAE input (`[B, T]`).

Optional audio latent encoding is provided via `oviclean/data/mmaudio.py` (`MMAudioPreprocessor`), which calls MMAudio `wrapped_encode` and converts latents to Ovi layout `[L, C]`.

Quick inspect:

```bash
python OviClean/scripts/inspect_dataset.py \
  --root-dir /path/to/train_data \
  --frames 33 \
  --audio-seconds 10
```

With audio latents:

```bash
python OviClean/scripts/inspect_dataset.py \
  --root-dir /path/to/train_data \
  --with-audio-latent \
  --ckpt-dir /path/to/ckpts
```

## Training (YUME-style flow)

`scripts/train_fusion.py` follows the YUME training skeleton in this order:

1. dataloader (video + caption + keys/mouse + audio),
2. VAE encode to video/audio latents,
3. YUME-style transport noising (`lognorm` t sampling + `shift` + `reverse`),
4. text conditioning forward through fusion model,
5. MSE loss on predicted velocity (default: YUME-like tail supervision on last 9 latent frames),
6. optimizer + checkpoint loop.

Example:

```bash
python OviClean/scripts/train_fusion.py \
  --train-root /path/to/train_data \
  --ckpt-dir /path/to/ckpts \
  --output-dir ./OviClean/output/train \
  --model-name 960x960_10s \
  --batch-size 1 \
  --max-train-steps 2000 \
  --save-every 200 \
  --trainable-scope fusion_only \
  --flow-snr-type lognorm \
  --flow-shift 3.0 \
  --flow-reverse \
  --video-supervision-tail 9
```

To co-train with structured keyboard/mouse control tensors:

```bash
python OviClean/scripts/train_fusion.py \
  --train-root /path/to/train_data \
  --ckpt-dir /path/to/ckpts \
  --output-dir ./OviClean/output/train \
  --use-structured-control
```

To disable YUME-style tail-only supervision and train on full video latent length:

```bash
python OviClean/scripts/train_fusion.py \
  --train-root /path/to/train_data \
  --ckpt-dir /path/to/ckpts \
  --output-dir ./OviClean/output/train \
  --video-supervision-tail 0
```

Distributed skeleton (YUME-style `torchrun` entry with FSDP):

```bash
torchrun --nproc_per_node=8 OviClean/scripts/train_fusion.py \
  --train-root /path/to/train_data \
  --ckpt-dir /path/to/ckpts \
  --output-dir ./OviClean/output/train \
  --distributed-mode fsdp \
  --fsdp-sharding-strategy full_shard
```

DDP fallback:

```bash
torchrun --nproc_per_node=8 OviClean/scripts/train_fusion.py \
  --train-root /path/to/train_data \
  --ckpt-dir /path/to/ckpts \
  --output-dir ./OviClean/output/train \
  --distributed-mode ddp
```

Notes:
- This is a training skeleton aligned to YUME's distributed structure.
- In `fsdp` mode, checkpoint saves model weights on rank 0; optimizer resume is intentionally skipped in this baseline.
- Reproducibility logs are written to `output_dir/logs/`:
  - `train.log`: training/runtime logs
  - `run_config.json`: full training config + distributed env
  - `code_snapshot.log`: whole project code snapshot (text files) with per-file SHA256
- TensorBoard is optional and can be enabled with `--use-tensorboard`.
- TensorBoard logs are written to `output_dir/logs/tensorboard` by default.
- You can disable code snapshot via `--no-save-code-snapshot`.
- `--code-snapshot-max-file-mb` defaults to `0` (unlimited); set a positive value to cap per-file size.

TensorBoard example:

```bash
python OviClean/scripts/train_fusion.py \
  --train-root /path/to/train_data \
  --ckpt-dir /path/to/ckpts \
  --output-dir ./OviClean/output/train \
  --use-tensorboard
```

View logs:

```bash
tensorboard --logdir ./OviClean/output/train/logs/tensorboard
```

## Project layout

- `oviclean/config.py`: model/runtime/request dataclasses.
- `oviclean/backends/base.py`: backend interface.
- `oviclean/backends/ovi.py`: Ovi model + weight backend.
- `oviclean/data/yume_av_dataset.py`: YUME-aligned AV training dataset.
- `oviclean/data/mmaudio.py`: MMAudio waveform preprocessing + latent encoder adapter.
- `oviclean/engine.py`: simplified generation engine.
- `scripts/run_infer.py`: minimal CLI demo.
# OmniWorld
