## MiniCPM-V-4 — Replicate Cog model

Run OpenBMB's MiniCPM-V 4.0 for image, multi-image (via video frames), and text-only chat using Replicate Cog. Loads fully offline from local weights and does not require trust_remote_code.

- **Model**: MiniCPM-V-4 (4.1B params)
- **Reference**: [MiniCPM-V-4 model card](https://huggingface.co/openbmb/MiniCPM-V-4)
- **Device**: GPU recommended; CPU supported (slow)

### Features
- **Single image**: Ask questions about an image.
- **Video**: Provide a video; frames are sampled and passed as multiple images.
- **Text-only**: Regular chat without images.
- **Offline**: `TRANSFORMERS_OFFLINE=1` and `HF_HUB_OFFLINE=1` are set; model code and weights are loaded from the local folder.
- **No trust_remote_code**: Local modules are imported directly.

### Repository layout
- `predict.py`: Cog predictor with image/video support and offline loading.
- `cog.yaml`: Cog build/runtime configuration (GPU-enabled, Python 3.11, optional flash-attn).
- `requirements.txt`: Python dependencies.
- `MiniCPM-V-4/`: Local model folder with weights and custom code (downloaded automatically if missing).

### Weights
- By default, the predictor expects weights and code under `./MiniCPM-V-4`.
- If the folder is missing at first run, weights are automatically downloaded using `pget` from a Replicate delivery URL into `./MiniCPM-V-4`.
- You can also place the Hugging Face model files in `./MiniCPM-V-4` manually.

### Build and run
```bash
# From the repository root
cog predict -i prompt="Describe the image" -i image=@/absolute/path/to/image.jpg
```

Video input (samples up to 8 frames by default):
```bash
cog predict -i prompt="Describe the video in detail" -i video=@/absolute/path/to/video.mp4
```

Increase frame budget for longer videos (trade-off: slower and more memory):
```bash
cog predict -i prompt="Summarize key events" -i video=@/path/video.mp4 -i video_max_frames=16
```

Text-only:
```bash
cog predict -i prompt="Explain the concept of transformers in ML"
```

### Inputs
- `prompt` (string, required): User question or instruction.
- `image` (file, optional): One RGB image.
- `video` (file, optional): A video file. If provided, frames are sampled evenly across the clip and used as multiple images.
- `video_max_frames` (int, 1–64, default 8): Maximum number of frames to sample.

Output: a single string with the model’s answer.

### Attention backend
- Set via `ATTN_IMPLEMENTATION` environment variable:
  - `flash_attention_2`: Enabled if flash-attn is available (installed in build, best on supported GPUs).
  - Otherwise falls back to an eager attention path for the vision encoder.

Examples:
```bash
ATTN_IMPLEMENTATION=flash_attention_2 cog predict -i prompt="..." -i image=@/path/img.jpg
```

### Offline execution
- The predictor sets `TRANSFORMERS_OFFLINE=1` and `HF_HUB_OFFLINE=1` to avoid any remote fetches.
- All modules and weights are imported from the local `MiniCPM-V-4` directory. No `trust_remote_code` is used.

### Notes
- GPU strongly recommended for good performance. CPU runs use float32 and are slow.
- For large/long videos, increase `video_max_frames` selectively to balance quality and speed.

### License

The code in this repository is licensed under the [Apache License 2.0](LICENSE).

The model weights are not covered by this license. [openbmb/MiniCPM-V-4](https://huggingface.co/openbmb/MiniCPM-V-4) is released under the [Apache 2.0](https://github.com/OpenBMB/MiniCPM-V/blob/main/LICENSE) license.
