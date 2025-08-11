# Prediction interface for Cog ⚙️
# https://cog.run/python

from cog import BasePredictor, Input, Path
import os
import sys
import cv2
import time
import torch
import subprocess
import numpy as np
import importlib.util
from PIL import Image
from typing import Optional, List

MODEL_PATH = "MiniCPM-V-4"
MODEL_URL = "https://weights.replicate.delivery/default/openbmb/MiniCPM-V-4/model.tar"

def download_weights(url, dest):
    start = time.time()
    print("downloading url: ", url)
    print("downloading to: ", dest)
    subprocess.check_call(["pget", "-xf", url, dest], close_fds=False)
    print("downloading took: ", time.time() - start)

class Predictor(BasePredictor):
    def setup(self) -> None:
        """Load MiniCPM-V-4 model and tokenizer from local directory without trust_remote_code."""
        print("Downloading weights...")
        if not os.path.exists(MODEL_PATH):
            download_weights(MODEL_URL, MODEL_PATH)
        # Enforce offline to avoid any remote fetch and prompts
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        # Choose attention backend. The HF card suggests sdpa or flash_attention_2.
        attn_impl = os.environ.get("ATTN_IMPLEMENTATION", "sdpa")

        # Prefer bfloat16; fall back to float16 if device does not support bf16
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            # Ampere+ supports bfloat16
            bf16_supported = torch.cuda.get_device_capability(0)[0] >= 8
            dtype = torch.bfloat16 if bf16_supported else torch.float16
        else:
            # On CPU, use float32 to avoid unsupported half types
            dtype = torch.float32

        # Resolve local model directory
        local_model_dir = os.path.abspath(MODEL_PATH)

        # Create a synthetic package so the repo's relative imports work
        pkg_name = "minicpmv_local"
        if pkg_name not in sys.modules:
            pkg_spec = importlib.util.spec_from_loader(pkg_name, loader=None, is_package=True)
            pkg_module = importlib.util.module_from_spec(pkg_spec)
            pkg_module.__path__ = [local_model_dir]
            sys.modules[pkg_name] = pkg_module

        def load_submodule(mod_name: str, file_name: str):
            full_name = f"{pkg_name}.{mod_name}"
            if full_name in sys.modules:
                return sys.modules[full_name]
            file_path = os.path.join(local_model_dir, file_name)
            spec = importlib.util.spec_from_file_location(full_name, file_path)
            module = importlib.util.module_from_spec(spec)
            module.__package__ = pkg_name
            sys.modules[full_name] = module
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module

        configuration_minicpm = load_submodule("configuration_minicpm", "configuration_minicpm.py")
        modeling_minicpmv = load_submodule("modeling_minicpmv", "modeling_minicpmv.py")
        processing_minicpmv = load_submodule("processing_minicpmv", "processing_minicpmv.py")
        image_processing_minicpmv = load_submodule("image_processing_minicpmv", "image_processing_minicpmv.py")
        tokenization_minicpmv_fast = load_submodule("tokenization_minicpmv_fast", "tokenization_minicpmv_fast.py")

        MiniCPMVConfig = configuration_minicpm.MiniCPMVConfig
        MiniCPMV = modeling_minicpmv.MiniCPMV
        MiniCPMVProcessor = processing_minicpmv.MiniCPMVProcessor
        MiniCPMVImageProcessor = image_processing_minicpmv.MiniCPMVImageProcessor
        MiniCPMVTokenizerFast = tokenization_minicpmv_fast.MiniCPMVTokenizerFast

        # Load tokenizer and image processor from local directory
        self.tokenizer = MiniCPMVTokenizerFast.from_pretrained(local_model_dir)
        image_processor = MiniCPMVImageProcessor.from_pretrained(local_model_dir)
        self.processor = MiniCPMVProcessor(image_processor=image_processor, tokenizer=self.tokenizer)

        # Load config first so we can set attention implementation before model init
        config = MiniCPMVConfig.from_pretrained(local_model_dir)
        # modeling_minicpmv.init_vision_module only supports 'flash_attention_2' or falls back to 'eager'
        if attn_impl == "flash_attention_2":
            setattr(config, "_attn_implementation", "flash_attention_2")
        else:
            setattr(config, "_attn_implementation", "eager")

        # Load model locally with provided config
        self.model = MiniCPMV.from_pretrained(
            local_model_dir,
            config=config,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).eval()

        if device == "cuda":
            self.model = self.model.cuda()

        self.device = device
        self.dtype = dtype

    def _sample_video_frames(self, video_path: str, max_frames: int) -> List[Image.Image]:
        cap = cv2.VideoCapture(video_path)
        frames: List[Image.Image] = []
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total and total > 0:
                # even sampling over the entire video
                indices = np.linspace(0, max(0, total - 1), num=min(max_frames, total), dtype=int)
                picked = set(indices.tolist())

                for idx in sorted(picked):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(rgb))
            else:
                # fallback: sequentially read and take until max_frames
                while len(frames) < max_frames:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(rgb))
        finally:
            cap.release()
        return frames

    def predict(
        self,
        prompt: str = Input(description="User question/prompt for the image or video."),
        image: Optional[Path] = Input(
            description="Input image file (RGB).", default=None
        ),
        video: Optional[Path] = Input(
            description="Optional input video file. If provided, frames will be sampled and used as multiple images.",
            default=None,
        ),
        video_max_frames: int = Input(
            description="Maximum number of frames to sample from the video.",
            ge=1,
            le=64,
            default=8,
        ),
    ) -> str:
        """Run a single MiniCPM-V-4 chat turn, with either an image or a video.

        Returns the generated answer string.
        """

        pil_images: Optional[List[Image.Image]] = None
        pil_image: Optional[Image.Image] = None

        if video is not None:
            pil_images = self._sample_video_frames(str(video), video_max_frames)
            if len(pil_images) == 0:
                return "Failed to decode any frames from the provided video."
        elif image is not None:
            pil_image = Image.open(str(image)).convert("RGB")

        # Build chat messages as in the official HF sample
        if pil_images is not None:
            # Multi-image: pass a list of frames followed by the prompt
            msgs = [{"role": "user", "content": [*pil_images, prompt]}]
            answer = self.model.chat(
                msgs=msgs,
                image=None,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
        elif pil_image is not None:
            msgs = [{"role": "user", "content": [pil_image, prompt]}]
            answer = self.model.chat(
                msgs=msgs,
                image=pil_image,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
        else:
            # Text-only
            msgs = [{"role": "user", "content": [prompt]}]
            answer = self.model.chat(
                msgs=msgs,
                image=None,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )

        return str(answer)
