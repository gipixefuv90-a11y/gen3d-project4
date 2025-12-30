from __future__ import annotations

import time
from typing import Optional

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image

from config import Settings
from logger_config import logger


class QwenManager:
    """Handles Qwen pipeline responsible for generating 2D images."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self.device = f"cuda:{settings.qwen_gpu}" if torch.cuda.is_available() else "cpu"
        self.dtype = self._resolve_dtype(settings.dtype)
        self.gpu_index = settings.qwen_gpu

    async def startup(self) -> None:
        """Initialize the Qwen pipeline."""
        logger.info("Initializing QwenManager...")
        await self._load_pipeline()
        logger.success("QwenManager ready.")

    async def shutdown(self) -> None:
        """Shutdown the pipeline and free resources."""
        if self.pipe:
            try:
                self.pipe.to("cpu")
            except Exception as e:
                logger.warning(f"Error moving pipeline to CPU during shutdown: {e}")
        self.pipe = None
        logger.info("QwenManager closed.")

    async def _load_pipeline(self) -> None:
        """Load the complete pipeline (transformer + scheduler + pipe)."""
        try:
            if torch.cuda.is_available():
                try:
                    torch.cuda.set_device(self.gpu_index)
                except Exception as err:
                    logger.warning(f"Failed to set CUDA device ({self.gpu_index}): {err}")
            else:
                logger.warning("CUDA not available, pipeline will run on CPU")

            t1 = time.time()

            # Load components (to be implemented by subclasses)
            transformer = self._get_model_transformer()
            scheduler = FlowMatchEulerDiscreteScheduler.from_config(self._get_scheduler_config())
            self.pipe = self._get_model_pipe(transformer, scheduler)

            self.pipe.load_lora_weights(
                "lightx2v/Qwen-Image-Lightning",
                weight_name=self.settings.qwen_edit_base_model_path
            )
            # Move model pipe to device
            self.pipe = self.pipe.to(self.device)
            if self.settings.enable_first_block_cache:
                try:
                    from para_attn.first_block_cache import apply_cache_on_pipe
                    apply_cache_on_pipe(self.pipe)
                    logger.info("First Block Cache applied to Qwen pipeline")
                except ImportError:
                    logger.warning("para-attn not installed, skipping First Block Cache")
                except Exception as e:
                    logger.warning(f"Failed to apply First Block Cache: {e}")
                    
            load_time = time.time() - t1

            logger.success(f"Qwen pipeline ready (loading: {load_time:.2f}s). Loaded on {self.device} with dtype={self.dtype}.")
        except Exception as e:
            logger.error(f"Failed to load Qwen pipeline: {e}")
            raise RuntimeError(f"Failed to initialize Qwen pipeline: {e}") from e

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        resolved = mapping.get(dtype.lower(), torch.bfloat16)
        if not torch.cuda.is_available() and resolved in {torch.float16, torch.bfloat16}:
            return torch.float32
        return resolved

    # Abstract methods to be implemented by subclasses
    def _get_model_transformer(self):
        """Load and return the transformer model. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _get_model_transformer()")

    def _get_scheduler_config(self) -> dict:
        """Return scheduler configuration. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _get_scheduler_config()")

    def _get_model_pipe(self, transformer, scheduler):
        """Create and return the pipeline. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _get_model_pipe()")

