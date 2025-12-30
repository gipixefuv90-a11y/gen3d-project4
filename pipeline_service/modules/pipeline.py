from __future__ import annotations

import base64
import io
import time
from typing import Optional

from PIL import Image
import pyspz
import torch
import gc

from config import Settings, settings
from logger_config import logger
from schemas import GenerateRequest, GenerateResponse, TrellisParams, TrellisRequest, TrellisResult
from modules.image_edit.qwen_edit_module import QwenEditModule
from modules.background_removal.rmbg_manager import BackgroundRemovalService
from modules.gs_generator.trellis_manager import TrellisService
from modules.utils import secure_randint, set_random_seed, decode_image, to_png_base64, save_files


class GenerationPipeline:
    def __init__(self, settings: Settings = settings):
        self.settings = settings

        # Initialize modules
        self.qwen_edit = QwenEditModule(settings)
        self.rmbg = BackgroundRemovalService(settings)
        self.trellis = TrellisService(settings)

    async def startup(self) -> None:
        """Initialize all pipeline components."""
        logger.info("Starting pipeline")
        try:
            self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error(f"Failed to create output directory: {e}")
            raise RuntimeError(f"Failed to create output directory: {e}") from e

        try:
            await self.qwen_edit.startup()
            await self.rmbg.startup()
            await self.trellis.startup()
        except Exception as e:
            logger.error(f"Failed to startup pipeline components: {e}")
            # Attempt cleanup on failure
            try:
                await self.shutdown()
            except Exception:
                pass
            raise RuntimeError(f"Pipeline startup failed: {e}") from e
        
        try:
            logger.info("Warming up generator...")
            await self.warmup_generator()
            self._clean_gpu_memory()
            logger.success("Warmup is complete. Pipeline ready to work.")
        except Exception as e:
            logger.warning(f"Warmup failed, but pipeline will continue: {e}")

    async def shutdown(self) -> None:
        """Shutdown all pipeline components."""
        logger.info("Closing pipeline")

        # Shutdown all modules
        await self.qwen_edit.shutdown()
        await self.rmbg.shutdown()
        await self.trellis.shutdown()

        logger.info("Pipeline closed.")

    def _clean_gpu_memory(self) -> None:
        """
        Clean the GPU memory.
        """
        gc.collect()
        torch.cuda.empty_cache()

    async def warmup_generator(self) -> None:
        """Function for warming up the generator"""
        try:
            temp_image = Image.new("RGB", (64, 64), color=(128, 128, 128))
            buffer = io.BytesIO()
            temp_image.save(buffer, format="PNG")
            temp_image_bytes = buffer.getvalue()
            await self.generate_from_upload(temp_image_bytes, seed=42)
        except Exception as e:
            logger.warning(f"Warmup generation failed: {e}")
            raise

    async def generate_from_upload(self, image_bytes: bytes, seed: int) -> bytes:
        """
        Generate 3D model from uploaded image file and return PLY as bytes.
        
        Args:
            image_bytes: Raw image bytes from uploaded file
            seed: Random seed for generation
            
        Returns:
            PLY file as bytes
            
        Raises:
            ValueError: If image_bytes is empty or invalid
            RuntimeError: If generation fails
        """
        if not image_bytes:
            raise ValueError("Image bytes cannot be empty")
        
        try:
            # Encode to base64
            image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        except Exception as e:
            logger.error(f"Failed to encode image to base64: {e}")
            raise ValueError(f"Invalid image data: {e}") from e
        
        # Create request
        request = GenerateRequest(
            prompt_image=image_base64,
            prompt_type="image",
            seed=seed
        )
        
        # Generate
        response = await self.generate_gs(request)
        
        # Return binary PLY
        if not response.ply_file_base64:
            raise RuntimeError("PLY generation failed - no data returned")
        
        # Ensure we return bytes
        if isinstance(response.ply_file_base64, str):
            return base64.b64decode(response.ply_file_base64)
        return response.ply_file_base64  # bytes

    async def generate_gs(self, request: GenerateRequest) -> GenerateResponse:
        """
        Execute full generation pipeline.
        
        Args:
            request: Generation request with prompt and settings
            
        Returns:
            GenerateResponse with generated assets
            
        Raises:
            ValueError: If request is invalid
            RuntimeError: If any step in the pipeline fails
        """
        t1 = time.time()
        logger.info("New generation request")

        try:
            # Set seed
            if request.seed < 0:
                request.seed = secure_randint(0, 10000)
            set_random_seed(request.seed)

            # Decode input image
            try:
                image = decode_image(request.prompt_image)
            except Exception as e:
                logger.error(f"Failed to decode input image: {e}")
                raise ValueError(f"Invalid image data: {e}") from e

            # 1. Edit the image using Qwen Edit
            try:
                image_edited = self.qwen_edit.edit_image(prompt_image=image, seed=request.seed)
            except Exception as e:
                logger.error(f"Image editing failed: {e}")
                raise RuntimeError(f"Image editing step failed: {e}") from e

            # 2. Remove background
            try:
                image_without_background = self.rmbg.remove_background(image_edited)
            except Exception as e:
                logger.error(f"Background removal failed: {e}")
                raise RuntimeError(f"Background removal step failed: {e}") from e

            # Resolve Trellis parameters from request
            trellis_params: TrellisParams = request.trellis_params
           
            # 3. Generate the 3D model
            try:
                trellis_result = self.trellis.generate(
                    TrellisRequest(
                        image=image_without_background,
                        seed=request.seed,
                        params=trellis_params
                    )
                )
            except Exception as e:
                logger.error(f"3D model generation failed: {e}")
                raise RuntimeError(f"3D model generation step failed: {e}") from e

            # Save generated files
            if self.settings.save_generated_files:
                try:
                    save_files(trellis_result, image_edited, image_without_background)
                except Exception as e:
                    logger.warning(f"Failed to save generated files: {e}")
            
            # Convert to PNG base64 for response (only if needed)
            image_edited_base64 = None
            image_without_background_base64 = None
            if self.settings.send_generated_files:
                try:
                    image_edited_base64 = to_png_base64(image_edited)
                    image_without_background_base64 = to_png_base64(image_without_background)
                except Exception as e:
                    logger.warning(f"Failed to encode images to base64: {e}")

            t2 = time.time()
            generation_time = t2 - t1

            # Clean the GPU memory
            self._clean_gpu_memory()

            response = GenerateResponse(
                generation_time=generation_time,
                ply_file_base64=trellis_result.ply_file if trellis_result else None,
                image_edited_file_base64=image_edited_base64 if self.settings.send_generated_files else None,
                image_without_background_file_base64=image_without_background_base64 if self.settings.send_generated_files else None,
            )
            return response
        except (ValueError, RuntimeError):
            # Re-raise known exceptions
            raise
        except Exception as e:
            logger.error(f"Unexpected error in generation pipeline: {e}")
            raise RuntimeError(f"Generation pipeline failed: {e}") from e

