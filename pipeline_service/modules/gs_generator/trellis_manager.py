from __future__ import annotations

import os
import time
from typing import Optional
import io

import torch
from PIL import Image

from config import Settings
from logger_config import logger
from libs.trellis.pipelines import TrellisImageTo3DPipeline
from schemas import TrellisResult, TrellisRequest, TrellisParams

class TrellisService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipeline: Optional[TrellisImageTo3DPipeline] = None
        self.gpu = settings.trellis_gpu
        self.default_params = TrellisParams.from_settings(self.settings)

    async def startup(self) -> None:
        logger.info("Loading Trellis pipeline...")
        try:
            os.environ.setdefault("ATTN_BACKEND", "flash-attn")
            os.environ.setdefault("SPCONV_ALGO", "native")

            if torch.cuda.is_available():
                torch.cuda.set_device(self.gpu)
            else:
                logger.warning("CUDA not available, pipeline will run on CPU")

            self.pipeline = TrellisImageTo3DPipeline.from_pretrained(
                self.settings.trellis_model_id
            )
            self.pipeline.cuda()
            logger.success("Trellis pipeline ready.")
        except Exception as e:
            logger.error(f"Failed to load Trellis pipeline: {e}")
            raise RuntimeError(f"Failed to initialize Trellis pipeline: {e}") from e

    async def shutdown(self) -> None:
        self.pipeline = None
        logger.info("Trellis pipeline closed.")


    def post_process(self, trellis_result: dict) -> dict:
        """
        Post process the trellis result.
        """
        # Extract Gaussian and mesh
        gs = trellis_result['gaussian'][0]
        # mesh = outputs['mesh'][0]
        
        # Filter out low opacity splats
        opacity_threshold = 0.005  # Adjust threshold as needed
        opacity_mask = gs._opacity.squeeze() > opacity_threshold
        
        if opacity_mask.sum() < gs._opacity.shape[0]:
            remaining_points = opacity_mask.sum().item()
            total_points = gs._opacity.shape[0]
            removal_percentage = (total_points - remaining_points) / total_points * 100
            
            print(f"   🔍 Filtering splats: {total_points} -> {remaining_points} (removed {total_points - remaining_points} low opacity splats, {removal_percentage:.1f}%)")
            
            # Check if too many points were removed
            if remaining_points < 1000:  # Less than 1000 points left
                print(f"   ⚠️ Too few points remaining ({remaining_points}), keeping original Gaussian")
            elif removal_percentage > 90:  # More than 90% removed
                print(f"   ⚠️ Too many points removed ({removal_percentage:.1f}%), keeping original Gaussian")
            else:
                # Apply mask to all Gaussian splat parameters (check if they exist first)
                gs._xyz = gs._xyz[opacity_mask]
                gs._features_dc = gs._features_dc[opacity_mask]
                gs._scaling = gs._scaling[opacity_mask]
                gs._rotation = gs._rotation[opacity_mask]
                gs._opacity = gs._opacity[opacity_mask]
                
                # Only filter _features_rest if it exists and is not None
                if hasattr(gs, '_features_rest') and gs._features_rest is not None:
                    gs._features_rest = gs._features_rest[opacity_mask]
                
                print(f"   ✅ Applied opacity filtering successfully")

        else:
            print(f"   ✅ No points removed, keeping original Gaussian")
        trellis_result['gaussian'][0] = gs
            
        return trellis_result

    def generate(
        self,
        trellis_request: TrellisRequest,
    ) -> TrellisResult:
        if not self.pipeline:
            raise RuntimeError("Trellis pipeline not loaded. Call startup() first.")

        try:
            image_rgb = trellis_request.image.convert("RGB")
        except Exception as e:
            logger.error(f"Failed to convert image to RGB: {e}")
            raise ValueError(f"Invalid image format: {e}") from e

        logger.info(f"Generating Trellis {trellis_request.seed=} and image size {trellis_request.image.size}")

        params = self.default_params.overrided(trellis_request.params)

        start = time.time()
        buffer = None
        try:
            outputs = self.pipeline.run(
                image_rgb,
                seed=trellis_request.seed,
                sparse_structure_sampler_params={
                    "steps": params.sparse_structure_steps,
                    "cfg_strength": params.sparse_structure_cfg_strength,
                },
                slat_sampler_params={
                    "steps": params.slat_steps,
                    "cfg_strength": params.slat_cfg_strength,
                },
                preprocess_image=False,
                formats=["gaussian"],
                num_oversamples=params.num_oversamples,
            )

            generation_time = time.time() - start

            outputs = self.post_process(outputs)
            gaussian = outputs["gaussian"][0]

            # Save ply to buffer
            buffer = io.BytesIO()
            gaussian.save_ply(buffer)
            buffer.seek(0)

            result = TrellisResult(
                ply_file=buffer.getvalue()  # bytes
            )

            logger.success(f"Trellis finished generation in {generation_time:.2f}s.")
            return result
        except Exception as e:
            logger.error(f"Error during Trellis generation: {e}")
            raise RuntimeError(f"Trellis generation failed: {e}") from e
        finally:
            if buffer is not None:
                buffer.close()

