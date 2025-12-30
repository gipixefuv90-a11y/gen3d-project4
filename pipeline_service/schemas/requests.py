from typing import Optional, Literal

from pydantic import BaseModel

from schemas.trellis_schemas import TrellisParamsOverrides


class GenerateRequest(BaseModel):
    # Prompt data
    prompt_type: Literal["image"] = "image"  # Only "image" is currently supported
    prompt_image: str 
    seed: int = -1

    # Trellis parameters
    trellis_params: Optional[TrellisParamsOverrides] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "prompt_type": "image",
                "prompt_image": "<base64_encoded_image>",
                "seed": 42,
                "trellis_params": {
                    "sparse_structure_steps": 8,
                    "sparse_structure_cfg_strength": 5.75,
                    "slat_steps": 20,
                    "slat_cfg_strength": 2.4,
                }
            }
        }

