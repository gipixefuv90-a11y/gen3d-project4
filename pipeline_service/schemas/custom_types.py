import torch
from pydantic_tensor import Tensor
from typing import Any, Literal, TypeAlias

# Only keep types that are actually used in the codebase
IntTensor: TypeAlias = Tensor[torch.Tensor, Any, Literal["int64"]]
BFloatTensor: TypeAlias = Tensor[torch.Tensor, Any, Literal["bfloat16"]]
# Unused types removed: HalfTensor, FloatTensor, DoubleTensor