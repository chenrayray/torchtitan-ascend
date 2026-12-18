# SPDX-License-Identifier: BSD-3-Clause
from torch import Tensor
from torch.autograd import Function

class W4A8GMMFunction(Function): ...

def w4a8_grouped_mm(
    x: Tensor,
    weight: Tensor,
    group_list: Tensor,
    *,
    bias: Tensor | None = ...,
    block_size: int = ...,
) -> Tensor: ...
