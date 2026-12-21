"""Scaling-and-squaring integration of a stationary velocity field into a displacement field.

Not part of rethink-reg; added so that each pyramid level yields a diffeomorphic field.
"""

import torch
import torch.nn as nn

from .warp import Warp

__all__ = ['DVF2DDF']


class DVF2DDF(nn.Module):
    """Integrates a dense velocity field (DVF) into a dense displacement field (DDF) via
    scaling-and-squaring (same algorithm as VoxelMorph's `VecInt`): scale the input down by
    `2**num_steps`, then repeatedly compose it with itself, approximating the flow of the ODE
    `dphi/dt = v(phi)` at t=1 -- guaranteed diffeomorphic (invertible, non-folding) for a
    smooth-enough `v`, unlike applying the raw network output as a displacement field directly.

    `warp` must already be sized for the resolution `forward` will be called at, since psmareg's
    `Warp` fixes its reference grid to a single `image_size` at construction.
    """

    def __init__(self, warp: Warp, num_steps: int = 7):
        super().__init__()
        if num_steps <= 0:
            raise ValueError(f'num_steps must be positive, got {num_steps}')
        self.warp_layer = warp
        self.num_steps = num_steps

    def forward(self, dvf: torch.Tensor) -> torch.Tensor:
        ddf = dvf / (2 ** self.num_steps)
        for _ in range(self.num_steps):
            ddf = ddf + self.warp_layer(ddf, ddf)
        return ddf

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(num_steps={self.num_steps})'
