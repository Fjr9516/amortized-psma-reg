"""Warp a volume with a dense displacement field (voxel units, fixed reference grid).

From rethink-reg (models/utils/warp.py, `Warp` only). Code unchanged except an explicit indexing="ij" in torch.meshgrid (its default).
"""

from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import nn


class Warp(nn.Module):
    """Warp an image with given flow / dense displacement field (DDF).

    Args:
        image_size (Sequence[int]): size of input image.
        interp_mode (str): interpolation mode. ["nearest", "bilinear", "bicubic"]
    """

    def __init__(self,
                 image_size: Sequence[int],
                 interp_mode: str = 'bilinear') -> None:
        super().__init__()

        self.ndim = len(image_size)
        self.image_size = image_size
        self.interp_mode = interp_mode

        # create reference grid
        grid = self.get_reference_grid(image_size)
        grid = grid.unsqueeze(0)
        grid = grid.type(torch.FloatTensor)

        self.register_buffer('grid', grid, persistent=False)

    @staticmethod
    def get_reference_grid(image_size: Sequence[int]) -> torch.Tensor:
        mesh_points = [
            torch.arange(0, dim, dtype=torch.float) for dim in image_size
        ]
        grid = torch.stack(torch.meshgrid(*mesh_points, indexing="ij"),
                           dim=0)  # (spatial_dims, ...)
        return grid

    def forward(self, image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """
        Warp image with flow.
        Args:
            image (torch.Tensor): input image of shape [batch_size, channels, ...]
            flow (torch.Tensor): flow field of shape [batch_size, spatial_dims, ...]

        Returns:
            torch.Tensor: Warped image.
        """
        assert list(self.image_size) == list(image.shape[2:]) == list(flow.shape[2:]), f"image_size {self.image_size}, input image to warp shape {image.shape[2:]} and flow shape {flow.shape[2:]} do not match."

        # deformation
        # [BNHWD]
        sample_grid = self.grid + flow

        # normalize
        # F.grid_sample takes normalized grid with range of [-1,1]
        for i, dim in enumerate(self.image_size):
            sample_grid[:, i, ...] = sample_grid[:, i, ...] * 2 / (dim - 1) - 1

        # [BNHWD] -> [BHWDN]
        # [X,Y,Z, [x,y,z]]
        sample_grid = sample_grid.permute([0] + list(range(2, 2 + self.ndim)) +
                                          [1])
        index_ordering: List[int] = list(range(self.ndim - 1, -1, -1))
        # F.grid_sample takes grid in a reverse order
        sample_grid = sample_grid[..., index_ordering]  # x,y,z -> z,y,x

        return F.grid_sample(image,
                             sample_grid,
                             align_corners=True,
                             mode=self.interp_mode)

    def __repr__(self) -> str:
        return (self.__class__.__name__ + f'(image_size={self.image_size}, '
                                          f'interp_mode={self.interp_mode})')
