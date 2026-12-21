"""Registration helpers that do not need ANTs."""

import numpy as np
import pytest
import torch

from psmareg import DPWCRegistration, ModelConfig
from psmareg.register import register_pair, warp_volume


def test_warp_volume_identity_and_shift():
    x = torch.rand(1, 1, 8, 9, 10)
    assert torch.allclose(warp_volume(x, torch.zeros(1, 3, 8, 9, 10)), x, atol=1e-6)
    shift = torch.zeros(1, 3, 8, 9, 10)
    shift[:, 2] = 1.0                                     # sample one voxel further along the last axis
    assert torch.allclose(warp_volume(x, shift)[..., :-1], x[..., 1:], atol=1e-6)


def test_register_pair_rejects_wrong_size():
    model = DPWCRegistration(ModelConfig(img_size=(64, 64, 96)))
    with pytest.raises(ValueError, match="inputs must both be"):
        register_pair(model, np.zeros((32, 32, 48), np.float32), np.zeros((32, 32, 48), np.float32), (1, 1, 1))
