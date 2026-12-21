"""Loss sanity checks on small random volumes (CPU)."""

import pytest
import torch

from psmareg.dpwc import Warp
from psmareg.losses import (
    LNCC, LossConfig, RegistrationLoss, cycle_loss, grad_loss, jacobian_determinant, lesion_jacobian_loss,
    sparse_dice_loss,
)

S = (16, 20, 24)


@pytest.fixture
def warp():
    return Warp(image_size=S, interp_mode="bilinear")


def test_identity_field(warp):
    zero = torch.zeros(1, 3, *S)
    assert torch.allclose(jacobian_determinant(zero), torch.ones(1, *S))
    assert grad_loss(zero) == 0
    assert cycle_loss(zero, zero, warp) == 0
    assert lesion_jacobian_loss(zero, torch.ones(1, 1, *S)) == 0


def test_similarity_of_identical_inputs(warp):
    x = torch.rand(1, 1, *S)
    lab = torch.randint(0, 10, (1, 1, *S))
    assert LNCC(9)(x, x) < -0.99
    assert sparse_dice_loss(lab, lab, torch.zeros(1, 3, *S), warp, num_classes=10, k=4) < 1e-4


def test_empty_lesion_mask_is_zero_with_graph():
    flow = torch.randn(1, 3, *S, requires_grad=True)
    loss = lesion_jacobian_loss(flow, torch.zeros(1, 1, *S))
    assert loss == 0 and loss.requires_grad


@pytest.mark.parametrize("mask", ["baseline", "followup"])
def test_total_loss_backward(warp, mask):
    flow = (torch.randn(1, 3, *S) * 0.5).requires_grad_()
    bck = (torch.randn(1, 3, *S) * 0.5).requires_grad_()
    les = (torch.rand(1, 1, *S) > 0.8).float()
    loss_fn = RegistrationLoss(LossConfig(num_classes=10, dice_k=4, lesion_mask=mask), warp)
    total, terms = loss_fn(torch.rand(1, 1, *S), torch.rand(1, 1, *S), torch.randint(0, 10, (1, 1, *S)),
                           torch.randint(0, 10, (1, 1, *S)), flow, bck, lesion_mask=les, moving_lesion_mask=les)
    total.backward()
    assert set(terms) == {"ncc", "dice", "grad", "cycle", "lesion", "neg_jac_fraction"}
    assert flow.grad is not None and bck.grad is not None
