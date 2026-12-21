"""Model build, forward shapes and save/load round trip (small volume, random weights, CPU)."""

import torch

from psmareg import DPWCRegistration, ModelConfig, load_pretrained, save_pretrained

SIZE = (64, 64, 96)


def test_forward_shapes():
    model = DPWCRegistration(ModelConfig(img_size=SIZE)).eval()
    x = torch.rand(1, 1, *SIZE)
    with torch.no_grad():
        flow, bck = model(x, x)
    assert flow.shape == bck.shape == (1, 3, *SIZE)


def test_save_load_roundtrip(tmp_path):
    model = DPWCRegistration(ModelConfig(img_size=SIZE))
    path = tmp_path / "model.pt"
    save_pretrained(model, path)
    loaded = load_pretrained(path)
    assert loaded.cfg == model.cfg
    for a, b in zip(model.net.state_dict().values(), loaded.net.state_dict().values()):
        assert torch.equal(a, b)
