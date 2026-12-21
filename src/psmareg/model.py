"""Build the DPWC registration model and load pretrained weights."""

from __future__ import annotations

import types
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn

from .dpwc import VXM_DWPC, ResizeFlow, Warp


@dataclass
class ModelConfig:
    """DPWC architecture. The defaults are the settings of all released models."""

    img_size: tuple[int, int, int] = (192, 192, 288)
    encoder_channels: tuple[int, ...] = (32, 64, 128, 192, 256)
    encoder_out_indices: tuple[int, ...] = (1, 2, 3, 4)
    decoder_channels: tuple[int, ...] = (512, 384, 256, 128)
    decoder_out_indices: tuple[int, ...] = (4, 3, 2, 1)
    corr_radius: tuple[int, ...] = (0, 3, 2, 1)   # 0 = global correlation at the coarsest level
    kernel_size: int | tuple[int, ...] = (3, 3)
    res_skip: bool = False
    svf: bool = True                              # integrate each level's velocity field
    svf_steps: int = 7                            # scaling-and-squaring steps
    bidirectional: bool = True                    # also predict the backward field (cycle loss)

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in known})


def _block(cfg: ModelConfig, **extra) -> dict:
    return dict(kernel_size=cfg.kernel_size, res_skip=cfg.res_skip, bias=True,
                norm_name=("INSTANCE", {"affine": False}),
                act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.2}),
                dropout=None, **extra)


def build_network(cfg: ModelConfig) -> VXM_DWPC:
    skip_channels = tuple(cfg.encoder_channels[i] for i in cfg.encoder_out_indices)[::-1]
    config = types.SimpleNamespace(
        bidirectional=cfg.bidirectional,
        encoder_cfg=dict(
            spatial_dims=3, in_chan=1, down=True,
            out_channels=list(cfg.encoder_channels), out_indices=list(cfg.encoder_out_indices),
            block_config=_block(cfg, down_first=True, conv_down=True, pool_name=None),
        ),
        decoder_cfg=dict(
            image_size=list(cfg.img_size), spatial_dims=3,
            skip_channels=list(skip_channels), corr_radius=list(cfg.corr_radius),
            out_channels=list(cfg.decoder_channels), out_indices=list(cfg.decoder_out_indices),
            composition="compose", svf=cfg.svf, svf_steps=cfg.svf_steps,
            block_config=_block(cfg, up_transp_conv=True, transp_bias=False, upsample_kernel_size=2),
        ),
    )
    return VXM_DWPC(config)


class DPWCRegistration(nn.Module):
    """DPWC network plus upsampling of its finest (half-resolution) field to the input size.

    forward(moving, fixed) -> (flow, bck_flow): voxel displacement fields of shape (B, 3, *img_size)
    that warp moving to fixed (flow) and fixed to moving (bck_flow; None if not bidirectional).
    """

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.net = build_network(self.cfg)
        scale = 2 ** self.cfg.decoder_out_indices[-1]
        self.resize = ResizeFlow(spatial_scale=scale, flow_scale=scale, ndim=3)
        self.warp = Warp(image_size=self.cfg.img_size, interp_mode="bilinear")

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor):
        flows, bck_flows = self.net(moving, fixed)
        flow = self.resize(flows[-1])
        bck_flow = self.resize(bck_flows[-1]) if bck_flows is not None else None
        return flow, bck_flow


# Training-run hyperparameter names -> ModelConfig fields (to read the original checkpoints).
_LEGACY_KEYS = {"img_size": "img_size", "dpwc_encoder_out_channels": "encoder_channels",
                "dpwc_encoder_out_indices": "encoder_out_indices",
                "dpwc_decoder_out_channels": "decoder_channels",
                "dpwc_decoder_out_indices": "decoder_out_indices", "dpwc_corr_radius": "corr_radius",
                "dpwc_block_kernel_size": "kernel_size", "dpwc_block_res_skip": "res_skip",
                "svf": "svf", "svf_steps": "svf_steps", "use_cycle_consistency": "bidirectional"}


def resolve_path(path: str | Path) -> str:
    """Local path, or hf://<user>/<repo>/<file> downloaded from the HuggingFace Hub (cached)."""
    path = str(path)
    if not path.startswith("hf://"):
        return path
    parts = path[len("hf://"):].split("/", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"expected hf://<user>/<repo>/<file>, got {path}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError('hf:// paths need huggingface_hub: pip install -e ".[hub]"') from e
    return hf_hub_download(repo_id=f"{parts[0]}/{parts[1]}", filename=parts[2])


def _read_checkpoint(path: str | Path) -> tuple[ModelConfig, dict]:
    """(config, network state_dict) from any of the three checkpoint kinds:
    a release file ({"config", "state_dict"}), a Lightning checkpoint of this repo's training
    (hyper_parameters["model"], keys "model.net.*"), or an original research checkpoint (keys "net.*").
    `path` may also be hf://<user>/<repo>/<file>."""
    ckpt = torch.load(resolve_path(path), map_location="cpu", weights_only=False)
    if "config" in ckpt:
        return ModelConfig.from_dict(ckpt["config"]), ckpt["state_dict"]
    hp, sd = ckpt["hyper_parameters"], ckpt["state_dict"]
    if isinstance(hp.get("model"), dict):
        return ModelConfig.from_dict(hp["model"]), {k[len("model.net."):]: v for k, v in sd.items()
                                                    if k.startswith("model.net.")}
    cfg = ModelConfig.from_dict({new: hp[old] for old, new in _LEGACY_KEYS.items() if old in hp})
    return cfg, {k[len("net."):]: v for k, v in sd.items() if k.startswith("net.")}


def load_pretrained(path: str | Path, device: str | torch.device = "cpu") -> DPWCRegistration:
    """Build the model from a checkpoint's own config and load its weights (eval mode)."""
    cfg, state = _read_checkpoint(path)
    model = DPWCRegistration(cfg)
    model.net.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_weights(model: DPWCRegistration, path: str | Path) -> None:
    """Load a checkpoint's weights into an existing model (architectures must match)."""
    _, state = _read_checkpoint(path)
    model.net.load_state_dict(state, strict=True)


def save_pretrained(model: DPWCRegistration, path: str | Path, **meta) -> None:
    """Save weights and architecture only (no optimizer state)."""
    torch.save({"config": asdict(model.cfg), "state_dict": model.net.state_dict(), **meta}, str(path))
