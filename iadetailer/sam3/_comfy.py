"""The few ComfyUI helpers the vendored SAM 3 code imports, in plain torch.

Forge and Forge Neo have no `comfy` package, so these stand in for
comfy.ldm.modules.attention, comfy.ldm.flux.math/layers, comfy.ops,
comfy.ldm.cascade.common, comfy.utils and comfy.model_management. Each one
does what its ComfyUI original does on the plain PyTorch path.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------- attention


def optimized_attention(q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **_):
    """comfy's attention_pytorch: (B, N, H*D) in and out, or (B, H, N, D) in
    with skip_reshape."""
    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, inner = q.shape
        dim_head = inner // heads
        q, k, v = (t.reshape(b, -1, heads, dim_head).transpose(1, 2) for t in (q, k, v))
    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
    if skip_output_reshape:
        return out
    return out.transpose(1, 2).reshape(b, -1, heads * dim_head)


# ------------------------------------------------------------------ rope


def _rope(pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
    assert dim % 2 == 0
    device = pos.device if pos.device.type not in ("mps",) else torch.device("cpu")
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=device)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float32, device=device), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = out.reshape(*out.shape[:-1], 2, 2)
    return out.to(dtype=torch.float32, device=pos.device)


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    if x_.shape[2] != 1 and freqs_cis.shape[2] != 1 and x_.shape[2] != freqs_cis.shape[2]:
        freqs_cis = freqs_cis[:, :, : x_.shape[2]]
    x_out = freqs_cis[..., 0] * x_[..., 0]
    x_out.addcmul_(freqs_cis[..., 1], x_[..., 1])
    return x_out.reshape(*x.shape).type_as(x)


def apply_rope(xq, xk, freqs_cis):
    return apply_rope1(xq, freqs_cis), apply_rope1(xk, freqs_cis)


class EmbedND(nn.Module):
    def __init__(self, dim: int, theta: int, axes_dim: list):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        n_axes = ids.shape[-1]
        emb = torch.cat([_rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)], dim=-3)
        return emb.unsqueeze(1)


# ------------------------------------------------------------------- ops


def cast_to_input(weight, input, non_blocking=False, copy=True):
    if weight.dtype == input.dtype and weight.device == input.device and not copy:
        return weight
    return weight.to(dtype=input.dtype, device=input.device, non_blocking=non_blocking, copy=copy)


def LayerNorm2d_op(operations):
    class LayerNorm2d(operations.LayerNorm):
        def forward(self, x):
            return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    return LayerNorm2d


class _Cast:
    """Layers that skip weight init (the checkpoint overwrites it) and cast
    their weights to the input's dtype, as comfy.ops.manual_cast does."""

    class Linear(nn.Linear):
        def reset_parameters(self):
            return None

        def forward(self, x):
            return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    class Conv2d(nn.Conv2d):
        def reset_parameters(self):
            return None

        def forward(self, x):
            return self._conv_forward(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    class ConvTranspose2d(nn.ConvTranspose2d):
        def reset_parameters(self):
            return None

        def forward(self, x, output_size=None):
            return F.conv_transpose2d(
                x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype),
                self.stride, self.padding, self.output_padding, self.groups, self.dilation,
            )

    class LayerNorm(nn.LayerNorm):
        def reset_parameters(self):
            return None

        def forward(self, x):
            w = None if self.weight is None else self.weight.to(x.dtype)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return F.layer_norm(x, self.normalized_shape, w, b, self.eps)

    class GroupNorm(nn.GroupNorm):
        def reset_parameters(self):
            return None

        def forward(self, x):
            w = None if self.weight is None else self.weight.to(x.dtype)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return F.group_norm(x, self.num_groups, w, b, self.eps)

    class Embedding(nn.Embedding):
        def reset_parameters(self):
            return None

    Conv1d = nn.Conv1d
    Conv3d = nn.Conv3d


operations = _Cast


# ------------------------------------------------------ model management


def intermediate_device():
    return torch.device("cpu")


def is_device_cuda(device) -> bool:
    return getattr(torch.device(device), "type", "") == "cuda"


def get_data_stream(device):
    return None


def common_upscale(samples, width, height, upscale_method, crop):
    """comfy.utils.common_upscale for the methods the SAM 3 code asks for
    (bilinear, bicubic; crop is always "disabled" there)."""
    return F.interpolate(samples, size=(height, width), mode=upscale_method)
