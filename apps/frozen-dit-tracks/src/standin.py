"""CPU stand-in for a frozen video DiT's queries and keys.

This is not CogVideoX, Wan or Cosmos. Each token is a Gaussian pool of RGB.
Two heads embed that colour with the same quadratic map the upstream tests use
for positions, so a dot product is a negative squared colour distance. Head 1
is a noisier, flatter copy. The vendored tracker turns those tensors into
tracks. No weight file is read.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

COLOR_SCALE = 800.0
POOL_SIGMA = 8.0
NOISE_STD = 0.15
HEAD1_SCALE = 0.25


def soft_token_colors(rgb: torch.Tensor, sigma: float) -> torch.Tensor:
    """(N, 3, H, W) in [0, 1] -> (N, 3, H/16, W/16) sampled at token centres."""
    if rgb.shape[-2] % 16 or rgb.shape[-1] % 16:
        raise ValueError("frame size must be a multiple of 16")
    if sigma <= 0:
        return rgb[:, :, 8::16, 8::16]
    radius = int(round(sigma * 2))
    coords = torch.arange(-radius, radius + 1, dtype=rgb.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    channels = rgb.shape[1]
    kx = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    ky = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    horizontal = F.conv2d(F.pad(rgb, (radius, radius, 0, 0), mode="reflect"), kx, groups=channels)
    blurred = F.conv2d(F.pad(horizontal, (0, 0, radius, radius), mode="reflect"), ky, groups=channels)
    return blurred[:, :, 8::16, 8::16]


def quadratic_embed(code: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Map (..., C) so q·k = -(scale/2) ||q_code - k_code||^2 plus a row constant."""
    norm = (code * code).sum(dim=-1, keepdim=True)
    ones = torch.ones_like(norm)
    queries = torch.cat((code * scale, ones * scale), dim=-1)
    keys = torch.cat((code, -0.5 * norm), dim=-1)
    return queries, keys


def _stable_noise(color: torch.Tensor, std: float, seed: int) -> torch.Tensor:
    """Per-frame noise fixed by the colour sum, so a frame is the same in every chunk."""
    noise = torch.empty_like(color)
    for index in range(color.shape[0]):
        key = int(color[index].detach().sum().item() * 1_000_000.0) % 2_147_483_647
        generator = torch.Generator()
        generator.manual_seed((int(seed) * 10007 + key) % 2_147_483_647)
        noise[index] = torch.randn(color[index].shape, generator=generator)
    return noise * std


class AppearanceStandIn:
    """Interface the vendored ``track`` calls: ``encode_frames`` and ``forward_capture``."""

    device = torch.device("cpu")
    heads = 2

    def __init__(
        self,
        seed: int,
        color_scale: float = COLOR_SCALE,
        pool_sigma: float = POOL_SIGMA,
        noise_std: float = NOISE_STD,
        head1_scale: float = HEAD1_SCALE,
    ) -> None:
        self.seed = int(seed)
        self.color_scale = float(color_scale)
        self.pool_sigma = float(pool_sigma)
        self.noise_std = float(noise_std)
        self.head1_scale = float(head1_scale)

    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """(N, 3, H, W) in [-1, 1], as ``preprocess_video`` emits, to token colours."""
        rgb = (frames + 1.0) * 0.5
        return soft_token_colors(rgb, self.pool_sigma)

    def forward_capture(self, latents: torch.Tensor, _t: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Q, K shaped (heads, frames * tokens, dim), the layout ``track`` views."""
        frames, _channels, height, width = latents.shape
        color = latents.reshape(frames, 3, height * width).permute(0, 2, 1).contiguous()
        q0, k0 = quadratic_embed(color, self.color_scale)
        noisy = color + _stable_noise(color, self.noise_std, self.seed)
        q1, k1 = quadratic_embed(noisy, self.color_scale * self.head1_scale)
        queries = torch.stack((q0.reshape(-1, q0.shape[-1]), q1.reshape(-1, q1.shape[-1])), dim=0)
        keys = torch.stack((k0.reshape(-1, k0.shape[-1]), k1.reshape(-1, k1.shape[-1])), dim=0)
        return queries, keys
