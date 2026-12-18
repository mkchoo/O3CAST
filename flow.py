"""Rectified flow conditioned on the SimVP forecast and future RDAPS fields."""

import hashlib
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from flow_unet import FlowUNet


def autocast(device):
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def initial_noise(forecast, base_times):
    """Reproduce the evaluation noise for each UTC initialization on any device."""
    if len(base_times) != len(forecast):
        raise ValueError("Expected one UTC timestamp per forecast")
    noise = []
    for i, stamp in enumerate(base_times):
        key = hashlib.sha1(stamp.encode()).hexdigest()[:16]
        generator = torch.Generator().manual_seed(42 + int(key, 16) + i)
        noise.append(torch.randn(forecast.shape[1:], generator=generator))
    return torch.stack(noise).to(forecast.device)


class RectifiedFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FlowUNet()

    def velocity(self, x, time, forecast, rdaps):
        # The network predicts clean ozone. Convert it to a velocity along the path.
        clean = self.model(x, time, forecast, rdaps)
        remaining = (1 - time).clamp_min(0.005)
        return (clean - x) / remaining[:, None, None, None, None]

    def forward(self, target, forecast, rdaps):
        """Match the velocity from Gaussian noise to the full future ozone field."""
        noise = torch.randn_like(target)
        time = 0.99 * torch.rand(len(target), device=target.device)
        x = noise.lerp(target, time[:, None, None, None, None])
        velocity = self.velocity(x, time, forecast, rdaps)
        return F.mse_loss(velocity.float(), target - noise)

    @torch.no_grad()
    def sample(self, forecast, rdaps, base_times):
        """Integrate from the noised SimVP forecast using 64 midpoint grid points."""
        noise = initial_noise(forecast, base_times)
        x = 0.8 * noise + 0.2 * forecast.float()
        times = torch.linspace(0.2, 1.0, 64, device=x.device)
        for start, end in pairwise(times):
            time = start.expand(len(x))
            dt = end - start
            slope = self.velocity(x, time, forecast, rdaps)
            midpoint = x + 0.5 * dt * slope
            x = x + dt * self.velocity(midpoint, time + 0.5 * dt, forecast, rdaps)
        return x
