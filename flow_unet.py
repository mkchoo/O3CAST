"""Flow U-Net for clean ozone prediction."""

import math

import torch
from torch import nn


class TimeEmbedding(nn.Module):
    def forward(self, time):
        scale = math.log(10000) / 7
        frequencies = torch.exp(-scale * torch.arange(8, device=time.device))
        angles = time[:, None] * frequencies
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class Block(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.proj = nn.Conv2d(channels, out, 3, padding=1)
        self.norm = nn.GroupNorm(8, out)
        self.act = nn.SiLU()

    def forward(self, x, modulation=None):
        x = self.norm(self.proj(x))
        if modulation is not None:
            scale, shift = modulation.chunk(2, dim=1)
            x = x * (1 + scale) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(128, 2 * out))
        self.block1 = Block(channels, out)
        self.block2 = Block(out, out)
        self.res_conv = nn.Conv2d(channels, out, 1) if channels != out else nn.Identity()

    def forward(self, x, time):
        h = self.block1(x, self.mlp(time)[:, :, None, None])
        return self.block2(h) + self.res_conv(x)


class Downsample(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.net = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(4 * channels, out, 1))

    def forward(self, x):
        return self.net(x)


class Upsample(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(channels, out, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class GlobalResponseNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, x):
        norm = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        response = norm / (norm.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * response) + self.beta + x


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6, elementwise_affine=False)
        self.channelwise = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            GlobalResponseNorm(4 * channels),
            nn.Linear(4 * channels, channels),
        )

    def forward(self, x):
        h = self.depthwise(x).permute(0, 2, 3, 1)
        return self.channelwise(self.norm(h)).permute(0, 3, 1, 2) + x


class SpatialGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.conv_spatial = nn.Conv2d(channels, channels, 7, padding=9, dilation=3, groups=channels)
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 16, bias=False),
            nn.ReLU(),
            nn.Linear(channels // 16, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        spatial = self.conv1(self.conv_spatial(self.conv0(x)))
        weights = self.fc(self.avg_pool(x).flatten(1))
        return weights[:, :, None, None] * spatial * x


class TemporalAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj_1 = nn.Conv2d(channels, channels, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = SpatialGate(channels)
        self.proj_2 = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        h = self.activation(self.proj_1(x))
        return self.proj_2(self.spatial_gating_unit(h)) + x


class TimeModulation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mapper = nn.Linear(128, 2 * channels)

    def forward(self, x, time):
        scale, shift = self.mapper(time)[:, :, None, None].chunk(2, dim=1)
        return x * (1 + scale) + shift


class TemporalBlock(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.res_block = ConvNeXtBlock(channels)
        self.timestep_block = TimeModulation(channels)
        self.temporal_attn = TemporalAttention(channels)
        self.dim_mapper = nn.Conv2d(channels, out, 1) if channels != out else nn.Identity()

    def forward(self, x, time):
        x = self.timestep_block(self.res_block(x), time)
        return self.dim_mapper(self.temporal_attn(x))


class Bottleneck(nn.Module):
    """Mix the 24 frames jointly, with four encoder-to-decoder skips."""

    def __init__(self):
        super().__init__()
        channels = [24 * 64] + [256] * 3 + [512] * 4
        self.layers = nn.ModuleList(TemporalBlock(c, 256) for c in channels)
        self.final_conv = TemporalBlock(256, 24 * 64)

    def forward(self, x, time):
        z = x.flatten(1, 2)
        skips = []
        for layer in self.layers[:4]:
            z = layer(z, time)
            skips.append(z)
        for layer in self.layers[4:]:
            z = layer(torch.cat((z, skips.pop()), dim=1), time)
        return self.final_conv(z, time).reshape_as(x)


def stage(channels, out, resize):
    return nn.ModuleList([ResnetBlock(channels, out), ResnetBlock(out, out), resize])


class FlowUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_conv = nn.Conv2d(2, 16, 7, padding=3)
        self.time_mlp = nn.Sequential(
            TimeEmbedding(), nn.Linear(16, 128), nn.GELU(), nn.Linear(128, 128)
        )
        self.downs = nn.ModuleList(
            [
                stage(16, 16, Downsample(16, 16)),
                stage(16 + 7, 16, Downsample(16, 32)),
                stage(32, 32, nn.Conv2d(32, 64, 3, padding=1)),
            ]
        )
        self.hid = Bottleneck()
        self.ups = nn.ModuleList(
            [
                stage(64, 64, Upsample(64, 32)),
                stage(32, 32, Upsample(32, 16)),
                stage(16 + 16, 16, nn.Conv2d(16, 16, 3, padding=1)),
            ]
        )
        self.final_res_block = ResnetBlock(16, 16)
        self.final_conv = nn.Conv2d(16, 1, 1)

    def forward(self, noisy, time, forecast, rdaps):
        """Condition on SimVP at 360 x 360 and the RDAPS center at 180 x 180."""
        batch, frames = noisy.shape[:2]
        embedding = self.time_mlp(time)
        frame_time = embedding.repeat_interleave(frames, dim=0)
        x = torch.cat((forecast.to(noisy.dtype), noisy), dim=2)
        x = self.init_conv(x.flatten(0, 1))

        for i, (first, second, down) in enumerate(self.downs):
            if i == 1:
                weather = rdaps[..., 30:210, 30:210].flatten(0, 1)
                x = torch.cat((x, weather.to(x.dtype)), dim=1)
            x = first(x, frame_time)
            if i == 0:
                skip = x
            x = down(second(x, frame_time))

        x = self.hid(x.unflatten(0, (batch, frames)), embedding).flatten(0, 1)
        for i, (first, second, up) in enumerate(self.ups):
            if i == 2:
                x = torch.cat((x, skip), dim=1)
            x = up(second(first(x, frame_time), frame_time))

        x = self.final_res_block(x, frame_time)
        return self.final_conv(x).reshape_as(noisy)
