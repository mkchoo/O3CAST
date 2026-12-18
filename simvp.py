"""Nested SimVP for 24 past ozone maps and 24 future RDAPS forecasts."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(conv, groups):
    return nn.Sequential(
        OrderedDict(
            conv=conv,
            norm=nn.GroupNorm(groups, conv.out_channels),
            act=nn.LeakyReLU(0.2, inplace=True),
        )
    )


class SpatialBlock(nn.Module):
    def __init__(self, channels, stride=1, up=False):
        super().__init__()
        if up:
            layer = nn.ConvTranspose2d(channels, 16, 3, stride=2, padding=1, output_padding=1)
        else:
            layer = nn.Conv2d(channels, 16, 3, stride=stride, padding=1)
        self.conv = conv_block(layer, groups=2)

    def forward(self, x):
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.enc = nn.Sequential(SpatialBlock(channels), SpatialBlock(16, stride=2))

    def forward(self, x):
        skip = self.enc[0](x)
        return self.enc[1](skip), skip


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec = nn.Sequential(
            SpatialBlock(16, up=True),
            SpatialBlock(16),
            SpatialBlock(16, up=True),
            SpatialBlock(16),
            SpatialBlock(32),
        )
        self.readout = nn.Conv2d(16, 1, 1)

    def forward(self, x, skip):
        for layer in self.dec[:-1]:
            x = layer(x)
        x = self.dec[-1](torch.cat((x, skip), dim=1))
        return self.readout(x)


class Inception(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 128, 1)
        self.layers = nn.ModuleList(
            conv_block(nn.Conv2d(128, out_channels, k, padding=k // 2, groups=8), groups=8)
            for k in (3, 5, 7, 11)
        )

    def forward(self, x):
        x = self.conv1(x)
        return sum(layer(x) for layer in self.layers)


class Translator(nn.Module):
    """Mix all 24 frames along the channel axis at 120 x 120."""

    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList(Inception(c, 256) for c in [24 * 16] + [256] * 7)
        self.dec = nn.ModuleList([Inception(256, 256)])
        self.dec.extend(Inception(512, c) for c in [256] * 6 + [24 * 16])

    def forward(self, x):
        z = x.flatten(1, 2)
        skips = []
        for layer in self.enc[:-1]:
            z = layer(z)
            skips.append(z)
        z = self.dec[0](self.enc[-1](z))
        for layer in self.dec[1:]:
            z = layer(torch.cat((z, skips.pop()), dim=1))
        return z.reshape_as(x)


class SimVP(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_ozone = Encoder(1)
        self.enc_met = Encoder(16 + 7)
        self.hid = Translator()
        self.dec = Decoder()

    def forward(self, ozone, rdaps):
        """Map [B, 24, 1, 360, 360] and [B, 24, 7, 240, 240] to future ozone."""
        x, skip = self.enc_ozone(ozone.flatten(0, 1))
        # Embed the 180 x 180 ozone domain in the wider RDAPS grid.
        x = F.pad(x, (30, 30, 30, 30))
        x, _ = self.enc_met(torch.cat((x, rdaps.flatten(0, 1)), dim=1))
        x = self.hid(x.unflatten(0, ozone.shape[:2])).flatten(0, 1)
        # Return to the ozone footprint before the two upsampling stages.
        x = self.dec(x[..., 15:105, 15:105], skip)
        return x.reshape_as(ozone)
