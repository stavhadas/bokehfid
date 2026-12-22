"""Correction B: a small network that fixes what Correction A gets wrong. Phase 4 Step 4.

Correction A asks for ``D = g_inv(r)``, the same for every image. Correction B adds a part that
also looks at the image: ``D = g_inv(r) + delta(r, image)``. Only delta is learned, so an untrained
network already behaves almost like A.

In training r is the measured blur and D the map that caused it. At test time r is the desired
blur r_star, and the output is the map to ask BokehNet for.
"""

import torch
from torch import nn

from bokehfid.response import MAX_D, ResponseCurve, inverse_knots

R_SCALE = 100.0  # px. Brings r to about the range of the image, [0, 1]
D_REF = 8.0  # Genfocus units. Above it the loss counts relative errors (students' decision)


def _block(in_ch: int, out_ch: int) -> nn.Sequential:
    layers = []
    for channels in (in_ch, out_ch):
        layers += [nn.Conv2d(channels, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
                   nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class UNetSmall(nn.Module):
    """A U-Net with ``depth`` resolutions and ``base``, ``2 * base``, ... channels.

    The way down sees more and more context at lower resolution. The way up returns to full
    resolution, and the skip connections bring back the detail lost on the way. The defaults give
    about 1.9M parameters. Height and width must be divisible by ``2 ** (depth - 1)``.
    """

    def __init__(self, in_ch: int = 4, out_ch: int = 1, base: int = 32, depth: int = 4):
        super().__init__()
        channels = [base * 2**level for level in range(depth)]
        self.down = nn.ModuleList(_block(a, b) for a, b in zip([in_ch, *channels], channels))
        self.up = nn.ModuleList(_block(channels[i] + channels[i - 1], channels[i - 1])
                                for i in range(depth - 1, 0, -1))
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        skips = []
        for level, block in enumerate(self.down):
            x = block(self.pool(x) if level else x)
            skips.append(x)
        skips.pop()  # the lowest level has no skip connection
        for block in self.up:
            x = block(torch.cat([self.upsample(x), skips.pop()], dim=1))
        return self.out(x)


class CorrectionNet(nn.Module):
    """Correction B. ``curve`` is the response curve that Correction A inverts (frozen here)."""

    def __init__(self, curve: ResponseCurve, base: int = 32, depth: int = 4):
        super().__init__()
        r, D = inverse_knots(curve)
        # Buffers: saved with the weights and moved to the GPU, but never trained.
        self.register_buffer("r_knots", torch.tensor(r, dtype=torch.float32))
        self.register_buffer("D_knots", torch.tensor(D, dtype=torch.float32))
        self.unet = UNetSmall(base=base, depth=depth)
        # B starts out exactly equal to A: the last layer outputs 0, so delta = 0. The scale starts
        # at 1 and not at 0.1. With a small scale and a random last layer, delta began small and
        # noisy and grew far too slowly: the overfit test on 4 runs got from an error of D of 8.8
        # to only 6.9 in 300 steps. With this start it reaches about 0.2 in 200.
        nn.init.zeros_(self.unet.out.weight)
        nn.init.zeros_(self.unet.out.bias)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def g_inv(self, r):
        """Correction A: the same values as ``response.invert_response``, and differentiable."""
        knots, values = self.r_knots, self.D_knots
        inside = r.clamp(knots[0], knots[-1])
        right = torch.searchsorted(knots, inside.detach().contiguous()).clamp(1, len(knots) - 1)
        share = (inside - knots[right - 1]) / (knots[right] - knots[right - 1])
        D = values[right - 1] + share * (values[right] - values[right - 1])
        D = torch.where(r < knots[0], torch.zeros_like(D), D)
        return torch.where(r > knots[-1], torch.full_like(D, MAX_D), D)

    def forward(self, r_256, aif_256):
        """The map to ask for, (N, 1, H, W) in Genfocus units, from r in px and the sRGB image."""
        delta = self.scale * self.unet(torch.cat([r_256 / R_SCALE, aif_256], dim=1))
        raw = self.g_inv(r_256) + delta
        # Clamp the value but let the gradient through. A plain clamp has gradient 0 outside the
        # range, and near the focus g_inv is 0, so a slightly negative delta could never recover.
        return raw + (raw.clamp(0, MAX_D) - raw).detach()


def weighted_error(D_hat, D_target):
    """Absolute error of D times ``D_REF / max(D, D_REF)``, per pixel.

    Up to D = 8 this is the plain error. Above it, the same percentage costs the same at every D.
    Otherwise 10% off would cost 10 at D = 100 but 1 at D = 10, and large D would rule training.
    """
    return (D_hat - D_target).abs() * D_REF / D_target.clamp(min=D_REF)


def correction_loss(D_hat, D_target, mask, lam_tv: float):
    """Returns (total, l1, tv), with ``total = l1 + lam_tv * tv``.

    l1: mean :func:`weighted_error` over the pixels where ``mask`` is True. Elsewhere we don't
        know which D gives the measured blur.
    tv: mean jump between neighbouring pixels, across plus down, over the whole map. It keeps the
        map smooth and is the only term that acts where the mask is False.
    """
    mask = mask.to(D_hat.dtype)
    l1 = (weighted_error(D_hat, D_target) * mask).sum() / mask.sum().clamp(min=1)
    tv = (D_hat.diff(dim=-1).abs().mean() + D_hat.diff(dim=-2).abs().mean())
    return l1 + lam_tv * tv, l1, tv


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model: CorrectionNet, curve: ResponseCurve, **info):
    """Everything needed to use the network again, as plain values and tensors."""
    torch.save({"state": model.state_dict(), "curve": vars(curve).copy(), **info}, path)


def load_checkpoint(path, device="cpu") -> tuple[CorrectionNet, dict]:
    """(network ready for use, the saved dict). Needs ``base`` and ``depth`` in the saved info."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = CorrectionNet(ResponseCurve(**saved["curve"]), saved["base"], saved["depth"])
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved
