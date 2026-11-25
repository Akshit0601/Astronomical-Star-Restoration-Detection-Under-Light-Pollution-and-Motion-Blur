"""
lp_unet.py

U-Net for light-pollution removal, shaped by the data:

  - Stars are tiny (FWHM ~3-9 px) and sparse; synthetic/real skyglow B(x,y) is smooth
    on >40 px scales. In mode="background" the network predicts B at 1/8 resolution
    and upsamples it bilinearly, then output = input - B_hat. B_hat cannot contain
    star-scale structure, so the network cannot erase stars by construction.
  - Downsampling uses average pooling: max-pooling propagates bright point sources
    into the background estimate (a dilation - the opposite of the top-hat opening).
  - GroupNorm (small batches, dark skewed intensities), residual blocks, SiLU.
  - Reflect padding in every conv: zero padding biases the smooth background estimate
    at patch borders (visible as dark/bright frames in early previews).
  - Global-context block in the bottleneck: colour cast / sky level are patch-wide.

  mode="residual": full-resolution U-Net output r, output = input - r (comparison model).

Channels: base * (1, 2, 4, 8, 8) at scales (1, 1/2, 1/4, 1/8, 1/16).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    return nn.GroupNorm(min(8, c // 4), c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, padding_mode="reflect")
        self.n1 = _gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, padding_mode="reflect")
        self.n2 = _gn(cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class GlobalContext(nn.Module):
    """Patch-wide statistics -> per-channel scale and shift (FiLM from global pool)."""

    def __init__(self, c):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // 2), nn.SiLU(), nn.Linear(c // 2, 2 * c))

    def forward(self, x):
        s, b = self.mlp(x.mean(dim=(2, 3))).chunk(2, dim=1)
        return x * (1 + s[:, :, None, None]) + b[:, :, None, None]


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = ResBlock(cin, cout)

    def forward(self, x):
        return self.block(F.avg_pool2d(x, 2))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = ResBlock(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class LPUNet(nn.Module):
    MULTIPLE = 16

    def __init__(self, base=32, mode="background"):
        super().__init__()
        assert mode in ("background", "residual")
        self.mode = mode
        c = [base, base * 2, base * 4, base * 8, base * 8]
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, padding=1, padding_mode="reflect"), nn.SiLU(), ResBlock(c[0], c[0]))
        self.d1, self.d2, self.d3, self.d4 = Down(c[0], c[1]), Down(c[1], c[2]), Down(c[2], c[3]), Down(c[3], c[4])
        self.mid = nn.Sequential(ResBlock(c[4], c[4]), GlobalContext(c[4]), ResBlock(c[4], c[4]))
        self.u3 = Up(c[4], c[3], c[3])                    # -> 1/8
        if mode == "background":
            self.head = nn.Conv2d(c[3], 3, 1)               # background at 1/8 res
        else:
            self.u2, self.u1, self.u0 = Up(c[3], c[2], c[2]), Up(c[2], c[1], c[1]), Up(c[1], c[0], c[0])
            self.head = nn.Conv2d(c[0], 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        """x: (N,3,H,W) in [0,1]. Returns dict(output, background)."""
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.MULTIPLE, (-W) % self.MULTIPLE
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        s0 = self.stem(xp)
        s1 = self.d1(s0)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        h = self.u3(self.mid(self.d4(s3)), s3)
        if self.mode == "background":
            b = F.softplus(self.head(h), beta=20)          # B >= 0, near-linear above ~0.05
            b = F.interpolate(b, size=xp.shape[-2:], mode="bilinear", align_corners=False)
            b = b[..., :H, :W]
            out = x - b
        else:
            h = self.u0(self.u1(self.u2(h, s2), s1), s0)
            r = self.head(h)[..., :H, :W]
            out, b = x - r, r
        return {"output": out, "background": b}


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
