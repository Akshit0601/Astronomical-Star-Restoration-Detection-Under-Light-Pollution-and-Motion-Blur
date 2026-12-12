import torch
import torch.nn as nn


class DeblurLoss(nn.Module):
    """Charbonnier (optionally brightness-weighted so stars matter more than sky) + FFT-magnitude L1."""
    def __init__(self, fft_weight=0.1, star_weight=2.0, eps=1e-6):
        super().__init__()
        self.fw, self.sw, self.eps = fft_weight, star_weight, eps

    def forward(self, pred, target):
        pred, target = pred.float(), target.float()
        l = torch.sqrt((pred - target) ** 2 + self.eps)
        if self.sw > 0:
            l = l * (1.0 + self.sw * target.clamp(0, 1))
        loss = l.mean()
        if self.fw > 0:
            loss = loss + self.fw * (torch.fft.rfft2(pred) - torch.fft.rfft2(target)).abs().mean()
        return loss


def psnr(pred, target):
    mse = ((pred.clamp(0, 1) - target) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()
