import random

import torch.nn as nn
import torch.nn.functional as F

from .fsse import FSSE
from .frft import FrFT
from .masking import scrsm

class ReconstructionDecoder(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        def up_block(cin, cout, gn_groups=32):

            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                safe_gn(cout, gn_groups),
                nn.ReLU(inplace=True),

                nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
                safe_gn(cout, gn_groups),
                nn.ReLU(inplace=True),
            )

        self.up1 = up_block(in_ch,      in_ch // 2)
        self.up2 = up_block(in_ch // 2, in_ch // 4)
        self.up3 = up_block(in_ch // 4, in_ch // 8)
        self.up4 = up_block(in_ch // 8, in_ch // 16)

        self.conv5 = nn.Conv2d(in_ch // 16, out_ch, kernel_size=1)

    def forward(self, x):
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.conv5(x)
        return x

def safe_gn(c, max_groups=32):

    g = min(max_groups, c)
    while g > 1 and (c % g) != 0:
        g -= 1
    return nn.GroupNorm(g, c, eps=1e-6)

def grad2d(img):
    dx = img[..., :, 1:] - img[..., :, :-1]
    dy = img[..., 1:, :] - img[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return dx, dy


class FracMaskFormerPretraining(nn.Module):
    def __init__(self, config, in_channels=60):
        super().__init__()
        self.fsse = FSSE(config.resnet.num_layers, config.resnet.width_factor, in_channels=in_channels)
        self.decoder = ReconstructionDecoder(1024, in_channels)
        self.frft = FrFT()

    def forward(self, image, step=1):
        self.frft.device = image.device
        batch, channels, height, width = image.shape
        orders = (0.45, 0.5, 0.55) if step < 10000 else (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)
        order = random.choice(orders)
        target_frft = self.frft.FRFT2D(image, order)
        keep = scrsm(batch, height, width, image.device)
        masked_image = self.frft.IFRFT2D(target_frft * keep, order).real
        features, _ = self.fsse(masked_image)
        prediction = self.decoder(features)

        px, py = grad2d(prediction)
        xx, xy = grad2d(image)
        edge_loss = (px - xx).abs().mean() + (py - xy).abs().mean()
        prediction_frft = self.frft.FRFT2D(prediction, order)
        missing = (1.0 - keep).expand(batch, channels, height, width)
        denominator = missing.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        real_error = (prediction_frft.real - target_frft.real).abs()
        imaginary_error = (prediction_frft.imag - target_frft.imag).abs()
        fractional_loss = (((real_error + imaginary_error) * missing).sum(
            dim=(1, 2, 3), keepdim=True
        ) / denominator).mean()
        reconstruction_loss = F.l1_loss(prediction, image)
        return fractional_loss + 0.1 * edge_loss + 0.6 * reconstruction_loss
