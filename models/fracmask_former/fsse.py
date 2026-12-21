# Portions adapted from TransUNet and modified for FracMask-Former. See NOTICE.
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frft import FrFT

class MultiScaleConv(nn.Module):
    def __init__(self, cin, cmid=None):
        super().__init__()
        cmid = cmid or cin
        assert cmid % 4 == 0, "cmid must be divisible by 4"

        self.split_c = cmid // 4


        self.conv3 = nn.Conv2d(self.split_c, self.split_c, kernel_size=3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(self.split_c, self.split_c, kernel_size=5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(self.split_c, self.split_c, kernel_size=7, padding=3, bias=False)
        self.conv9 = nn.Conv2d(self.split_c, self.split_c, kernel_size=9, padding=4, bias=False)


    def forward(self, x):

        c1, c2, c3, c4 = torch.split(x, self.split_c, dim=1)

        out1 = self.conv3(c1)
        out2 = self.conv5(c2)
        out3 = self.conv7(c3)
        out4 = self.conv9(c4)

        out = torch.cat([out1, out2, out3, out4], dim=1)


        return out

class StdConv2d(nn.Conv2d):

    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)

def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride,
                     padding=1, bias=bias, groups=groups)

def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride,
                     padding=0, bias=bias)

def project_fractional_features(features, order, transform, inverse, projection, **transform_options):
    coefficients = transform(features, order, **transform_options)
    mixed = projection(torch.cat((coefficients.real, coefficients.imag), dim=1))
    real, imag = torch.chunk(mixed, 2, dim=1)
    restored = inverse(torch.complex(real, imag), order, **transform_options).abs()
    return restored / (torch.sqrt(torch.sum(restored ** 2, dim=(2, 3), keepdim=True)) + 1e-6)


class MFEB(nn.Module):
    def __init__(self, cin, cout=None, cmid=None, stride=1, device="cpu"):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout // 4

        if stride != 1 or cin != cout:
            self.downsample = conv1x1(cin, cout, stride, bias=False)

            self.gn_proj = nn.GroupNorm(32, cout, eps=1e-6)

        self.gn_pre = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv_pre = conv1x1(cin, cmid, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.gn_pre2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv_pre2 = conv3x3(cmid, cmid, stride, bias=False)


        self.muticonv = MultiScaleConv(cmid,cmid)

        self.spa_gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.spa_conv1x1 = conv1x1(cmid, cmid, bias=False)


        self.alpha_spa_raw = nn.Parameter(torch.tensor(0.0))
        self.alpha_spe_raw = nn.Parameter(torch.tensor(0.0))


        self.eps = 1e-3

        self.frft_spa_conv1x1 = conv1x1(cmid*2, cmid*2, bias=False)
        self.frft_spa_conv1x1_2 = conv1x1(cmid*2, cmid, bias=False)
        self.gn_frft_spa = nn.GroupNorm(32, cmid, eps=1e-6)


        self.frft_spe_conv1x1 = conv1x1(cmid*2, cmid*2, bias=False)
        self.frft_spe_conv1x1_2 = conv1x1(cmid*2, cmid, bias=False)
        self.gn_frft_spe = nn.GroupNorm(32, cmid, eps=1e-6)

        self.fuse_conv = conv1x1(cmid * 3, cout, bias=False)
        self.fuse_gn = nn.GroupNorm(32, cout, eps=1e-6)
        self.frft = FrFT(device=device)

        self.scale_spa_raw  = nn.Parameter(torch.tensor(0.0))
        self.scale_spaF_raw = nn.Parameter(torch.tensor(0.0))
        self.scale_speF_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        self.frft.device = x.device
        residual = x
        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)
        y = self.relu(self.gn_pre(self.conv_pre(x)))
        y = self.relu(self.gn_pre2(self.conv_pre2(y)))
        fea_time = self.muticonv(y)
        fea_time = self.spa_conv1x1(fea_time)
        fea_time = self.relu(self.spa_gn2(fea_time))


        alpha_spa = 0.2 + 0.6 * torch.sigmoid(self.alpha_spa_raw)
        y_spa = project_fractional_features(
            y, alpha_spa, self.frft.FRFT2D, self.frft.IFRFT2D, self.frft_spa_conv1x1
        )
        alpha_spe = 0.2 + 0.6 * torch.sigmoid(self.alpha_spe_raw)
        y_spe = project_fractional_features(
            y, alpha_spe, self.frft.fast_frft_1d, self.frft.inv_fast_frft_1d,
            self.frft_spe_conv1x1, dim=1,
        )

        scale_spa  = torch.exp(self.scale_spa_raw)
        scale_spaF = torch.exp(self.scale_spaF_raw)
        scale_speF = torch.exp(self.scale_speF_raw)
        scale_spa  = scale_spa.clamp(0.1, 10)
        scale_spaF = scale_spaF.clamp(0.1, 10)
        scale_speF = scale_speF.clamp(0.1, 10)

        fused = torch.cat([fea_time * scale_spa, y_spa * scale_spaF, y_spe * scale_speF], dim=1)
        fused = self.fuse_gn(self.fuse_conv(fused))

        out = self.relu(residual + fused)


        return out

class FSSE(nn.Module):

    def __init__(self, block_units, width_factor, in_channels=60, device="cpu"):
        super().__init__()
        width = int(64 * width_factor)
        self.width = width

        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(in_channels, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),

        ]))

        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', MFEB(cin=width, cout=width*4, cmid=width, device=device))] +
                [(f'unit{i:d}', MFEB(cin=width*4, cout=width*4, cmid=width, device=device)) for i in range(2, block_units[0] + 1)],
                ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', MFEB(cin=width*4, cout=width*8, cmid=width*2, stride=2, device=device))] +
                [(f'unit{i:d}', MFEB(cin=width*8, cout=width*8, cmid=width*2, device=device)) for i in range(2, block_units[1] + 1)],
                ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', MFEB(cin=width*8, cout=width*16, cmid=width*4, stride=2, device=device))] +
                [(f'unit{i:d}', MFEB(cin=width*16, cout=width*16, cmid=width*4, device=device)) for i in range(2, block_units[2] + 1)],
                ))),
        ]))


    def forward(self, x):
        features = []
        b, c, in_size, _ = x.size()
        x = self.root(x)
        features.append(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)
        for i in range(len(self.body)-1):
            x = self.body[i](x)
            right_size = int(in_size / 4 / (i+1))
            if x.size()[2] != right_size:
                pad = right_size - x.size()[2]
                assert pad < 3 and pad > 0, "x {} should {}".format(x.size(), right_size)
                feat = torch.zeros((b, x.size()[1], right_size, right_size), device=x.device)
                feat[:, :, 0:x.size()[2], 0:x.size()[3]] = x[:]
            else:
                feat = x
            features.append(feat)
        x = self.body[-1](x)
        return x, features[::-1]
