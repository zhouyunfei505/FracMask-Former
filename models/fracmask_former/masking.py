import math

import torch

def scrsm(B, H, W, device, ratio=0.6):


    y = torch.arange(H, device=device) - H // 2
    x = torch.arange(W, device=device) - W // 2
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")


    theta = torch.atan2(grid_y, grid_x)


    theta0 = (torch.rand(1, device=device) * 2 * math.pi) - math.pi
    theta = theta - theta0
    theta = (theta + math.pi) % (2 * math.pi) - math.pi


    half_width = ratio * math.pi / 8


    theta_fold = (theta + math.pi / 8) % (math.pi / 4) - math.pi / 8


    in_sector = torch.abs(theta_fold) < half_width


    mask_binary = ~in_sector


    mask = mask_binary.float().unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
    return mask
