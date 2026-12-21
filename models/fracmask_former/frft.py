import math

import numpy as np
import torch

class FrFT:
    def __init__(self, device="cpu"):
        self.device = device

    def dfrtmtrx(self, N, a):

        app_ord = 2
        Evec = self.dis_s(N, app_ord).to(self.device)
        Evec = Evec.to(dtype=torch.complex64)
        even = 1 - (N % 2)
        l = torch.tensor(list(range(0, N - 1)) + [N - 1 + even]).to(self.device)
        f = torch.diag(torch.exp(-1j * math.pi / 2 * a * l))
        F = N ** (1 / 2) * torch.einsum("ij,jk,ni->nk", f, Evec.T, Evec)
        return F

    def dis_s(self, N, app_ord):
        app_ord = int(app_ord / 2)
        s = torch.cat((torch.tensor([0, 1]), torch.zeros(N - 1 - 2 * app_ord), torch.tensor([1])))
        S = self.cconvm(N, s) + torch.diag((torch.fft.fft(s)).real)

        p = N
        r = math.floor(N / 2)
        P = torch.zeros((p, p))
        P[0, 0] = 1
        even = 1 - (p % 2)

        for i in range(1, r - even + 1):
            P[i, i] = 1 / (2 ** (1 / 2))
            P[i, p - i] = 1 / (2 ** (1 / 2))

        if even:
            P[r, r] = 1

        for i in range(r + 1, p):
            P[i, i] = -1 / (2 ** (1 / 2))
            P[i, p - i] = 1 / (2 ** (1 / 2))

        CS = torch.einsum("ij,jk,ni->nk", S, P.T, P)
        C2 = CS[0:math.floor(N / 2 + 1), 0:math.floor(N / 2 + 1)]
        S2 = CS[math.floor(N / 2 + 1):N, math.floor(N / 2 + 1):N]
        ec, vc = torch.linalg.eig(C2)
        es, vs = torch.linalg.eig(S2)
        ec = ec.real
        vc = vc.real
        es = es.real
        vs = vs.real
        qvc = torch.vstack((vc, torch.zeros([math.ceil(N / 2 - 1), math.floor(N / 2 + 1)])))
        SC2 = P @ qvc
        qvs = torch.vstack((torch.zeros([math.floor(N / 2 + 1), math.ceil(N / 2 - 1)]), vs))
        SS2 = P @ qvs
        idx = torch.argsort(-ec)
        SC2 = SC2[:, idx]
        idx = torch.argsort(-es)
        SS2 = SS2[:, idx]

        if N % 2 == 0:
            S2C2 = torch.zeros([N, N + 1])
            SS2 = torch.hstack([SS2, torch.zeros((SS2.shape[0], 1))])
            S2C2[:, range(0, N + 1, 2)] = SC2
            S2C2[:, range(1, N, 2)] = SS2
            S2C2 = S2C2[:, torch.arange(S2C2.size(1)) != N - 1]
        else:
            S2C2 = torch.zeros([N, N])
            S2C2[:, range(0, N + 1, 2)] = SC2
            S2C2[:, range(1, N, 2)] = SS2

        return S2C2

    def cconvm(self, N, s):
        M = torch.zeros((N, N))
        dum = s
        for i in range(N):
            M[:, i] = dum
            dum = torch.roll(dum, 1)
        return M

    def FRFT2D(self, matrix, order):
        N, C, H, W = matrix.shape
        h_test = self.dfrtmtrx(H, order).to(self.device)
        w_test = self.dfrtmtrx(W, order).to(self.device)
        h_test = torch.repeat_interleave(h_test.unsqueeze(dim=0), repeats=C, dim=0)
        h_test = torch.repeat_interleave(h_test.unsqueeze(dim=0), repeats=N, dim=0)
        w_test = torch.repeat_interleave(w_test.unsqueeze(dim=0), repeats=C, dim=0)
        w_test = torch.repeat_interleave(w_test.unsqueeze(dim=0), repeats=N, dim=0)

        matrix = torch.fft.fftshift(matrix, dim=(2, 3)).to(dtype=torch.complex64)

        out = torch.matmul(h_test, matrix)
        out = torch.matmul(out, w_test)

        out = torch.fft.fftshift(out, dim=(2, 3))
        out = out/math.sqrt(H*W)


        return out

    def IFRFT2D(self, matrix, order):
        N, C, H, W = matrix.shape
        h_test = self.dfrtmtrx(H, -order).to(self.device)
        w_test = self.dfrtmtrx(W, -order).to(self.device)
        h_test = torch.repeat_interleave(h_test.unsqueeze(dim=0), repeats=C, dim=0)
        h_test = torch.repeat_interleave(h_test.unsqueeze(dim=0), repeats=N, dim=0)
        w_test = torch.repeat_interleave(w_test.unsqueeze(dim=0), repeats=C, dim=0)
        w_test = torch.repeat_interleave(w_test.unsqueeze(dim=0), repeats=N, dim=0)

        matrix = torch.fft.fftshift(matrix, dim=(2, 3)).to(dtype=torch.complex64)

        out = torch.matmul(h_test, matrix)
        out = torch.matmul(out, w_test)

        out = torch.fft.fftshift(out, dim=(2, 3))
        out = out/math.sqrt(H*W)


        return out

    def fast_frft_1d(self, x, alpha, dim=-1):
        alpha = alpha % 2


        phi = alpha * (np.pi / 2)
        if abs(phi.item() % (2 * np.pi)) < 1e-8:
            return x

        n = x.shape[dim]
        scale = torch.sqrt(torch.tensor(n, dtype=torch.float32, device=x.device))
        t = (torch.arange(n, dtype=torch.float32, device=x.device) - n // 2) / scale
        t = t.view(*([1] * dim), -1, *([1] * (x.dim() - dim - 1)))


        tan_phi = torch.tan(phi)
        if abs(tan_phi.item()) > 1e-8:
            cot_phi = torch.clamp(1 / tan_phi, min=-1e4, max=1e4)
        else:
            cot_phi = torch.tensor(1e4, device=x.device)

        chirp_pre = torch.exp(-1j * np.pi * t ** 2 * cot_phi)
        x_pre = x * chirp_pre
        x_fft = torch.fft.fft(x_pre, dim=dim)
        chirp_post = torch.exp(-1j * np.pi * t ** 2 * cot_phi)
        x_frft = x_fft * chirp_post
        coeff = torch.sqrt((1 - 1j * cot_phi) / (2 * np.pi))
        x_frft = x_frft * coeff * scale


        return x_frft.to(torch.complex64)

    def inv_fast_frft_1d(self, x, alpha, dim=-1):
        return self.fast_frft_1d(x, -alpha, dim=dim)


def attention_frft(x, alpha, dim=-1):

    alpha = torch.remainder(alpha, 1.0)
    phi = alpha * (np.pi / 2)


    n = x.shape[dim]

    phi_mod = torch.remainder(phi, 2 * np.pi)
    mask_identity = torch.abs(phi_mod) < 1e-8


    scale = torch.sqrt(torch.tensor(float(n), dtype=torch.float32, device=x.device))
    t = (torch.arange(n, dtype=torch.float32, device=x.device) - n // 2) / scale

    shape = [1] * x.dim()

    if dim < 0:
        dim_idx = x.dim() + dim
    else:
        dim_idx = dim
    shape[dim_idx] = n
    t = t.view(*shape)


    tan_phi = torch.tan(phi)

    small = 1e-8
    cot_phi = torch.where(torch.abs(tan_phi) > small, 1.0 / tan_phi, torch.full_like(tan_phi, 1e4))


    x_c = x.to(torch.complex64)


    chirp_arg = -1j * np.pi * (t ** 2) * cot_phi
    chirp_pre = torch.exp(chirp_arg)
    x_pre = x_c * chirp_pre


    x_fft = torch.fft.fft(x_pre, dim=dim)

    chirp_post = chirp_pre
    coeff = torch.sqrt((1 - 1j * cot_phi) / (2 * np.pi))


    x_frft = x_fft * chirp_post * coeff * scale


    power = torch.sum(torch.abs(x_frft) ** 2, dim=dim, keepdim=True)
    x_frft = x_frft / (torch.sqrt(power) + 1e-6)


    if mask_identity.any():

        expand_shape = list(x_frft.shape)
        mask_expanded = mask_identity.expand(*([1 if i==0 else expand_shape[i] for i in range(len(expand_shape))]))

        x_frft = torch.where(mask_expanded, x_c, x_frft)

    return x_frft.to(torch.complex64)

