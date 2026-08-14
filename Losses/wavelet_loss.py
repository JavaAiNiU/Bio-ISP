import os
import wave
import torch
import torch.nn as nn
import numpy as np


def dwt_init(x):
    """Split an image tensor into LL, HL, LH, and HH wavelet bands."""

    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2

    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]

    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]

    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4

    return x_LL, x_HL, x_LH, x_HH
def iwt_init(x):
    """Reconstruct an image tensor from four discrete wavelet bands."""
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    out_batch, out_channel, out_height, out_width = in_batch, int(
        in_channel / (r**2)), r * in_height, r * in_width
    x1 = x[:, 0:out_channel, :, :] / 2
    x2 = x[:, out_channel:out_channel * 2, :, :] / 2
    x3 = x[:, out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:, out_channel * 3:out_channel * 4, :, :] / 2
    h = torch.zeros([out_batch, out_channel, out_height, out_width]).float().to(x.device)

    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4

    return h

class DWT(nn.Module):
    """PyTorch module for the discrete wavelet transform."""
    def __init__(self):
        super(DWT, self).__init__()

        self.requires_grad = False

    def forward(self, x):

        return dwt_init(x)

class IWT(nn.Module):
    """PyTorch module for the inverse discrete wavelet transform."""
    def __init__(self):
        super(IWT, self).__init__()

        self.requires_grad = False

    def forward(self, x):

        return iwt_init(x)
    

def euclidean_distance(x1, x2):
    
    criterion = torch.nn.L1Loss()

    return criterion(x1,x2)
    

def compute_wavelet_difference(output,truth):
    dwt = DWT()

    out_LL,out_LH,out_HL,out_HH = dwt(output)
    ground_LL,ground_LH,ground_HL,ground_HH = dwt(truth)

    ll_diff = euclidean_distance(out_LL, ground_LL)
    lh_diff = euclidean_distance(out_LH, ground_LH)
    hl_diff = euclidean_distance(out_HL, ground_HL)
    hh_diff = euclidean_distance(out_HH, ground_HH)
    total = ll_diff + lh_diff + hl_diff + hh_diff
    return total

class CombinedLoss(nn.Module):
    def __init__(self):
        super(CombinedLoss, self).__init__()
        self.criterion = torch.nn.L1Loss()
        self.dwt = DWT()
    def forward(self, output, truth):

        out_LL,out_LH,out_HL,out_HH = self.dwt(output)
        ground_LL,ground_LH,ground_HL,ground_HH = self.dwt(truth)


        ll_diff = self.criterion(out_LL, ground_LL)
        lh_diff = self.criterion(out_LH, ground_LH)
        hl_diff = self.criterion(out_HL, ground_HL)
        hh_diff = self.criterion(out_HH, ground_HH)
        loss = ll_diff + lh_diff + hl_diff + hh_diff

        return loss

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = '2'
    dwt = DWT()
    iwt = IWT()
    truth = np.ones((1,4,512,512),dtype=np.float32)
    truth = torch.tensor(truth, dtype=torch.float32, device='cuda')
    output = np.ones((1,4,512,512),dtype=np.float32)
    output = torch.tensor(output, dtype=torch.float32, device='cuda')


    wave_loss = compute_wavelet_difference(output,truth)
    print(wave_loss.item())
    
