import torch
import torch.nn as nn 
import torch.nn.functional as F
from timm.layers import to_2tuple, trunc_normal_
import math


class LeakyReLU(nn.Module):
    def __init__(self):
        super(LeakyReLU, self).__init__()
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
    def forward(self, x):
        return self.lrelu(x)
    
class MuitlConv(nn.Module):
    """Preserve feature dimensions with convolution and LeakyReLU."""
    def __init__(self, kernel_size, in_channels):
        super(MuitlConv, self).__init__()

        padding = kernel_size // 2

        self.stack = nn.Sequential( nn.Conv2d(in_channels, in_channels, kernel_size, 1, padding), LeakyReLU(),
                                    nn.Conv2d(in_channels, in_channels, kernel_size, 1, padding), LeakyReLU())

    def forward(self, x):
        """Apply convolution and LeakyReLU without changing tensor shape."""
        x = self.stack(x)

        return x
    

class CAM(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CAM, self).__init__()
        self.F_squeeze_avg = nn.AdaptiveAvgPool2d(1)
        self.F_squeeze_max = nn.AdaptiveMaxPool2d(1)

        self.F_excitation = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
        )
    def forward(self, input):
        B,  C,  H,  W = input.size()
        y_avg = self.F_squeeze_avg( input ).view( B, C )
        y_max = self.F_squeeze_max( input ).view( B, C )

        y_merge = self.F_excitation( y_avg ).view( B, C, 1, 1) + self.F_excitation( y_max ).view( B, C, 1, 1)
        output = F.sigmoid(y_merge) * input
        return output
    

class MultiKernelDiff(nn.Module):
    def __init__(self, in_channels):
        super(MultiKernelDiff, self).__init__()

        self.conv3_1 = MuitlConv(kernel_size=3, in_channels=in_channels)
        self.conv3_2 = MuitlConv(kernel_size=3, in_channels=in_channels)

        self.conv5_1 = MuitlConv(kernel_size=5, in_channels=in_channels)
        self.conv5_2 = MuitlConv(kernel_size=5, in_channels=in_channels)

        self.conv7_1 = MuitlConv(kernel_size=7, in_channels=in_channels)
        self.conv7_2 = MuitlConv(kernel_size=7, in_channels=in_channels)

        self.conv9_1 = MuitlConv(kernel_size=9, in_channels=in_channels)
        self.conv9_2 = MuitlConv(kernel_size=9, in_channels=in_channels)

        self.conv11_1 = MuitlConv(kernel_size=11, in_channels=in_channels)
        self.conv11_2 = MuitlConv(kernel_size=11, in_channels=in_channels)

        self.Lcam = CAM(channel=in_channels*3)
        self.Scam = CAM(channel=in_channels*3)

    def forward(self, x, y):


        Soutx3 = self.conv3_1(x)
        Souty3 = self.conv3_2(y)

        Soutx5 = self.conv5_1(x)
        Souty5 = self.conv5_2(y)

        Soutx7 = self.conv7_1(x)
        Souty7 = self.conv7_2(y)

        Sdiff1 = Soutx3 - Souty3 
        Sdiff2 = Soutx5 - Souty5 
        Sdiff3 = Soutx7 - Souty7  

        Sresult = torch.cat([Sdiff1, Sdiff2, Sdiff3], dim=1)
        Sresult = self.Scam(Sresult)


        Loutx7 = self.conv7_1(x)
        Louty7 = self.conv7_2(y)

        Loutx9 = self.conv9_1(x)
        Louty9 = self.conv9_2(y)

        Loutx11 = self.conv11_1(x)
        Louty11 = self.conv11_2(y)

        Ldiff1 = Loutx7 - Louty7 
        Ldiff2 = Loutx9 - Louty9 
        Ldiff3 = Loutx11 - Louty11  

        Lresult = torch.cat([Ldiff1, Ldiff2, Ldiff3], dim=1)
        Lresult = self.Lcam(Lresult)
        
        SO = torch.cat([Sresult, Lresult], dim=1)
        DO = Sresult - Lresult
        
        return SO,DO


class Spatial_Attention(nn.Module):
    def __init__(self):
        super(Spatial_Attention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return x * self.sigmoid(x)
    

class UNetConvBlock(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(UNetConvBlock, self).__init__()
        self.UNetConvBlock = torch.nn.Sequential(
            nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=3, padding=1),
            LeakyReLU(),
            nn.Conv2d(in_channels=out_channel, out_channels=out_channel, kernel_size=3, padding=1),
            LeakyReLU()
        )
    def forward(self, x):
        return self.UNetConvBlock(x)

class Low_Encoder(nn.Module):
    def __init__(self,in_channels) -> None:
        super().__init__()
        # The input contains four packed Bayer channels: R, G1, G2, and B.
        self.conv1 = UNetConvBlock(in_channels, 64)
        self.conv2 = UNetConvBlock(64, 128)
        self.conv3 = UNetConvBlock(128, 256)

        
    def forward(self,x):
        L1 = self.conv1(x)  

        pool1 = F.max_pool2d(L1,kernel_size=2)  

        
        L2 = self.conv2(pool1)  

        pool2 = F.max_pool2d(L2,kernel_size=2)  

        
        L3 = self.conv3(pool2)  

        L4 = F.max_pool2d(L3,kernel_size=2)  

        
        return L1,L2,L3,L4


class UNet(nn.Module):
    def __init__(self, in_channels=96):
        super(UNet, self).__init__()
        self.in_channels = in_channels

        self.low_Encoder = Low_Encoder(in_channels)
        

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),
        )
        self.conv_up1 = UNetConvBlock(512, 256)
        

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),
        )
        self.conv_up2 = UNetConvBlock(256, 128)
        

        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),
        )
        self.conv_up3 = UNetConvBlock(128, 128)
        

        self.convlast1 = self._build_convlast1(
            start_channel=128,
            target_channel=in_channels
        )

    def _build_convlast1(self, start_channel, target_channel):
        """Build the progressive channel-reduction block."""
        layers = []
        current_ch = start_channel


        while current_ch > target_channel:

            next_ch = current_ch // 2 if (current_ch // 2) >= target_channel else target_channel
            

            layers.extend([

                nn.Conv2d(current_ch, current_ch, kernel_size=3, stride=1, padding=1),
                LeakyReLU(),

                nn.Conv2d(current_ch, next_ch, kernel_size=1, stride=1, padding=0),
                LeakyReLU()
            ])
            
            current_ch = next_ch


        return nn.Sequential(*layers)

    def forward(self, x):
        """Encode, fuse three upsampled stages, and reduce channels."""

        L1, L2, L3, L4 = self.low_Encoder(x)


        x = self.up1(L4)
        x = torch.cat([x, L3], dim=1)
        x = self.conv_up1(x)


        x = self.up2(x)
        x = torch.cat([x, L2], dim=1)
        x = self.conv_up2(x)


        x = self.up3(x)
        x = torch.cat([x, L1], dim=1)
        x = self.conv_up3(x)


        return self.convlast1(x)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=1, in_chans=3, embed_dim=48):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size


        mid_dim = (in_chans + embed_dim) // 2 
        self.proj = nn.Sequential(

            nn.Conv2d(
                in_channels=in_chans, 
                out_channels=mid_dim, 
                kernel_size=patch_size, 
                stride=stride,
                padding=(patch_size[0] // 2, patch_size[1] // 2)
            ),
            LeakyReLU(),

            nn.Conv2d(
                in_channels=mid_dim, 
                out_channels=embed_dim, 
                kernel_size=patch_size, 
                stride=stride,
                padding=(patch_size[0] // 2, patch_size[1] // 2)
            )
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m): 
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        if self.patch_size[0] == 7:
            x = self.proj(x)
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
        else:

            x = self.proj(x)
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
        return x  
    
class Cross_Attention(nn.Module):
    def __init__(self, key_channels, value_channels, head_count=1):
        super().__init__()
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels
        self.reprojection = nn.Conv2d(value_channels, 2 * value_channels, 1)
        self.norm = nn.LayerNorm(2 * value_channels)

        self.attn1 = torch.nn.Parameter(torch.tensor([0.25]), requires_grad=True)
        self.attn2 = torch.nn.Parameter(torch.tensor([0.25]), requires_grad=True)
        self.attn3 = torch.nn.Parameter(torch.tensor([0.25]), requires_grad=True)
        self.attn4 = torch.nn.Parameter(torch.tensor([0.25]), requires_grad=True)


    # x2 is the higher-level representation used to form keys and queries.

    def forward(self, x1, x2, H, W):
        B, N, D = x1.size()

        keys = x2.transpose(1, 2)
        queries = x2.transpose(1, 2)
        values = x1.transpose(1, 2)
        
        head_key_channels = self.key_channels // self.head_count
        head_value_channels = self.value_channels // self.head_count

        attended_values = []
        for i in range(self.head_count):
            
            key = F.softmax(keys[:, i * head_key_channels : (i + 1) * head_key_channels, :], dim=2)
            query = F.softmax(queries[:, i * head_key_channels : (i + 1) * head_key_channels, :], dim=1)
            value = values[:, i * head_value_channels : (i + 1) * head_value_channels, :]

            context = key @ value.transpose(1, 2)


            mask1 = torch.zeros(B, D, D, device=x1.device, requires_grad=False)
            mask2 = torch.zeros(B, D, D, device=x1.device, requires_grad=False)
            mask3 = torch.zeros(B, D, D, device=x1.device, requires_grad=False)
            mask4 = torch.zeros(B, D, D, device=x1.device, requires_grad=False)

            index = torch.topk(context, k=int(D * 1 / 2), dim=-1, largest=True)[1]
            mask1.scatter_(-1, index, 1.)
            attn1 = torch.where(mask1 > 0, context, torch.full_like(context, float('-inf')))

            index = torch.topk(context, k=int(D * 2 / 3), dim=-1, largest=True)[1]
            mask2.scatter_(-1, index, 1.)
            attn2 = torch.where(mask2 > 0, context, torch.full_like(context, float('-inf')))

            index = torch.topk(context, k=int(D * 3 / 4), dim=-1, largest=True)[1]
            mask3.scatter_(-1, index, 1.)
            attn3 = torch.where(mask3 > 0, context, torch.full_like(context, float('-inf')))

            index = torch.topk(context, k=int(D * 4 / 5), dim=-1, largest=True)[1]
            mask4.scatter_(-1, index, 1.)
            attn4 = torch.where(mask4 > 0, context, torch.full_like(context, float('-inf')))


            attn1 = attn1.softmax(dim=-1)
            attn2 = attn2.softmax(dim=-1)
            attn3 = attn3.softmax(dim=-1)
            attn4 = attn4.softmax(dim=-1)

            out1 = (attn1 @ query)

            out2 = (attn2 @ query)
            out3 = (attn3 @ query)
            out4 = (attn4 @ query)


            attended_value = out1 * self.attn1 + out2 * self.attn2 + out3 * self.attn3 + out4 * self.attn4
            attended_values.append(attended_value)

        aggregated_values = torch.cat(attended_values, dim=1).reshape(B, D, H, W)

        reprojected_value = self.reprojection(aggregated_values).reshape(B, 2 * D, N).permute(0, 2, 1)

        reprojected_value = self.norm(reprojected_value)


        return reprojected_value
        
class CrossAttentionBlock(nn.Module):
    """
    Input ->    x1:[B, N, D] - N = H*W
                x2:[B, N, D]
    Output -> y:[B, N, D]
    D is half the size of the concatenated input (x1 from a lower level and x2 from the skip connection)
    """
    def __init__(self, in_dim, key_dim, value_dim,head_count=1):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = Cross_Attention(key_dim, value_dim, head_count=head_count)


    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B,H,W,C = x1.shape
        x1 = x1.reshape(B, H*W, C)
        x2 = x2.reshape(B, H*W, C)
        norm_1 = self.norm1(x1)
        norm_2 = self.norm1(x2)
        
        attn = self.attn(norm_1, norm_2, H, W)


        attn = attn.view(B, H, W, 2 * C).permute(0, 3, 1, 2)

        return attn


class PsotConvBlock(nn.Module):
    def __init__(self, in_channel,out_channel):

        super(PsotConvBlock, self).__init__()
        

        mid_channel = max(in_channel // 2, 32)
        

        self.conv_block = torch.nn.Sequential(

            nn.Conv2d(in_channels=in_channel, out_channels=in_channel, kernel_size=3, padding=1),
            LeakyReLU(),
            nn.Conv2d(in_channels=in_channel, out_channels=mid_channel, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),  

            nn.Conv2d(in_channels=mid_channel, out_channels=mid_channel, kernel_size=3, padding=1),
            LeakyReLU(),
            nn.Conv2d(in_channels=mid_channel, out_channels=out_channel, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),  

            nn.Conv2d(in_channels=out_channel, out_channels=out_channel, kernel_size=3, padding=1),
            LeakyReLU(),  
        )
    
    def forward(self, x):

        return self.conv_block(x)
    

class PsotConvBlock2(nn.Module):
    def __init__(self, in_channel,out_channel):

        super(PsotConvBlock2, self).__init__()


        self.conv_block = torch.nn.Sequential(

            nn.Conv2d(in_channels=in_channel, out_channels=in_channel, kernel_size=3, padding=1),
            LeakyReLU(),
            nn.Conv2d(in_channels=in_channel, out_channels=128, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),  

            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            LeakyReLU(),
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),  

            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            LeakyReLU(),  
            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),  

            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            LeakyReLU(),  
            nn.Conv2d(in_channels=32, out_channels=out_channel, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),  
        )
    
    def forward(self, x):

        return self.conv_block(x)
    
class PostModule(nn.Module):
    def __init__(self):

        super(PostModule, self).__init__()

        self.SO = PsotConvBlock(96,96)
        self.Color = PsotConvBlock2(192,16)

        self.patch_embed_C = OverlapPatchEmbed(patch_size=3, stride=1, in_chans=16, embed_dim=64)
        self.patch_embed_IF = OverlapPatchEmbed(patch_size=3, stride=1, in_chans=16, embed_dim=64)

        self.fuse = CrossAttentionBlock(64,64,64)

        self.conv_residual = nn.Sequential(nn.Conv2d(128, 64, 1), LeakyReLU(),
                                          nn.Conv2d(64, 32, 1), LeakyReLU(),
                                          nn.Conv2d(32, 16, 1), LeakyReLU(),
        )

        self.g_conv_post = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            LeakyReLU(),
            nn.Conv2d(16, 12, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),
            )
        
        self.up = nn.PixelShuffle(2)

        self.finish_second = UNetConvBlock(3,3) 
        
    def forward(self,QK,SO,DO,IF):


        SO = self.SO(QK*SO)

        color = self.Color(torch.cat([SO, DO], dim=1))

        Color_e = self.patch_embed_C(color)
        IF = self.patch_embed_IF(IF)

        IF = self.fuse(IF,Color_e)


        IF = self.conv_residual(IF)
        color = color+IF


        color = self.g_conv_post(color)

        color = self.up(color)

        color = self.finish_second(color)

        return color


class  initModule(nn.Module):
    def __init__(self):
        super(initModule, self).__init__()

        self.second_stagebefore = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3,padding=1),
            LeakyReLU(),
            nn.Conv2d(16, 32, kernel_size=3,padding=1),
            LeakyReLU(),
            nn.Conv2d(32, 64, kernel_size=3,padding=1),
            LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0),
            LeakyReLU()
        )

        self.Convg = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            LeakyReLU(),
            nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),
            nn.Conv2d(16, 16, kernel_size=1, stride=1, padding=0),
            LeakyReLU()
        )

        self.MSO_RG = MultiKernelDiff(16)
        self.MSO_YB = MultiKernelDiff(16)

        self.Convg2 = nn.Sequential(
            nn.Conv2d(192, 128 , kernel_size=1, stride=1, padding=0),
            LeakyReLU(),
            nn.Conv2d(128, 96, kernel_size=1, stride=1, padding=0),
            LeakyReLU(),
            nn.Conv2d(96, 96, kernel_size=1, stride=1, padding=0),
            LeakyReLU()
        )

        self.w_r = nn.Parameter(torch.tensor(0.299, dtype=torch.float32))
        self.w_g = nn.Parameter(torch.tensor(0.587, dtype=torch.float32))
        self.w_b = nn.Parameter(torch.tensor(0.114, dtype=torch.float32))

    def split_feature_map(self,feature_map, num_groups=4):
        input_channels = feature_map.size(1)
        group_size = input_channels // num_groups
        groups = []
        for i in range(num_groups):
            start_channel = i * group_size
            end_channel = (i + 1) * group_size
            group = feature_map[:, start_channel:end_channel, :, :].contiguous()
            groups.append(group)
        LL = groups[0]
        LH = groups[1]
        HL = groups[2]
        HH = groups[3]
        return LL,LH,HL,HH
    
    def forward(self,x_raw):

        x = self.second_stagebefore(x_raw)
        r,G1,G2,b = self.split_feature_map(x)
        g = torch.cat([G1,G2],dim=1)
        g = self.Convg(g)

        SO_RG,DO_RG = self.MSO_RG(r,g)
        SO_YB,DO_YB = self.MSO_YB(b,(r+g)/2)

        W = self.w_r * r + self.w_g * g + self.w_b * b

        return self.Convg2(torch.cat([SO_RG,SO_YB],dim=1)),torch.cat([DO_RG,DO_YB],dim=1),W


class FkCalculator(nn.Module):
    """Compute the closed-form update for the feedback feature ``F_k``.

    ``S`` and ``D_prev`` have shape ``(B, C, H, W)``. ``Q_prev`` has one
    channel and is expanded to match ``C``. ``eps`` prevents division by zero.
    """
    def __init__(self, lambda_: float = 0.1, eps: float = 1e-8):
        super().__init__()
        self.lambda_ = nn.Parameter(
            torch.tensor(lambda_, dtype=torch.float32), 
            requires_grad=True
        )
        self.eps = eps

    def forward(
        self, 
        k: int,
        S: torch.Tensor,
        D_prev: torch.Tensor,
        Q_prev: torch.Tensor
    ) -> torch.Tensor:
        """Return ``F_k`` with the same shape as ``S``."""


        if S.dim() != 4 or D_prev.dim() != 4:
            raise ValueError(f"S和D_prev必须是4维张量 (B,C,H,W)！当前S维度：{S.dim()}, D_prev维度：{D_prev.dim()}")
        if S.shape != D_prev.shape:
            raise ValueError(
                f"S和D_prev维度必须完全一致！\n"
                f"S shape: {S.shape}, D_prev shape: {D_prev.shape}"
            )
        

        if Q_prev.dim() != 4:
            raise ValueError(f"Q_prev必须是4维张量 (B,1,H,W)！当前Q_prev维度：{Q_prev.dim()}")
        if Q_prev.shape[1] != 1:
            raise ValueError(f"Q_prev通道数必须为1！当前Q_prev通道数：{Q_prev.shape[1]}")
        if Q_prev.shape[0] != S.shape[0] or Q_prev.shape[2:] != S.shape[2:]:
            raise ValueError(
                f"Q_prev的B/H/W必须与S一致！\n"
                f"Q_prev shape: {Q_prev.shape}, S shape: {S.shape}（需满足Q_prev[0] = S[0] 且 Q_prev[2:] = S[2:]）"
            )


        C = S.shape[1]

        q_expanded = Q_prev.repeat(1, C, 1, 1)


        if k == 0:

            return torch.ones_like(S, device=S.device, dtype=S.dtype)
        else:


            numerator = 2 * (S * D_prev) + self.lambda_ * q_expanded

            ones_tensor = torch.ones_like(S, device=S.device, dtype=S.dtype)
            denominator = 2 * (S * S) + self.lambda_ * ones_tensor + self.eps

            return numerator / denominator

class DkCalculator(nn.Module):
    r"""Compute the closed-form update for ``D_k`` when ``k > 0``.

    ``gamma_init`` initializes the learnable :math:`\gamma` parameter, and
    ``eps`` prevents numerical instability when the denominator is small.
    """
    def __init__(self, gamma_init: float = 0.1, eps: float = 1e-8):
        super().__init__()

        self.gamma = nn.Parameter(
            torch.tensor(gamma_init, dtype=torch.float32),
            requires_grad=True
        )
        self.eps = eps

    def forward(
        self,
        k: int,
        S: torch.Tensor,
        Fk: torch.Tensor,
        P_prev: torch.Tensor
    ) -> torch.Tensor:
        """Return ``D_k`` with the same shape as ``S``.

        Raises:
            ValueError: If ``k <= 0`` or the input tensor shapes do not match.
        """

        if k <= 0:
            raise ValueError(f"公式仅定义k>0的情况，当前传入k={k}（请调整迭代步骤）")
        

        tensor_list = [S, Fk, P_prev]
        if not all(tensor.shape == tensor_list[0].shape for tensor in tensor_list):
            raise ValueError(
                f"S、Fk、P_prev 维度必须一致！\n"
                f"S shape: {S.shape}, Fk shape: {Fk.shape}, P_prev shape: {P_prev.shape}"
            )
        

        numerator = 2 * (S * Fk) + self.gamma * P_prev

        denominator = 2 + self.gamma + self.eps
        

        return numerator / denominator       

class DUM(nn.Module):
    def __init__(self):
        super(DUM, self).__init__()
        self.FF = FkCalculator()
        self.FD = DkCalculator()
        self.FQ = Spatial_Attention()
        self.FP = UNet(96)


    def forward(self, SO, DO):
        [P_loss, Q_loss] = [0., 0.]

        Q = torch.ones(
            size=(SO.shape[0], 1, SO.shape[2], SO.shape[3]),
            device=SO.device,
            dtype=SO.dtype
        )
        D_prev = DO
        w_q = self.FF.lambda_
        w_p = self.FD.gamma


        for i in range(3):
            k = i + 1

            F = self.FF(k=k, S=SO, D_prev=D_prev, Q_prev=Q)

            Q = self.FQ(F)

            P = self.FP(D_prev)

            D = self.FD(k=k, S=SO, Fk=F, P_prev=P)
            

            D_prev = D


        return Q, D, 0, 0

class MGCC(nn.Module):
    def __init__(self):

        super(MGCC, self).__init__()

        self.init = initModule()
        self.dum = DUM()
        self.PostProcess = PostModule()

    def forward(self,x):
        SO,DO_0,IF = self.init(x)
        Qk,Dk,P_loss,Q_loss = self.dum(SO,DO_0)
        x = self.PostProcess(Qk,SO,Dk,IF)
        return x,P_loss,Q_loss

if __name__ == '__main__':
    import torch
    import time


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"正在使用设备: {device}")


    input_tensor = torch.ones((1, 4, 448, 448), dtype=torch.float32).to(device)
    

    model = MGCC().to(device)
    model.eval()


    print("开始模型预热 (10次前向传播)...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_tensor)

    if device.type == 'cuda':
        torch.cuda.synchronize()


    print("开始正式测速 (运行 100 次)...")
    times = []
    
    with torch.no_grad():
        for i in range(100):

            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            

            _ = model(input_tensor)
            

            if device.type == 'cuda':
                torch.cuda.synchronize()
                
            end_time = time.perf_counter()
            times.append(end_time - start_time)


    times.sort()
    min_time = times[0]
    max_time = times[-1]
    

    valid_times = times[1:-1]
    

    avg_time = sum(valid_times) / len(valid_times)


    print("="*50)
    print("【测速结果统计】")
    print(f"输入张量尺寸 : {input_tensor.shape}")
    print(f"有效统计次数 : {len(valid_times)} 次 (已剔除 1个最大值 和 1个最小值)")
    print("-" * 50)
    print(f"被剔除的最短时间 : {min_time * 1000:.2f} ms")
    print(f"被剔除的最长时间 : {max_time * 1000:.2f} ms")
    print(f"最终平均单次耗时 : {avg_time * 1000:.2f} ms  ({avg_time:.4f} s)")
    print(f"预估 FPS (帧率)  : {1 / avg_time:.2f} 帧/秒")
    print("="*50)
