# MODIFIED COPY of GrayVictoria/BWTreeNet GuiTest/model/BWTreeNet.py
# Changes vs upstream (original in third_party/gui_upstream/BWTreeNet.py):
#   - nn.BatchNorm2d -> nn.GroupNorm(8, C) throughout (all our checkpoints depend on this)
#   - nn.Softmax() -> nn.Softmax(dim=1)
#   - Luminance Enhancer (Epoch99.pth) built into forward(), frozen, before the 255 - x inversion
#   - n_channels = 1 (default, unchanged), 3 (RGB) or 4 (RGBI) for Paper 3; see BWTreeNet.__init__ and
#     inflate_input_weights()
# DO NOT load the released Swiss weights into this class: keys match but normalisation differs.
# See notes/swiss_baseline.md.
import torch
import torch.nn as nn
import sys
import os
import importlib.util
_le_spec = importlib.util.spec_from_file_location(
    "le_model",
    os.path.join(os.path.dirname(__file__), "../../LuminanceEnhancer/model.py"))
_le_module = importlib.util.module_from_spec(_le_spec)
_le_spec.loader.exec_module(_le_module)
enhance_net_nopool = _le_module.enhance_net_nopool
import torch.nn.functional as F
from torch.nn import Parameter, Softmax
import numpy as np
from thop import profile
from thop import clever_format


class ResDoubleConv(nn.Module):
    '''(conv => BN => ReLU) * 2'''

    def __init__(self, in_ch, out_ch, mid_channels=None):
        super(ResDoubleConv, self).__init__()

        if not mid_channels:
            mid_channels = out_ch
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.ReLU(),
            nn.Conv2d(mid_channels, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU()
        )
        self.channel_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU()
        )

    def forward(self, x):
        residual = x
        x = self.conv(x)
        if residual.shape[1] != x.shape[1]:
            residual = self.channel_conv(residual)
        x = x + residual
        return x


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ResDoubleConv(in_channels, out_channels,
                          mid_channels=out_channels//2)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Down_Att(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.avgpool = nn.AvgPool2d(2)
        self.maxpool = nn.MaxPool2d(2)

        self.singleconv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//2, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels//2),
            nn.ReLU()
        )
        self.doubleconv = ResDoubleConv(
            out_channels, out_channels, mid_channels=out_channels)

    def forward(self, x, x_ori):
        x_sharp = self.singleconv(x)
        x_att = (x_ori/255.0)
        x = x_sharp*x_att
        x = torch.cat([x, x_sharp], dim=1)
        x_skip = self.doubleconv(x)
        x = self.avgpool(x_skip)
        return x, x_skip


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = ResDoubleConv(
                in_channels, out_channels, in_channels // 2)

        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ResDoubleConv(
                in_channels, out_channels, in_channels//2)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class Up_Out(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.GroupNorm(8, out_channels),
                nn.ReLU()
            )

        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels+out_channels, out_channels,
                          3, padding=1, bias=False),
                nn.GroupNorm(8, out_channels),
                nn.ReLU()
            )

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # print(x1.shape)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=1)
        

    def forward(self, x):
        x = self.conv(x)
        x = self.softmax(x)
        return x


class SELayer(nn.Module):
    def __init__(self, channel, reduction=8):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):

        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SEBottleneck(nn.Module):
    def __init__(self, in_places, places, stride=1, downsampling=True, expansion=4):
        super(SEBottleneck, self).__init__()
        self.expansion = expansion
        self.downsampling = downsampling

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels=in_places, out_channels=places,
                      kernel_size=1, stride=1, bias=False),
            nn.GroupNorm(8, places),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=places, out_channels=places,
                      kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, places),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=places, out_channels=places *
                      self.expansion, kernel_size=1, stride=1, bias=False),
            nn.GroupNorm(8, places * self.expansion),
        )
        self.se = SELayer(places * self.expansion, 8)
        if self.downsampling:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels=in_places, out_channels=places * self.expansion, kernel_size=1, stride=stride,
                          bias=False),
                nn.GroupNorm(8, places * self.expansion)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        # print('se', x.shape)
        out = self.bottleneck(x)
        out = self.se(out)
        # print('out', out.shape)
        if self.downsampling:
            residual = self.downsample(x)
        out = out + residual
        out = self.relu(out)
        return out


class SharpConnect(nn.Module):
    # k1 = np.array([[0.0625, 0.125, 0.0625],
    #                [0.125,  0.25, 0.125],
    #                [0.0625, 0.125, 0.0625]])

    # # Sharpening Spatial Kernel, used in paper
    # k2 = np.array([[-1, -1, -1],
    #                [-1,  8, -1],
    #                [-1, -1, -1]])

    # k3 = np.array([[0, -1, 0],
    #                [-1,  5, -1],
    #                [0, -1, 0]])
    def __init__(self, in_ch_ori, in_ch, out_ch):
        super(SharpConnect, self).__init__()
        if in_ch == 128:
            Co, Ho, Wo = [1, 250, 250]
            Cf, Hf, Wf = [64, 250, 250]
        if in_ch == 64:
            Co, Ho, Wo = [1, 500, 500]
            Cf, Hf, Wf = [32, 500, 500]
        elif in_ch == 32:
            Co, Ho, Wo = [1, 1000, 1000]
            Cf, Hf, Wf = [32, 1000, 1000]

        KenForOri = [[[[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]]]]
        KenForOri = torch.FloatTensor(KenForOri).expand(
            in_ch_ori, in_ch_ori, 3, 3).clone()   # clone: an expanded tensor cannot be loaded into (state_dict) on CPU

        KenForFtr = [[[[0, -1, 0],
                       [-1,  4, -1],
                       [0, -1, 0]]]]
        KenForFtr = torch.FloatTensor(KenForFtr).expand(out_ch, in_ch, 3, 3).clone()

        self.SharpOri = nn.Conv2d(
            in_ch_ori, in_ch_ori, (3, 3), padding=1, bias=False)
        self.SharpOri.weight.data = KenForOri

        self.SharpFeature = nn.Conv2d(
            in_ch, out_ch, (3, 3), padding=1, bias=False)
        self.SharpFeature.weight.data = KenForFtr

        self.ConvOri = nn.Sequential(
            nn.Conv2d(in_ch_ori, out_ch//2, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch//2),
            nn.ReLU(),
            nn.Conv2d(out_ch//2, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU()
        )
        self.lyo = nn.LayerNorm([Co, Ho, Wo])
        self.lyf = nn.LayerNorm([Cf, Hf, Wf])
        self.bn = nn.GroupNorm(8, out_ch)
        self.relu = nn.ReLU()

    def forward(self, x_ori, x_ftr):
        N, C, H, W = x_ori.shape
        N, C, H, W = x_ftr.shape
        x_ori = self.SharpOri(x_ori)
        x_ori = self.lyo(x_ori)
        x_ori = self.ConvOri(x_ori)

        x_ftr = self.SharpFeature(x_ftr)
        x_ftr = self.lyf(x_ftr)
        x_ftr = self.relu(x_ftr)

        x = torch.cat([x_ftr, x_ori], dim=1)
        return x


FIRST_CONV = "down1.singleconv.0.weight"


def inflate_input_weights(state_dict, n_channels):
    """1-band BWTreeNet weights -> weights for an n_channels model (Paper 3 variants 3 and 4).

    Only the first conv (down1.singleconv.0, 1 -> 32 channels) has an input-band axis. Its 1-band kernel w becomes
    w/3 on each of R, G, B and 0 on NIR, so with R = G = B the multi-band model starts out identical to the 1-band
    (band-mean) model (see BWTreeNet.forward). Every other tensor is copied unchanged. Works for any 1-band start:
    a fresh v19-recipe initialisation, v12 or v19 weights. Returns a new dict; the input is not changed."""
    if n_channels not in (1, 3, 4):
        raise ValueError(f"n_channels must be 1, 3 or 4, got {n_channels}")
    sd = dict(state_dict)
    w = sd[FIRST_CONV]
    if w.shape[1] != 1:
        raise ValueError(f"{FIRST_CONV} has {w.shape[1]} input bands; need 1-band weights")
    if n_channels > 1:
        new = torch.zeros(w.shape[0], n_channels, *w.shape[2:], dtype=w.dtype, device=w.device)
        new[:, :3] = w / 3.0
        sd[FIRST_CONV] = new
    return sd


class BWTreeNet(nn.Module):
    def __init__(self, n_class, bilinear=False, n_channels=1):
        """n_channels: 1 (grey; production and Paper 3 variants 1, 2, 5), 3 (RGB) or 4 (RGBI).

        With n_channels > 1 only the first conv sees all bands (down1.singleconv: n_channels -> 32). Each band goes
        through the frozen Luminance Enhancer and the 255 - x inversion on its own. The single-band "original image"
        paths (attention x_ori / 255 in down1 and down2, the SharpConnect branches) are fed a guide band, the
        band-mean grey floor((R + G + B) / 3) of the input (= variant 1), enhanced and inverted the same way. NIR
        reaches the network only through the first conv. With n_channels = 1 the forward pass is the original one."""
        super(BWTreeNet, self).__init__()
        if n_channels not in (1, 3, 4):
            raise ValueError(f"n_channels must be 1, 3 or 4, got {n_channels}")
        self.n_channels = n_channels
        self.n_class = n_class
        self.bilinear = bilinear

        self.down1 = Down_Att(self.n_channels, 64)
        self.down2 = Down_Att(64, 128)
        factor = 2 if bilinear else 1
        self.down3 = Down(128, 256)
        self.down4 = Down(256, 512 // factor)
        self.down5 = Down(512, 1024//factor)

        self.up1 = Up(1024, 512//factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64 // factor, bilinear)
        self.up5 = Up_Out(64, 32, bilinear)

        self.avgpool2 = nn.AvgPool2d(2)
        self.avgpool3 = nn.AvgPool2d(2)

        self.maxpool2 = nn.MaxPool2d(2)
        self.maxpool3 = nn.MaxPool2d(2)

        self.sharp3 = SharpConnect(1, 128, 64)
        self.sharp4 = SharpConnect(1, 64, 32)
        self.sharp5 = SharpConnect(1, 64, 16)

        self.se1 = SEBottleneck(512, 512, downsampling=True, expansion=1)
        self.se2 = SEBottleneck(256, 256, downsampling=True, expansion=1)
        self.se3 = SEBottleneck(128, 128, downsampling=True, expansion=1)
        self.se4 = SEBottleneck(64, 64, downsampling=True, expansion=1)

        self.outc = OutConv(32, n_class)

        # Luminance Enhancer — pretrained, frozen
        self.le = enhance_net_nopool(scale_factor=1)
        le_weights = os.path.join(os.path.dirname(__file__),
                     '../../LuminanceEnhancer/weights/Epoch99.pth')
        if os.path.exists(le_weights):
            self.le.load_state_dict(torch.load(le_weights, map_location='cpu'))
            for param in self.le.parameters():
                param.requires_grad = False
            print("Luminance Enhancer loaded and frozen")
        else:
            print("WARNING: LE weights not found, running without LE")

    def _enhance_invert(self, x):
        """Luminance Enhancer on [0, 1] input, then back to 0-255 and inverted; one band at a time."""
        N, C, H, W = x.shape
        with torch.no_grad():
            x_enhanced, _ = self.le((x / 255.0).reshape(N * C, 1, H, W))
        return 255 - x_enhanced.reshape(N, C, H, W) * 255.0

    def forward(self, x):
        if x.shape[1] != self.n_channels:
            raise ValueError(f"model has n_channels={self.n_channels}, input has {x.shape[1]} bands")
        if self.n_channels == 1:
            # Apply Luminance Enhancer on normalised [0,1] input
            x_norm = x / 255.0
            with torch.no_grad():
                x_enhanced, _ = self.le(x_norm)
            x = x_enhanced * 255.0
            x = 255-x
            x_bands = x
        else:
            x = x.float()
            x_bands = self._enhance_invert(x)                                   # all bands -> first conv
            grey = torch.div(x[:, :3].sum(dim=1, keepdim=True), 3, rounding_mode="floor")
            x = self._enhance_invert(grey)                                      # guide for the 1-band paths
        x_11 = x
        x_a2 = self.avgpool2(x)
        x_a4 = self.avgpool3(x_a2)

        x_m2 = self.maxpool2(x)

        x1, x_s1 = self.down1(x_bands, x_11)

        x2,x_s2 = self.down2(x1,x_m2)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        x5 = self.down5(x4)

        x = self.up1(x5, x4)
        x = self.se1(x)

        x = self.up2(x, x3)
        x = self.se2(x)
        x2 = self.sharp3(x_a4, x2)

        x = self.up3(x, x2)
        x = self.se3(x)

        x1 = self.sharp4(x_a2, x1)

        x = self.up4(x, x1)
        x = self.se4(x)

        x = self.up5(x, x_s1)
        logits = self.outc(x)
        return logits


if __name__ == '__main__':
    import os

    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    model = BWTreeNet(2).cuda()
    for i in range(1):

        x = torch.randn((1, 1, 1000, 1000)).cuda()
        y0 = model(x)
        print(y0.shape)
    flops, params = profile(model, inputs=(x,))
    macs, params = clever_format([flops, params], '%.4f')
    print(flops, params)
