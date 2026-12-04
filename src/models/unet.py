import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import load_config

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU()
        )  
    def forward(self, x):
        return self.net(x)

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
    def forward(self, x):
        return self.net(x)
     
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_classes=1, features=(16, 32, 64, 128, 256)):
        super().__init__()
        f1, f2, f3, f4, f5 = features
        self.enc1 = EncoderBlock(in_channels, f1)
        self.enc2 = EncoderBlock(f1, f2)
        self.enc3 = EncoderBlock(f2, f3)
        self.enc4 = EncoderBlock(f3, f4)
        self.enc5 = EncoderBlock(f4, f5)

        self.dec1 = DecoderBlock(f2, f1)
        self.dec2 = DecoderBlock(f3, f2)
        self.dec3 = DecoderBlock(f4, f3)
        self.dec4 = DecoderBlock(f5, f4)

        self.upconv1 = UpConv(f2, f1)
        self.upconv2 = UpConv(f3, f2)
        self.upconv3 = UpConv(f4, f3)
        self.upconv4 = UpConv(f5, f4)

        self.finalconv = nn.Conv2d(
            in_channels=f1,
            out_channels=out_classes,
            kernel_size=1,
        )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(F.max_pool2d(x1, 2))
        x3 = self.enc3(F.max_pool2d(x2, 2))
        x4 = self.enc4(F.max_pool2d(x3, 2))
        x5 = self.enc5(F.max_pool2d(x4, 2))

        y4 = self.dec4(torch.cat([self.upconv4(x5), x4], dim=1 ))
        y3 = self.dec3(torch.cat([self.upconv3(y4), x3], dim=1))
        y2 = self.dec2(torch.cat([self.upconv2(y3), x2], dim=1))
        y1 = self.dec1(torch.cat([self.upconv1(y2), x1], dim=1))
        y = self.finalconv(y1)
        
        return y
