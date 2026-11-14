import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.dataset import train_dataset, train_loader

from configs.device import device
from configs.config import load_config

config = load_config()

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
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
    def forward(self, x):
        return self.net(x)
     
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = EncoderBlock(3, 32)
        self.enc2 = EncoderBlock(32, 64)
        self.enc3 = EncoderBlock(64, 128)
        self.enc4 = EncoderBlock(128, 256)
        self.enc5 = EncoderBlock(256, 512)

        self.dec1 = DecoderBlock(64, 32)
        self.dec2 = DecoderBlock(128, 64)
        self.dec3 = DecoderBlock(256, 128)
        self.dec4 = DecoderBlock(512, 256)

        self.upconv1 = UpConv(64, 32)
        self.upconv2 = UpConv(128, 64)
        self.upconv3 = UpConv(256, 128)
        self.upconv4 = UpConv(512, 256)

        self.finalconv = nn.Conv2d(in_channels=32, out_channels=3, kernel_size=1) 
        

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(F.max_pool2d(x1, 2))
        x3 = self.enc3(F.max_pool2d(x2, 2))
        x4 = self.enc4(F.max_pool2d(x3, 2))
        x5 = self.enc5(F.max_pool2d(x4, 2))

        print(self.upconv4(x5).shape)

        y4 = self.dec4(torch.cat([self.upconv4(x5), x4], dim=1 ))
        y3 = self.dec3(torch.cat([self.upconv3(y4), x3], dim=1))
        y2 = self.dec2(torch.cat([self.upconv2(y3), x2], dim=1))
        y1 = self.dec1(torch.cat([self.upconv1(y2), x1], dim=1))
        y = self.finalconv(y1)
        
        return y


model = UNet()

item = train_dataset.__getitem__(0)[0].unsqueeze(0)
dummy = torch.rand_like(item)

out = model(dummy)
print(out)