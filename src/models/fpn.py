import torch
import torch.nn as nn
import torch.nn.functional as F


class FPN(nn.Module):
    def __init__(self, features=[96, 192, 384, 768], out_channels=256):
        super().__init__()

        self.lateral1 = nn.Conv2d(features[3], out_channels, kernel_size=1, stride=1, padding=0)
        self.lateral2 = nn.Conv2d(features[2], out_channels, kernel_size=1, stride=1, padding=0)
        self.lateral3 = nn.Conv2d(features[1], out_channels, kernel_size=1, stride=1, padding=0)
        self.lateral4 = nn.Conv2d(features[0], out_channels, kernel_size=1, stride=1, padding=0)

        self.smooth1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=0)
        self.smooth2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=0)
        self.smooth3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=0)

        self.maxpool2d = nn.MaxPool2d(1, stride=2)

    def forward(self, features):
        c2, c3, c4, c5 = features.values()

        #Here the bottom-up is already executed with create_feature_extractor (mask_rcnn.py)
        #Top_down: 

        p5 = self.lateral1(c5)
        p4 = F.interpolate(p5, self.lateral2(c4))
        p4 = self.smooth1(p4)
        p3 = F.interpolate(p4, self.lateral2(c3))
        p3 = self.smooth1(p3)
        p2 = F.interpolate(p3, self.lateral2(c2))
        p2 = self.smooth1(p2)

        p6 = self.maxpool2d(p5)
        #Last feature P6 to detect the biggest objects
        #This feature will only be used in the RPN 
        #because its resolution is to low to be used be RoIAlign and Mask Heads 

