import torch
import torch.nn as nn




class FPN(nn.Module):
    def __init__(self, features=[96, 192, 384, 768], out_channels=256):
        super().__init__()

        self.lateral1 = nn.Conv2d(features[3], kernel_size=1, stride=1, padding=0)
        self.lateral2 = nn.Conv2d(features[2], kernel_size=1, stride=1, padding=0)
        self.lateral3 = nn.Conv2d(features[1], kernel_size=1, stride=1, padding=0)
        self.lateral4 = nn.Conv2d(features[0], kernel_size=1, stride=1, padding=0)

        self.smooth1 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=0)
        self.smooth2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=0)
        self.smooth3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=0)

    def forward(self, features):
        c2, c3, c4, c5 = features.values()

        #Here the bottom-up is already executed with create_feature_extractor (mask_rcnn.py)
        #Top_down: 

