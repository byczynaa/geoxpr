import torch
import torch.nn as nn




class FPN(nn.Module):
    def __init__(self, features=[96, 192, 384, 768], out_channels=256):
        super().__init__()