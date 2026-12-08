import torch
import torch.nn as nn
from torchvision.models import convnext_small, ConvNeXt_Small_Weights, ConvNeXt 
from torchvision.models.feature_extraction import create_feature_extractor


def convnext(weights=None):
    if not weights:
        weights = ConvNeXt_Small_Weights.DEFAULT

    return convnext_small(weights=weights)



class MaskRCNN(nn.Module):
    def __init__(self, backbone_weights=None):
        self.backbone = convnext(backbone_weights)

