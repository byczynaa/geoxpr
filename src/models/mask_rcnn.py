import torch
import torch.nn as nn
from torchvision.models import convnext_small, ConvNeXt_Small_Weights, ConvNeXt 
from torchvision.models.feature_extraction import create_feature_extractor

class MaskRCNN(nn.Module):
    def __init__(self, backbone_weights=ConvNeXt_Small_Weights.DEFAULT):
        super().__init__()
        self.backbone_weights = backbone_weights

    def _init_modules(self):
        self.backbone = convnext_small()
        #convnext = convnext_small(self.backbone_weights)

        #self.backbone = convnext
    def get_attributes(self):
        return vars(self.backbone)

model = MaskRCNN()
model._init_modules()
print(model.get_attributes())