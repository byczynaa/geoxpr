import torch
import torch.nn as nn
from torchvision.models import convnext_small, ConvNeXt_Small_Weights, ConvNeXt 
from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names

class MaskRCNN(nn.Module):
    def __init__(self, backbone_weights):
        super().__init__()

        self.backbone_weights = backbone_weights

        convnext = convnext_small(weights=self.backbone_weights)
        self.backbone = convnext
        #in the backbone: 
        # even indices correspond to the steam and the downsampling
        # odd indices correspond to the four stage of ConvNeXt


        

    
    def show_features(self):
        print(self.backbone.features[3])
    
    def get_backbone_node_names(self):
        print(get_graph_node_names(self.backbone))

    def forward(self, x):
        out = self.backbone(x)
        return out


model = MaskRCNN(backbone_weights=ConvNeXt_Small_Weights.DEFAULT)
#model.show_features()
model.get_backbone_node_names()