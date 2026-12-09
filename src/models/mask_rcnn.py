import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_small, ConvNeXt_Small_Weights, ConvNeXt 
from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names

from models.fpn import FPN 

class MaskRCNN(nn.Module):
    def __init__(self, backbone_weights):
        super().__init__()

        self.backbone_weights = backbone_weights

        convnext = convnext_small(weights=self.backbone_weights)
        #in the backbone: 
        # even indices correspond to the steam and the downsampling
        # odd indices correspond to the four stage of ConvNeXt
        self.backbone = create_feature_extractor(
            convnext,
            return_nodes={
                "features.1": "c2",
                "features.3": "c3",
                "features.5": "c4",
                "features.7": "c5",
            },
        )

        self.fpn = FPN()

    def forward(self, x):
        backbone_features = self.backbone(x)

        fpn_features = self.fpn