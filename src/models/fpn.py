import torch
import torch.nn as nn




class FPN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.classes = classes
        self.n_classes = len(classes)