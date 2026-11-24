import torch
import torch.nn as nn
import models


def load_model(architecture: nn.Module, model_path: str) -> nn.Module:
    model = architecture()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    return model