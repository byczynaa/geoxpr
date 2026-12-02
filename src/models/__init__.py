from pathlib import Path, PurePath

from pathlib import Path, PurePath

import torch
import torch.nn as nn


import models
from models.unet import UNet


def load_model(config) -> nn.Module:
    architecture = config["model"]["architecture"]
    model_name = config["model"]["name"]

    in_channels = config["model"]["in_channels"]
    out_classes = config["model"]["out_classes"]
    features = config["model"]["features"]

    if architecture.lower() == "unet":
        model = UNet(in_channels, out_classes, features)
    else: 
        raise ValueError(f"This model architecture is not supported, please choose from thoses architectures: {config["model"]["supported_models"]}")
    
    weights_path = PurePath(Path(config["model"]["folder_path"]), Path(config["model"]["name"])) 
    try:
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        model.eval()
    except FileNotFoundError: 
        raise FileNotFoundError(f"Invalid path for the weights, please find a valid path or train a model for this configuration")
    
    return model

def get_model(config):
    architecture = config["model"]["architecture"]
    in_channels = config["model"]["in_channels"]
    out_classes = config["model"]["out_classes"]
    features = config["model"]["features"]

    if architecture.lower() == "unet":
        model = UNet()
    else: 
        if config:
            raise ValueError(f"This model architecture is not supported, please choose from thoses architectures: {config["model"]["supported_models"]}")
        else: 
            
            raise ValueError(f"This model architecture is not supported")

    return model