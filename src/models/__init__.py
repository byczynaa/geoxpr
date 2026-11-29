from pathlib import Path, PurePath

from pathlib import Path, PurePath

import torch
import torch.nn as nn


import models
from models.unet import UNet


def load_model(config) -> nn.Module:
    architecture = config["model"]["architecture"]
    model_name = config["model"]["name"]

    if architecture.lower() == "unet":
        model = UNet()
    else: 
        raise ValueError(f"This model architecture is not supported, please choose from thoses architectures: {config["model"]["supported_models"]}")
    
    weights_path = PurePath(Path(config["model"]["folder_path"]), Path(config["model"]["name"])) 
    try:
        model.load_state_dict(torch.load(weights_path, weights_only=True))
        model.eval()
    except: 
        raise FileNotFoundError(f"Invalid path for the weights, please find a valid path or train a model for this configuration")
    
    return model

def get_model(config=None, architecture=None):
    if not architecture:
        architecture = config["model"]["architecture"]

    if architecture.lower() == "unet":
        model = UNet()
    else: 
        if config:
            raise ValueError(f"This model architecture is not supported, please choose from thoses architectures: {config["model"]["supported_models"]}")
        else: 
            
            raise ValueError(f"This model architecture is not supported")

    return model