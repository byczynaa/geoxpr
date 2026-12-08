from pathlib import Path

import torch
import torch.nn as nn

from paths import PROJECT_ROOT, WEIGHTS_ROOT
from models.unet import UNet


def get_weights_path(config) -> Path:
    folder_path = config["model"].get("folder_path")
    if folder_path:
        weights_dir = Path(folder_path)
        if not weights_dir.is_absolute():
            weights_dir = PROJECT_ROOT / weights_dir
    else:
        weights_dir = WEIGHTS_ROOT

    return weights_dir / config["model"]["name"]


def load_model(config) -> nn.Module:
    architecture = config["model"]["architecture"]

    in_channels = config["model"]["in_channels"]
    out_classes = config["model"]["out_classes"]
    features = config["model"]["features"]

    if architecture.lower() == "unet":
        model = UNet(in_channels, out_classes, features)
    else: 
        raise ValueError(f"This model architecture is not supported, please choose from thoses architectures: {config['model']['supported_models']}")
    
    weights_path = get_weights_path(config)
    try:
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        model.eval()
    except FileNotFoundError: 
        raise FileNotFoundError(f"Invalid path for the weights ({weights_path}), please find a valid path or train a model for this configuration")
    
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