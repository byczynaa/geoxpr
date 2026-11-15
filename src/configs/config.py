import os
import yaml
import platform

import torch

system = platform.system()
currentFolder = os.getcwd()
configFolder = os.path.join(currentFolder, "configs")

def load_config(config_path=os.path.join(configFolder, "config.yaml")):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if system == 'Windows' and torch.cuda.is_available():
        config["training"]["device"] = 'cuda'
    elif system == 'Linux':
        config["training"]["device"] = 'cpu' #to be determined depending on what Linux uses
    elif system == 'Darwin' and torch.mps.is_available():
        config["training"]["device"] = 'mps'

    return config

def load_config_unet(config_path="unet.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def load_config_deeplab(config_path="deeplab.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config
