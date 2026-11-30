import os
import yaml
import platform
from pathlib import Path, PurePath
import copy

import torch

BASE_PATH = PurePath(Path(__file__).resolve().parent, Path('base.yaml'))
CONFIG_FOLDER = Path(__file__).resolve().parent


def deep_merge(base, override, tree=""):
    fusion = copy.deepcopy(base)

    for key in override.keys():
        tree += str([key])
        if key not in fusion.keys():
            fusion[key] = override[key]

        elif type(override[key]) == dict and type(base[key]) == dict:
            fusion[key] = deep_merge(base[key], override[key], tree)

        elif type(base[key]) == dict or type(override[key]) == dict:
            raise TypeError(f"base{tree} and override{tree} don't have the same type")

        elif base[key] != override[key]:
            fusion[key] = override[key]
            print(f"Overriding base{tree} = {base[key]} with override{tree} = {override[key]}")

    return fusion

def load_config(config_name="base.yaml", overrides=None):
    #just making sure that the name of the config contains the extension
    if ".yaml" not in config_name:
        config_name = config_name + ".yaml"

    with open(BASE_PATH, "r") as base_file:
        base = yaml.safe_load(base_file) 

    if config_name == "base.yaml":
        print("Loading base configuration...")
        return base

    print(f"Loading configuration {config_name}")
    config_path = PurePath(CONFIG_FOLDER, Path(config_name))

    with open(config_path, "r") as config_file:
            config = yaml.safe_load(config_file)

    return deep_merge(base, config)

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    
    elif torch.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')
