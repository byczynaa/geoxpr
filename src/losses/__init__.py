import torch
import torch.nn as nn

from .dice_loss import DiceBCELoss

def get_loss_fn(config, loss_name=None):
    if not loss_name:
        loss_name = config["training"]["loss_fn"]

    if loss_name == "BCEWithLogitsLoss":
        return nn.BCEWithLogitsLoss()
    elif loss_name == "DiceBCELoss":
        return DiceBCELoss()
    else:
        raise ValueError(f"Loss '{loss_name}' is not implemented, please choose from functions : {config["training"]["supported_loss_fn"]}")
    