import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def foward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets)

        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))

        dice_loss = 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)

        return self.bce_weight * bce + (1 - self.bce_weight) * dice_loss.mean()

<<<<<<< HEAD
def get_loss_fn(config):
    loss_name = config["training"]["loss_fn"]

    if loss_name == "BCEWithLogitsLoss":
        return nn.BCEWithLogitsLoss()
    elif loss_name == "DiceBCELoss":
        return DiceBCELoss()
    else:
        raise ValueError(f"Loss '{loss_name}' is not implemented, please choose from functions : {config["training"]["supported_loss_fn"]}")
=======
>>>>>>> origin
