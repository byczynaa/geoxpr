import torch 
from torch.utils.data import Subset
from torchvision.transforms.v2 import ToPILImage
import albumentations as A

from datasets_custom.stats import get_or_compute_stats

import matplotlib.pyplot as plt
 
def _raw_to_tensor(config):
    """Transform minimal pour convertir l'image HWC en tenseur CHW sans normaliser."""
    return A.Compose([
        A.ToTensorV2(),
    ])

def transformGeometric(config):
    img_height, img_width = config["dataset"]["img_size"]
    p_horizontal_flip = config["augmentation"]["p_horizontal_flip"]
    
    return A.Compose([   
            A.RandomCrop(height=img_height, width=img_width),
            A.HorizontalFlip(p=p_horizontal_flip),     
                   
        ])

def transformGeometric_D4(config):
    img_height, img_width = config["dataset"]["img_size"]
    
    return A.Compose([
            A.RandomScale(scale_limit=0.15, p=0.4),
            A.RandomCrop(height=img_height, width=img_width),
            A.D4(p=1.0)
        ])



def transformGraphic(config):
    p_brightness_contrast = config["augmentation"]["p_brightness_contrast"]
    mean = config["data"].get("mean")
    std = config["data"].get("std")

    if mean is None or std is None:
        mean, std = get_or_compute_stats(config)
    

    return A.Compose([
        A.RandomBrightnessContrast(p=p_brightness_contrast),
        A.Normalize(mean=mean, std=std), #default values (0.485, 0.456, 0.406) and (0.229, 0.224, 0.225)
        A.ToTensorV2(),
    ])

def transformGraphic_Sat(config):
    p_brightness_contrast = config["augmentation"]["p_brightness_contrast"]
    mean = config["data"].get("mean")
    std = config["data"].get("std")

    if mean is None or std is None:
        mean, std = get_or_compute_stats(config)
    

    return A.Compose([
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.4),
        A.RandomBrightnessContrast(p=p_brightness_contrast),
        A.Normalize(mean=mean, std=std), #default values (0.485, 0.456, 0.406) and (0.229, 0.224, 0.225)
        A.ToTensorV2(),
    ])

def transformValGeometric(config):
    img_height, img_width = config["dataset"]["img_size"]
    return A.Compose([
        A.CenterCrop(height=img_height, width=img_width),
    ])
        


def transformEval(config):
    mean = config["data"].get("mean")
    std = config["data"].get("std")
    if mean is None or std is None:
        mean, std = get_or_compute_stats(config)


    return A.Compose([
        A.Normalize(mean=mean, std=std),
        A.ToTensorV2()
    ])

#here we will be defining custom transforms to convert the RGB mask into binary tensors
class RGBToBinary:
    def __call__(self, tensorRGB: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensorRGB, torch.Tensor):
            raise TypeError(f"The type of the parameter should be torch.Tensor, here it is {type(tensorRGB)}")

        return (tensorRGB > 0).any(dim=0, keepdim=True).float()

class MaskTransformPipeline:

    def __init__(self, config):
        self.config = config
        self.albu_pipeline = A.Compose([
            A.ToTensorV2(),
        ])
        self.rgb_to_binary = RGBToBinary()

    def __call__(self, image):
        tensor = self.albu_pipeline(image=image)
        return self.rgb_to_binary(tensor["image"])
    

def transformMask(config):
    return MaskTransformPipeline(config)

