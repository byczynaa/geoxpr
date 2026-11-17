import torch 
from torch.utils.data import Subset
from torchvision.transforms.v2 import ToPILImage
import albumentations as A

import matplotlib.pyplot as plt


class RGBToBinary: 
#here we will be defining custom transforms to convert the RGB mask into binary tensors
    def __call__(self, image):
        tensor = image.sum(dim=0)
        tensor = (tensor > 1.5).long()
        return tensor

def transformGeometric(config):
    print(config["data"]["img_size"])
    img_height, img_width = config["data"]["img_size"]
    p_horizontal_flip = config["augmentation"]["p_horizontal_flip"]
    

    return A.Compose([   
            A.RandomResizedCrop(size=(img_height, img_width)),
            #A.RandomCrop(height=img_height, width=img_width),
            A.HorizontalFlip(p=p_horizontal_flip),            
        ])

def transformGraphic(config, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    p_brightness_contrast = config["augmentation"]["p_brightness_contrast"]

    return A.Compose([
        A.RandomBrightnessContrast(p=p_brightness_contrast),
        #A.GaussNoise(std_range=(0.1, 0.2), p=0.2),
        #A.Normalize(mean=mean, std=std), #default values (0.485, 0.456, 0.406) and (0.229, 0.224, 0.225)
        A.ToTensorV2(),
    ])

def transformMask(config):
    return A.Compose([
        A.ToTensorV2(),
    ])

def compute_mean_std(dataloader):
    channel_sum = torch.zeros(3)
    channel_squared_sum = torch.zeros(3)
    num_pixels = 0
    subset_30 = Subset(dataloader.dataset, range(30)) #temporarily working with 30 images to make the function work
                          
    for images, _, _ in subset_30:
        images = images['image'] / 255
        batch_samples = images.size(0) if len(images.shape) >= 4 else 1
        
        if images.shape[0] == 3:
            images = images.view(batch_samples, 3, -1) #keeping N and C dimensions, H and W are squeezed 

            channel_sum += images.sum(dim=[0, 2])
            channel_squared_sum += (images ** 2).sum(dim=[0, 2])
            num_pixels += batch_samples * images.size(2)


    mean = channel_sum / num_pixels
    std = (channel_squared_sum / num_pixels - mean**2).sqrt()
    return mean.tolist(), std.tolist()