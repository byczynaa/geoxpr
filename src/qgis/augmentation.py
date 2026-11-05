import os

import numpy as np
import matplotlib.pyplot as plt

from torchvision import transforms

import rasterio  #lib used to import the .tif images
import albumentations as A
from albumentations.pytorch import ToTensorV2


path = r"C:\\Users\\theel\\geoxpr\\data\\images\\img_pilot.tif"

#here we're reading the file
with rasterio.open(path) as file:
    data = file.read()

#modifying the data so it can be processed through pytorch

img = data[:3] #dropping the last column (the opacity)
img = img.transpose(1, 2, 0) #shape (C, H, W) to (H, W, C)

mean, std = img.reshape(-1, 3).mean(axis=0) / 255.0, img.reshape(-1, 3).std(axis=0) / 255.0

#diffrent transforms to augment the data for training/segmentation
transform1 = A.Compose([
    A.RandomCrop(width=256, height=256),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),

    A.Normalize(
        mean=mean, 
        std=std,
    ),
    ToTensorV2()
    

])

transform2 = A.Compose([
    A.RandomCrop(width=256, height=256),
    A.RandomBrightnessContrast(p=0.2),
    A.GaussianBlur(p=0.1),

    A.Normalize(
        mean=mean, 
        std=std,
    ),
    ToTensorV2()
        
])

transform3 = A.Compose([
    A.RandomCrop(width=256, height=256),
    A.HueSaturationValue(p=0.2),
    A.GaussianBlur(p=0.1),
    A.Normalize(
        mean=mean, 
        std=std,
    ),
    ToTensorV2()
        
])

transformed1 = transform1(image=img)
tensor1 = transformed1["image"]

transformed2 = transform2(image=img)
tensor2 = transformed2["image"]

transformed3 = transform3(image=img)
tensor3 = transformed3["image"]



fig, ax = plt.subplots(2, 2)

ax[0, 0].imshow(img)
ax[0, 0].set_title("Original")

ax[0, 1].imshow(tensor1.permute(1, 2, 0).numpy())

ax[1, 0].imshow(tensor2.permute(1, 2, 0).numpy())

ax[1, 1].imshow(tensor3.permute(1, 2, 0).numpy())

plt.show()