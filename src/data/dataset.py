import numpy as np
import matplotlib.pyplot as plt

import torch
from torchvision import transforms
from torchvision.transforms.v2 import PILToTensor
from torch.utils.data import Dataset, DataLoader, Subset
import albumentations as A
from datasets import load_dataset


class OAMTCDDataset(Dataset):

    def __init__(self, config, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), split="train", transformGeometric=None, transformGraphic=None, transformMask=None):
        self.config = config
        self.mean = mean
        self.std = std
        self.dataset = load_dataset("restor/tcd", split=split)
        self.transformGeometric = transformGeometric(config=self.config) if transformGeometric else None
        self.transformGraphic = transformGraphic(config=self.config, mean=self.mean, std=self.std) if transformGraphic else None
        self.transformMask = transformMask(config=self.config) if transformMask else None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        imagePil = item["image"]
        maskPil = item["annotation"]

        # print(f"Image type: {type(imagePil)}") 
        # print(f"Mask type: {type(maskPil)}")

        #transposing the (C,H,W) to (H,W,C)
        ptt = PILToTensor()
        image = ptt(imagePil).numpy().transpose(1, 2, 0) 
        mask = ptt(maskPil).numpy().transpose(1, 2, 0)
        #print(f"{type(image)}")

        # print(f"Image type: {type(image)} and shape: {image.shape}") 
        # print(f"Mask type: {type(mask)} and shape: {mask.shape}") 


        if self.transformGeometric:
            augmented = self.transformGeometric(image=image, mask=mask)
            image, mask = augmented['image'], augmented['mask']
             #adding another dimension to attain shape (N, H, W, C) and then converting the tensor to an array
        
        if self.transformGraphic:
            image = self.transformGraphic(image=image)
        else:
            ttv2 = A.ToTensorV2()
            image = ttv2(image=image)
        
        if self.transformMask:
            mask = self.transformMask(image=mask)

        return image, mask, imagePil       

