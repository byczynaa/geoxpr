import numpy as np
import matplotlib.pyplot as plt

import torch
from torchvision import transforms
from torchvision.transforms.v2 import PILToTensor
from torch.utils.data import Dataset, DataLoader, Subset
import albumentations as A
from datasets import load_dataset


class OAMTCDDataset(Dataset):

    def __init__(self, config, split="train", transformGeometric=None, transformGraphic=None, transformMask=None):
        self.config = config

        dataset_name = self.config["data"]["dataset"]["dataset_name"]
        self.dataset = load_dataset(dataset_name, split=split)

        self.transformGeometric = transformGeometric(config=self.config) if transformGeometric else None
        self.transformGraphic = transformGraphic(config=self.config) if transformGraphic else None
        self.transformMask = transformMask(config=self.config) if transformMask else None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        imagePil = item["image"]
        maskPil = item["annotation"]

        imagePil = imagePil.convert("RGB")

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
            augmented = self.transformGraphic(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        if self.transformMask:
            mask = self.transformMask(image=mask)

        return image, mask    

