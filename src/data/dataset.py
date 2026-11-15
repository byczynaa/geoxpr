import numpy as np
import matplotlib.pyplot as plt

import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset


class OAMTCDDataset(Dataset):

    def __init__(self, config, split="train", transformGeometric=None, transformGraphic=None, transformMask=None):
        self.config = config
        self.dataset = load_dataset("restor/tcd", split=split)
        self.transformGeometric = transformGeometric(config=self.config) if transformGeometric else None
        self.transformGraphic = transformGraphic(config=self.config) if transformGraphic else None
        self.transformMask = transformMask(config=self.config) if transformMask else None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        imagePil = item["image"]
        maskPil = item["annotation"]

        print(f"Image type: {type(imagePil)}") 
        print(f"Mask type: {type(maskPil)}")

        image = np.array(imagePil)
        mask = np.array(maskPil)

        print(f"Image type: {type(image)} and shape: {image.shape}") 
        print(f"Mask type: {type(mask)} and shape: {mask.shape}") 
 

        if self.transformGeometric:
            augmented = self.transformGeometric(image=image, mask=mask)
            image, mask = augmented['image'], augmented['mask']

        if self.transformGraphic:
            image = self.transformGraphic(image=image)
        
        if self.transformMask:
            mask = self.transformMask(mask=mask)

        return image, mask       