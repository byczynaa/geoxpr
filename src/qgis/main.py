import os
import matplotlib.pyplot as plt

import rasterio
import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch
import torch.nn as nn
from torch.optim.adamw import AdamW
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

img_path = r"C:\\Users\\theel\\geoxpr\\data\\images\\img_pilot.tif"

class CustomImageDataset(Dataset):
    def __init__(self, img_path, dataset_lenght = 20, patches_dim = (256, 256), transform = None):
        with rasterio.open(img_path) as file:
            img = file.read()

        self.img = img[:3].transpose(1, 2, 0)
        self.dataset_lenght = dataset_lenght
        self.transform = transform
        self.patches_dim = patches_dim

        mean, std = self.img.reshape(-1, 3).mean(axis=0) / 255.0, self.img.reshape(-1, 3).std(axis=0) / 255.0

        self.final_transform = A.Compose([
            A.Normalize(
                mean=mean, 
                std=std,
            ),
            ToTensorV2()
        ]) 

    def __len__(self):
        return self.dataset_lenght

    def __getitem__(self, idx):

        random_crop = A.RandomCrop(width=self.patches_dim[0], height=self.patches_dim[1])
        element = random_crop(image=self.img)["image"]

        if self.transform:
            
            element = self.transform(image=element)["image"]

        #normalizing and converting to tensor
        element = self.final_transform(image=element)["image"]

        return element


transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.GaussianBlur(p=0.1)
])

dataset = CustomImageDataset(img_path=img_path, transform=transform)

dataloader = DataLoader(dataset=dataset, batch_size=4, shuffle=True)
tensors = next(iter(dataloader))
tensor0 = tensors[0]
print(tensor0.shape)

#declaring the model, here we'll use a Unet
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=4
)

#defining the training parameters
learning_rate = 1e-4
optimizer = AdamW(model.parameters(), lr=learning_rate)
loss_fn =  nn.CrossEntropyLoss() 
#for future applications, we can try to implement a hybrid loss function, gemini suggests (CrossEntropy + Dice Loss)
#CrossEntropy for the class recognition
#Dice Loss for a precise outline

def traning_loop(n_epochs, optimizer, model, loss_fn, train_loader):
    for epoch in range(1, n_epochs + 1):
        loss_train = 0.0