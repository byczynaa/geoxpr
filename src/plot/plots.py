import os
import argparse
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision.transforms import ToPILImage
from torch.utils.data import DataLoader

from models.unet import UNet



def plot_image(dataloader: DataLoader, idx: int):

    img, mask = dataloader.dataset.__getitem__(idx)
    print(mask.shape)
    tpi = ToPILImage()
    img, mask = tpi(img)["image"], tpi(mask)
    
    print(f"Types de l'image : {type(img)}, et du masque {type(mask)}")
    fig, axs = plt.subplots(1, 2)
    axs[0].imshow(img)
    axs[1].imshow(mask)

    plt.show()



def plot_prediction(model: nn.Module, dataloader: DataLoader, indexes: int):
    if not all(indexes) < len(dataloader):
        raise IndexError(f"Max index value is : {len(dataloader)-1}")

    fig, axs = plt.suplots(len(indexes), 3)

    for i, idx in enumerate(indexes):
        img, mask = dataloader.dataset.__getitem__(idx)
        predicted_mask = model(img)

        tpi = ToPILImage()
        img, mask, predicted_mask = tpi(img), tpi(mask), tpi(predicted_mask)

        axs[i, 0].imshow(img)
        axs[i, 1].imshow(mask)
        axs[i, 2].imshow(predicted_mask)

        axs[i, 0].set_title("Image")
        axs[i, 1].set_title("Correct mask")
        axs[i, 2].set_title("Predicted mask")

        plt.show()

    plt.show()


