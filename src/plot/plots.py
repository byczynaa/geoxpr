import os
import argparse
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision.transforms import ToPILImage
from torch.utils.data import DataLoader

from models.unet import UNet
from models import load_model



def plot_dataloader(dataloader: DataLoader, idx: int):
    



    img, mask = dataloader.dataset.__getitem__(idx)
    print(mask.shape)
    tpi = ToPILImage()
    img, mask = tpi(img)["image"], tpi(mask)
    
    print(f"Types de l'image : {type(img)}, et du masque {type(mask)}")
    fig, axs = plt.subplots(1, 2)
    axs[0].imshow(img)
    axs[1].imshow(mask)

    plt.show()



def plot_prediction(architecture: nn.Module, model_path: str, collection: tuple):
    images, has_mask = collection
    model = load_model(architecture, model_path)
    
    if has_mask:
        fig, axs = plt.suplots(len(images), 3)

        for idx, dic in enumerate(images):

            img = images["image"]
            mask = images["mask"]
            
            predicted_mask = model(img)

            axs[idx, 0].imshow(img)
            axs[idx, 1].imshow(predicted_mask)
            axs[idx, 2].imshow(mask)

            axs[idx, 0].set_title("Image")
            axs[idx, 1].set_title("Predicted mask")
            axs[idx, 2].set_title("Correct mask")

            plt.show()
    else:
        fig, axs = plt.suplots(len(images), 2)

        for idx, img, mask in enumerate(images):

            predicted_mask = model(img)

            tpi = ToPILImage()
            img, mask, predicted_mask = tpi(img), tpi(mask), tpi(predicted_mask)

            axs[idx, 0].imshow(img)
            axs[idx, 1].imshow(predicted_mask)

            axs[idx, 0].set_title("Image")
            axs[idx, 1].set_title("Predicted mask")

            plt.show()
