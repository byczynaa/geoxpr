import os
import argparse
from pathlib import Path, PurePath

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision.transforms import ToPILImage
from torch.utils.data import DataLoader

from PIL import Image

from paths import PROJECT_ROOT, IMAGE_ROOT, OUTPUTS_ROOT, WEIGHTS_ROOT
from models import load_model
from models.unet import UNet
from transforms import image_to_tensor, tensor_to_image

def plot_prediction(config, collection: tuple):
    images, has_mask = collection
    model = load_model(config)
    
    cols = 3 if has_mask else 2
    fig, axs = plt.subplots(len(images), cols, squeeze=False)

    with torch.no_grad():
        for idx, dictionary in enumerate(images):

            img_tensor = image_to_tensor(dictionary["image"])
            
            logits = model(img_tensor)
            pred_mask = (torch.sigmoid(logits) > 0.4).float()
            
            axs[idx, 0].imshow(tensor_to_image(img_tensor))
            axs[idx, 0].set_title("Image")

            axs[idx, 1].imshow(tensor_to_image(pred_mask), cmap="gray")
            axs[idx, 1].set_title("Predicted mask")

            if has_mask:
                mask = dictionary["mask"]

                axs[idx, 2].imshow(tensor_to_image(mask), cmap="gray")
                axs[idx, 2].set_title("Correct mask")

            fig.suptitle("Image and associated predictions")
            
    plt.tight_layout()
    plt.show()


def compare_prediction(config, config_bis, collection: tuple):
    images, has_mask = collection
    model = load_model(config)
    model_bis = load_model(config_bis)
    
    cols = 4 if has_mask else 3
    fig, axs = plt.subplots(len(images), cols, squeeze=False)

    with torch.no_grad():
        for idx, dictionary in enumerate(images):

            img_tensor = image_to_tensor(dictionary["image"])
            
            logits = model(img_tensor)
            pred_mask = (torch.sigmoid(logits) > 0.4).float()

            logits_bis = model_bis(img_tensor)
            pred_mask_bis = (torch.sigmoid(logits_bis) > 0.4).float()
            
            axs[idx, 0].imshow(tensor_to_image(img_tensor))
            axs[idx, 0].set_title("Image")

            axs[idx, 1].imshow(tensor_to_image(pred_mask), cmap="gray")
            axs[idx, 1].set_title(f"Predicted mask for config {config['name']}")

            axs[idx, 2].imshow(tensor_to_image(pred_mask_bis), cmap="gray")
            axs[idx, 2].set_title(f"Predicted mask for config {config_bis['name']}")

            if has_mask:
                mask = dictionary["mask"]

                axs[idx, 3].imshow(tensor_to_image(mask), cmap="gray")
                axs[idx, 3].set_title("Correct mask")

            fig.suptitle("Image and associated predictions")
            
    plt.tight_layout()
    plt.show()



def save_prediction(architecture: nn.Module, model_path: str, image: np.array, saving_path: str):

    model = load_model(architecture, model_path)
    img_tensor = image_to_tensor(image)

    logits = model(img_tensor)
    pred_mask = (torch.sigmoid(logits) > 0.4).float()

    img_pred_mask = Image.fromarray(tensor_to_image(pred_mask))
    img_pred_mask.save(PurePath(OUTPUTS_ROOT), Path(saving_path))