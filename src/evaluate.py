import os
from pathlib import Path, PurePath
import argparse

import torch
import torch.nn as nn

import datasets

from configs.config import load_config
from datasets import load_dataset
from datasets_custom import load_image
from datasets_custom.tcd_dataset import OAMTCDDataset
from transforms.augmentations import transformGeometric, transformMask 
from models.unet import UNet
from plot.plots import plot_prediction

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_ROOT = PurePath(PROJECT_ROOT, Path('data'), Path('images')) 

# def save_predictions(architecture: nn.Module, model_path: str, image_path):
#     model = architecture
# def show_predictions(architecture: nn.Module, model_path: str, image_path):

def evaluate():
    #here we need to code whatever function we'll use to assess the model's performances
    return 0

parser = argparse.ArgumentParser(
    description="Set what to display and how to display it"
)

parser.add_argument('-c', '--config', default="base.yaml")
parser.add_argument('-cd', '--config_dataset', default=None)
parser.add_argument('-cm', '--config_model', default=None)
parser.add_argument('-arch', '--architecture')
parser.add_argument('-mdl', '--model_path')
parser.add_argument('-if', '--image_path')
parser.add_argument('-m', '--mode', choices=['evaluate', 'load_images', 'plot_predictions', 'predict'])


def main():

    args = parser.parse_args() 
    mode = args.mode
    config = parser.config
    config_model = parser.config_model
    config_dataset = parser.config_dataset

    if mode == "evaluate":

        dataset = OAMTCDDataset(
        config=config,
        transformGeometric=transformGeometric,
        transformGraphic=None, #graphic augmentation is interesting for the machine but here we want to see the raw image
        transformMask=transformMask,
    )


    elif mode == "plot_predictions":
        folder_path = parser.folder_path

        model = UNet()

        state_dict = torch.load("")
        model.load_state_dict(state_dict)

    elif mode == "save_predictions":
        model = args.model
        image_folder = args.image_folder



if __name__ == "__main__":
    main()
