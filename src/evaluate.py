import os
from pathlib import Path, PurePath
import argparse

import torch
import torch.nn as nn

import datasets

from paths import PROJECT_ROOT, MODEL_ROOT, IMAGE_ROOT, OUTPUTS_ROOT
from configs.config import load_config
from datasets import load_dataset
from datasets_custom import load_image, build_dataloader, get_image_and_mask_from_dataloader
from datasets_custom.tcd_dataset import OAMTCDDataset
from transforms.augmentations import transformGeometric, transformMask 
from models.unet import UNet
from plot.plots import plot_prediction, compare_prediction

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
parser.add_argument('-cbis', '--config_bis')
parser.add_argument('-arch', '--architecture')
parser.add_argument('-mdl', '--model_path')
parser.add_argument('-if', '--image_path')
parser.add_argument('-m', '--mode', choices=['evaluate', 'load_images', 'plot_prediction', 'compare_prediction', 'predict'])
parser.add_argument('-idx', '--indexes')


def main():
    args = parser.parse_args() 
    
    mode = args.mode
    config_name = args.config

    config = load_config(config_name=config_name)


    if mode == "evaluate":

        dataset = OAMTCDDataset(
        config=config,
        transformGeometric=transformGeometric,
        transformGraphic=None, #graphic augmentation is interesting for the machine but here we want to see the raw image
        transformMask=transformMask,
    )


    elif mode == "plot_prediction":
        data_attributes = config["data"].keys()
        model_name = config["model"]["name"]

        if "dataset" in data_attributes:
            print("Plotting from a dataset...")
            indexes = [0, 1, 2]

            dataloader = build_dataloader(config)
            collection =  get_image_and_mask_from_dataloader(config, dataloader, indexes)

            architecture = UNet
            model_path = PurePath(MODEL_ROOT, model_name)
            plot_prediction(config, collection)

        elif "folder" in data_attributes:
            print("Plotting from a folder")

    elif mode == "compare_prediction":
        config_bis_name = args.config_bis
        config_bis = load_config(config_bis_name)

        data_attributes = config["data"].keys()
        model_name = config["model"]["name"]
        model_bis_name = config_bis["model"]["name"] 

        if "dataset" in data_attributes:
            print("Plotting from a dataset...")
            indexes = [0, 1, 2]

            dataloader = build_dataloader(config)
            collection =  get_image_and_mask_from_dataloader(config, dataloader, indexes)

            architecture = UNet
            model_path = PurePath(MODEL_ROOT, model_name)
            model_bis_path = PurePath(MODEL_ROOT, model_bis_name)
            compare_prediction(config, config_bis, collection)
         

    elif mode == "save_predictions":
        data_attributes = config["data"].keys()        
        if "dataset" in data_attributes:
            print("Plotting from a dataset...")
            indexes = [0, 1, 2]

            dataloader = build_dataloader(config)
            collection =  get_image_and_mask_from_dataloader(config, dataloader, indexes)

            architecture = UNet
            model_path = PurePath(MODEL_ROOT, "unet02.pth")
            plot_prediction(architecture, model_path, collection)

        elif "folder" in data_attributes:
                    print("Plotting from a folder")



if __name__ == "__main__":
    main()

