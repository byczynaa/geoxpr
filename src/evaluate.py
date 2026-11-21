import os
from pathlib import Path, PurePath
import argparse

import torch
import torch.nn as nn

from configs.config import load_config
from models.unet import UNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_ROOT = PurePath(PROJECT_ROOT, Path('data'), Path('images')) 

# def save_predictions(architecture: nn.Module, model_path: str, image_path):
#     model = architecture
# def show_predictions(architecture: nn.Module, model_path: str, image_path):

def random_function(model: nn.Module):
    print(f"type of the model: {type(model)}")


def evaluate():
    #here we need to code whatever function we'll use to assess the model's performances
    return 0

parser = argparse.ArgumentParser(
    description="Set what to display and how to display it"
)

parser.add_argument('-c', '--config', default="config.yaml")
parser.add_argument('-arch', '--architecture')
parser.add_argument('-mdl', '--model_path')
parser.add_argument('-if', '--image_path')
parser.add_argument('-m', '--mode', choices=['test', 'load_images', 'plot_predictions', 'predict'])


def main():
    

    args = parser.parse_args() 
    mode = args.mode

    if mode == "test":
        print(f"The root of the project is located at : {PROJECT_ROOT}")

        #model = UNet
        model = "ah"
        random_function(model)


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
