import os
import datetime
import argparse
from pathlib import Path, PurePath
from paths import PROJECT_ROOT, MODEL_ROOT, IMAGE_ROOT, OUTPUTS_ROOT

import matplotlib

if os.environ.get("DISPLAY", "") == "" and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms
from torchvision.transforms.v2 import PILToTensor, ToPILImage

from configs.config import load_config, get_device
from datasets_custom.tcd_dataset import OAMTCDDataset
from datasets_custom.stats import get_or_compute_stats
from transforms.augmentations import _raw_to_tensor, transformGeometric, transformGraphic, transformMask
from models.unet import UNet
from losses import get_loss_fn


def training_loop(
        n_epochs, 
        optimizer, 
        model, 
        model_path, 
        loss_fn, 
        train_loader, 
        device
    ):
    
    for epoch in range(1, n_epochs + 1):
        start_time = datetime.datetime.now()
        loss_train = 0.0

        for image, mask in train_loader:
            image = image.to(device)
            mask = mask.to(device)
            
            if isinstance(image, dict):
                image = image["image"]
    
            out = model(image)
            out = out.to(device)
            loss = loss_fn(out, mask)       

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_train += loss.item()
        
        end_time = datetime.datetime.now()
        epoch_duration = (end_time - start_time).total_seconds()

        
        print('{} Epoch {}, Training loss {:.6f}, Time {:.2f}s'.format(
            datetime.datetime.now(), 
            epoch,
            loss_train/len(train_loader),
            epoch_duration))

    torch.save(model.state_dict(), model_path)


parser = argparse.ArgumentParser(
    description="Used to choose the configuration file or " \
    "override the model to train if we want to test another architecture"
)

parser.add_argument('-m', '--mode')
parser.add_argument('-c', '--config', default="base.yaml")

def main():
    args = parser.parse_args()

    mode = args.mode
    config_name = args.config


    config = load_config(config_name=config_name)


    device = torch.device(get_device())
    print(f"Working with device : {device}")

    mean, std = get_or_compute_stats(config, split="train", num_samples=500)
    config["data"]["mean"] = mean
    config["data"]["std"] = std

    print(f"Mean of the image : {mean} and standard deviation : {std}")


    dataset = OAMTCDDataset(
        config=config,
        transformGeometric=transformGeometric,
        transformGraphic=transformGraphic,
        transformMask=transformMask,
    )
    
    train_dataset, val_dataset =  random_split(dataset, [0.8, 0.2])
    #train_subset = Subset(train_dataset, range(min(200, len(train_dataset))))
    #val_subset =  Subset(val_dataset, range(min(40, len(val_dataset))))

    batch_size = config["dataset"]["batch_size"]
    num_workers = config["dataset"]["num_workers"]
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    # train_sub_loader = DataLoader(
        #   train_subset,
        #   batch_size=4,
        #   shuffle=True,
        #    num_workers=2,
    #    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    # val_sub_loader = DataLoader(
            # val_subset,
            # batch_size=4,
            # shuffle=True,
            # num_workers=2,
        # )

    supported_models = config["model"]["supported_models"]
    model_architecture = config["model"]["architecture"]
    model_name = config["model"]["name"]
    model_path = PurePath(Path(MODEL_ROOT), Path(model_name))

    n_epochs = config["training"]["epochs"]
    lr = config["training"]["learning_rate"]

    if model_name not in supported_models:
        raise ValueError(
            f"Unknown architecture: '{model_name}', the supported architectures are : {supported_models}"
        )

    if model_name == "UNet":
        model = UNet()
    else: 
        model = UNet()
        #here we'll take unet as the default architecture until we implement another one
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = get_loss_fn(config)

    training_loop(n_epochs, optimizer, model, model_path, loss_fn, train_loader, device)


if __name__ == "__main__":
    main()

