import os
import time
import datetime
import argparse
from pathlib import Path, PurePath
from paths import PROJECT_ROOT, MODEL_ROOT, WEIGHTS_ROOT, IMAGE_ROOT, OUTPUTS_ROOT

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

from hardware.manage_temp import wait_if_overheating
from configs.config import load_config, get_device
from datasets_custom.tcd_dataset import OAMTCDDataset
from datasets_custom.stats import get_or_compute_stats
from transforms.augmentations import _raw_to_tensor, transformGeometric, transformGraphic, transformMask, transformValGeometric, transformEval
from models import get_weights_path
from models.unet import UNet
from losses import get_loss_fn


def training_loop(
        n_epochs, 
        optimizer, 
        scheduler,
        model, 
        model_path, 
        loss_fn, 
        train_loader, 
        device
    ):

    model.train()
    
    for epoch in range(1, n_epochs + 1):
        start_time = datetime.datetime.now()
        loss_train = 0.0

        for step, (image, mask) in enumerate(train_loader):
            image = image.to(device)
            mask = mask.to(device)
    
            out = model(image)
            loss = loss_fn(out, mask)       

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            

            loss_train += loss.item()


            wait_if_overheating(max_gpu_temp=85.0, resume_temp=75.0)
            time.sleep(0.1)

        
        scheduler.step()
        end_time = datetime.datetime.now()
        epoch_duration = (end_time - start_time).total_seconds()

        
        print('{} Epoch {}, Training loss {:.6f}, Time {:.2f}s'.format(
            datetime.datetime.now(), 
            epoch,
            loss_train/len(train_loader),
            epoch_duration))

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)


parser = argparse.ArgumentParser(
    description="Used to choose the configuration file or " \
    "override the model to train if we want to test another architecture"
)

#parser.add_argument('-m', '--mode')
parser.add_argument('-c', '--config', default="base.yaml")
parser.add_argument('-so', '--show_override', default=False)

def main():
    args = parser.parse_args()

    #mode = args.mode
    config_name = args.config


    config = load_config(config_name=config_name)


    device = torch.device(get_device())
    print(f"Working with device : {device}")

    mean, std = get_or_compute_stats(config, split="train", num_samples=500)
    config["data"]["mean"] = mean
    config["data"]["std"] = std

    print(f"Mean of the image : {mean} and standard deviation : {std}")


    full_train_dataset = OAMTCDDataset(
        config=config,
        split = "train",

        transformGeometric=transformGeometric,
        transformGraphic=transformGraphic,
        transformMask=transformMask,
    )

    full_val_dataset = OAMTCDDataset(
            config=config,
            split = "train",

            transformGeometric=transformValGeometric,
            transformGraphic=transformEval,
            transformMask = transformMask,
    )

    n_total = len(full_train_dataset)
    n_train = int(config["dataset"]["train_split"] * n_total)
    generator = torch.Generator().manual_seed(config["project"]["seed"])
    indices = torch.randperm(n_total, generator=generator).tolist()

    train_dataset = Subset(full_train_dataset, indices[:n_train])
    val_dataset = Subset(full_val_dataset, indices[n_train:])

    batch_size = config["dataset"]["batch_size"]
    num_workers = config["dataset"]["num_workers"]
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


    supported_models = [arch.lower() for arch in config["model"]["supported_models"]]
    model_architecture = config["model"]["architecture"].lower()
    model_path = get_weights_path(config)
    in_channels = config["model"]["in_channels"]
    out_classes = config["model"]["out_classes"]
    features = config["model"]["features"]



    n_epochs = config["training"]["epochs"]
    lr = float(config["training"]["learning_rate"])
    weight_decay = float(config["training"]["weight_decay"])

    if model_architecture not in supported_models:
        raise ValueError(
            f"Unknown architecture: '{model_architecture}', the supported architectures are : {supported_models}"
        )

    if model_architecture == "unet":
        model = UNet(in_channels, out_classes, features)
    else: 
        model = UNet(in_channels, out_classes, features)
        #here we'll take unet as the default architecture until we implement another one
    model = model.to(device)


    optimizer = config["training"]["optimizer"].lower()
    scheduler = config["training"]["scheduler"].lower()

    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    #new addition! the scheduler decreases the learning rate as the tranining proceeds
    #this avoids oscillations at the end of the training because of a learning rate too high
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    loss_fn = get_loss_fn(config)

    training_loop(n_epochs, optimizer, scheduler, model, model_path, loss_fn, train_loader, device)



if __name__ == "__main__":
    main()

