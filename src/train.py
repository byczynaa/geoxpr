import os
import datetime

import matplotlib

if os.environ.get("DISPLAY", "") == "" and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms.v2 import PILToTensor, ToPILImage

from configs.config import load_config
from data.dataset import OAMTCDDataset
from transforms.augmentations import transformGeometric, transformGraphic, transformMask, compute_mean_std
from models.unet import UNet


def main():
    config = load_config()

    raw_dataset = OAMTCDDataset(
        config=config,
        split="train",
        )
    raw_dataloader = DataLoader(
        raw_dataset, 
        batch_size=2,
    )

    mean, std = compute_mean_std(raw_dataloader)
    print(f"Mean of the image : {mean} and standard deviation : {std}")


    train_dataset = OAMTCDDataset(
        config=config,
        mean=mean,
        std=std,
        split="train",
        transformGeometric=transformGeometric,
        transformGraphic=transformGraphic,
        transformMask=transformMask,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=2,
    )

    img, mask, original = train_loader.dataset.__getitem__(0)

    tpi = ToPILImage()
    img, mask = tpi(img)["image"], tpi(mask)["image"]
    
    print(f"Types de l'image : {type(img)}, et du masque {type(mask)}")
    fig, axs = plt.subplots(1, 3)
    axs[0].imshow(img)
    axs[1].imshow(mask)
    axs[2].imshow(original)

    plt.show()

if __name__ == "__main__":
    main()

def training_loop(n_epochs, optimizer, model, loss_fn, train_loader):
    for epoch in range(1, n_epochs + 1):
        start_time = datetime.datetime.now()
        loss_train = 0.0

        for image, mask in train_loader:
            out = model(image)
            loss = loss_fn(out, mask)       

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_train += loss.item()
        
        end_time = datetime.datetime.now()
        epoch_duration = (end_time - start_time).total_seconds()

        if epoch == 1 or epoch % 10 == 0:
            print('{} Epoch {}, Training loss {:.6f}, Time {:.2f}s'.format(
                datetime.datetime.now(), 
                epoch,
                loss_train/len(train_loader),
                epoch_duration))
