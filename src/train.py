import os
import datetime

import torch
import torch.nn as nn
import torch.optim as optim 

from data.dataset import train_dataset, train_loader
from models.unet import UNet

from configs.device import device
from configs.config import load_config

config = load_config()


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

model = UNet()
optimizer = optim.adamw.AdamW(model.parameters(), lr=0.1)
# loss_fn = nn.BCEWithLogitsLoss() + nn.
