import os
import datetime

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim 
from torch.utils.data import DataLoader
from torchvision import transforms

from configs.config import load_config
from data.dataset import OAMTCDDataset
from transforms.augmentations import transformGeometric, transformGraphic, transformMask
from models.unet import UNet

config = load_config()

train_dataset = OAMTCDDataset(config=config, split="train", transformGeometric=transformGraphic, transformGraphic=transformGraphic, transformMask=transformMask)
#train_dataset = OAMTCDDataset(config=config, split="train")
train_loader = DataLoader(
    train_dataset, batch_size=1, shuffle=True, num_workers=2
)

# test_dataset = OAMTCDDataset(split="test", transformGeometric=transformGeometric, transformImage=transformImage, transformMask=transformMask)
# test_loader = DataLoader(
#     test_dataset, batch_size=1, shuffle=False, num_workers=2
# )

img, mask = train_loader.dataset.__getitem__(0)
#print(f"Types de l'image : {type(img)}, et du masque {type(mask)}")

# mask = mask.unsqueeze(0) * 255
# maskRGB = torch.concatenate([mask, mask, mask])
# maskRGB = maskRGB.to(torch.uint8)

# imgImgRGB = transforms.ToPILImage()(img)    
# imgMaskRGB = transforms.ToPILImage()(maskRGB)

# fig, axs = plt.subplots(2, 1)
# axs[0].imshow(imgMaskRGB)
# axs[1].imshow(imgImgRGB)

# def training_loop(n_epochs, optimizer, model, loss_fn, train_loader):
#     for epoch in range(1, n_epochs + 1):
#         start_time = datetime.datetime.now()
#         loss_train = 0.0

#         for image, mask in train_loader:
#             out = model(image)
#             loss = loss_fn(out, mask)       

#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()

#             loss_train += loss.item()
        
#         end_time = datetime.datetime.now()
#         epoch_duration = (end_time - start_time).total_seconds()

#         if epoch == 1 or epoch % 10 == 0:
#             print('{} Epoch {}, Training loss {:.6f}, Time {:.2f}s'.format(
#                 datetime.datetime.now(), 
#                 epoch,
#                 loss_train/len(train_loader),
#                 epoch_duration))

# model = UNet()
# optimizer = optim.adamw.AdamW(model.parameters(), lr=0.1)
# # loss_fn = nn.BCEWithLogitsLoss() + nn.
