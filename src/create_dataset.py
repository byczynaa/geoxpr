from datasets import load_dataset

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import matplotlib.pyplot as plt

class OAMTCDDataset(Dataset):

    def __init__(self, split="train", transform=None):

        self.dataset = load_dataset("restor/tcd", split=split)
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        image = item["image"]
        mask = item["annotation"]

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask

transform_pipeline = transforms.Compose(
        [
            transforms.RandomCrop(256), 
            transforms.ToTensor(),
        ]
    )

train_dataset = OAMTCDDataset(split="train", transform=transform_pipeline)
train_dataset_img = OAMTCDDataset(split="train")
train_loader = DataLoader(
    train_dataset, batch_size=8, shuffle=True, num_workers=2
)

if __name__ == "__main__":

    for images, masks in train_loader:
        print("Batch iamges shape:", images.shape)
        print("Batch masks shape:", masks.shape)
        break

    plt.figure()
    fig, axs = plt.subplots(2, 2)
    axs[0, 0].imshow((train_dataset_img.__getitem__(0)[1]))
    axs[0, 1].imshow((train_dataset_img.__getitem__(1)[1]))
    axs[1, 0].imshow((train_dataset_img.__getitem__(2)[1]))
    axs[1, 1].imshow((train_dataset_img.__getitem__(3)[1]))
    plt.show(block=True)