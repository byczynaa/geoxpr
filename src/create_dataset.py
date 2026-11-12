from datasets import load_dataset

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.transforms.functional as F
import albumentations as A

import matplotlib.pyplot as plt

from device import device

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
            #mask = RGBToBinary().__call__(mask)

        return image, mask

class RGBToBinary(object): 
#here we will be defining custom transforms to convert the RGB mask into binary tensors
    def __call__(self, tensor):
        tensor = tensor.sum(dim=0)
        tensor = (tensor > 1.5).long()
        return tensor
         



transform_pipeline = A.Compose(
        [   
            A.RandomResizedCrop(size=(256, 256)), 
            A.HorizontalFlip(p=0.5),
            A.Normalize(),#defaut values to 
            A.ToTensorV2(),
        ]
    )

train_dataset = OAMTCDDataset(split="train", transform=transform_pipeline)
train_dataset_img = OAMTCDDataset(split="train")
train_loader = DataLoader(
    train_dataset, batch_size=1, shuffle=True, num_workers=2
)

if __name__ == "__main__":

    for images, masks in train_loader:
        print("Batch iamges shape:", images.shape)
        print("Batch masks shape:", masks.shape)
        break

    # fig, axs = plt.subplots(2, 2)
    # axs[0, 0].imshow((train_dataset_img.__getitem__(0)[1]))
    # axs[0, 1].imshow((train_dataset_img.__getitem__(1)[1]))
    # axs[1, 0].imshow((train_dataset_img.__getitem__(2)[1]))
    # axs[1, 1].imshow((train_dataset_img.__getitem__(3)[1]))

    img, mask = train_loader.dataset[0]
    

    print(f"Image : {img}, and Mask : {mask}")
    print(f"Size of the image : {torch.numel(mask)} and number of non zero values : {torch.numel(torch.nonzero(mask))}")
    #print(f"Maximum value in the image tensor : {torch.max(img)} and minimum value : {torch.min(img)} with {int(torch.Size(img)) - int(torch.count_nonzero(img))}")
    
    mask = mask.unsqueeze(0) * 255
    maskRGB = torch.concatenate([mask, mask, mask])
    maskRGB = maskRGB.to(torch.uint8)

    imgImgRGB = transforms.ToPILImage()(img)    
    imgMaskRGB = transforms.ToPILImage()(maskRGB)

    fig, axs = plt.subplots(2, 1)
    axs[0].imshow(imgMaskRGB)
    axs[1].imshow(imgImgRGB)
     

    plt.show(block=True)