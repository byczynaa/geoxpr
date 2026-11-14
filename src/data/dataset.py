from datasets import load_dataset
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch
import matplotlib.pyplot as plt

from configs.device import device
from configs.config import load_config

from transforms.augmentations import transformGeometric, transformImage, transformMask, RGBToBinary

config = load_config()


class OAMTCDDataset(Dataset):

    def __init__(self, split="train", transformGeometric=None, transformImage=None, transformMask=None):

        self.dataset = load_dataset("restor/tcd", split=split)
        self.transformGeometric = transformGeometric
        self.transformImage = transformImage
        self.transformMask = transformMask

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        image_np = item["image"]
        mask_np = item["annotation"]

        augmented = self.transformGeometric(image=image_np, mask=mask_np)
        image, mask = augmented['image'], augmented['mask']
        
        image_tensor = self.transformImage(image)
        mask_tensor = self.transformMask(mask)

        rgbToBinary = RGBToBinary()
        mask_tensor = rgbToBinary(mask_tensor)

        return image_tensor, mask_tensor       

train_dataset = OAMTCDDataset(split="train", transformGeometric=transformGeometric, transformImage=transformImage, transformMask=transformMask)
train_dataset_img = OAMTCDDataset(split="train")
train_loader = DataLoader(
    train_dataset, batch_size=1, shuffle=True, num_workers=2
)

if __name__ == "__main__":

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