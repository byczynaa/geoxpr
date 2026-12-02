import pathlib

from torch.utils.data import DataLoader

import rasterio

from datasets_custom.tcd_dataset import OAMTCDDataset
from transforms.augmentations import transformGeometric, transformGraphic, transformMask, transformEval

def load_image(path):
    with rasterio.open(path) as image:
        print(type(image))

def build_dataloader(config):

    mode = config["training"]["train"]

    
    dataset = OAMTCDDataset(
        config=config,
        transformGeometric=transformGeometric,
        transformGraphic=transformGraphic if mode else transformEval,
        transformMask=transformMask,
    )

    if config["mode"] == "training":
        shuffle = config["training"]["shuffle"]
    elif config["mode"] == "evaluation":
        shuffle = config["evaluation"]["shuffle"]

    dataloader = DataLoader(
        dataset,
        batch_size=config["dataset"]["batch_size"],
        shuffle=shuffle,
        num_workers=config["dataset"]["num_workers"],
    )

    return dataloader
     

def get_image_and_mask_from_dataloader(config, dataloader: DataLoader, indexes: list) -> tuple:

    list_images = []

    if any(indexes) >= len(dataloader.dataset):
            raise IndexError(f"Max index value is : {len(dataloader)-1}")
    
    try:
        has_mask = config["data"]["dataset"]["has_mask"]
        data_type = config["data"]["dataset"]["data_type"]
        data_keys = config["data"]["dataset"]["data_keys"]
    except:
        raise KeyError(f"Please provide a configuration for the dataloader, make sure to define parameters 'has_mask', 'data_type' and 'data_ordering'")

    if has_mask:
        try:
            image_key = data_keys["image"]
            mask_key = data_keys["mask"]
        except:
            raise KeyError(f"data_keys must have keys 'image' and 'mask'")
        
        for idx in indexes:
            image, mask = dataloader.dataset.__getitem__(idx)
            list_images.append({"image":image, "mask":mask})
        
        return list_images, has_mask

    elif not data_keys:
        for idx in indexes:
            element = dataloader.dataset.__getitem__(idx)
            list_images.append({"image":element})
        
        return list_images, has_mask
    
    else:
        try:
            image_key = data_keys["image"]
        except:
            raise KeyError(f"data_keys must have keys 'image' and 'mask'")
        
        for idx in indexes:
            element = dataloader.dataset.__getitem__(idx)
            list_images.append({"image":element[image_key]})

        return list_images, has_mask


#def get_image_and_mask_from_folder(path: str) -> list:

    
    