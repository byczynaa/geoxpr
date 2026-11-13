

import albumentations as A

class RGBToBinary: 
#here we will be defining custom transforms to convert the RGB mask into binary tensors
    def __call__(self, image):
        tensor = image.sum(dim=0)
        tensor = (tensor > 1.5).long()
        return tensor

class transformGeometric:
    def __init__(self, config):
        self.config = config
        self.img_size = config["augmentation"]["crop_size"]
        self.p_horizontal_flip = config["augmentation"]["p_horizontal_flip"]
        self.transform = A.Compose([   
            A.RandomResizedCrop(size=(self.img_size, self.img_size)), 
            A.HorizontalFlip(p=self.p_horizontal_flip),
        ])

    def __call__(self):
        return self.transform


transformImage = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), #default values
            A.ToTensorV2(),
        ])

transformMask = A.Compose([
            A.ToTensorV2(),
        ])


