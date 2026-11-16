import albumentations as A


class RGBToBinary: 
#here we will be defining custom transforms to convert the RGB mask into binary tensors
    def __call__(self, image):
        tensor = image.sum(dim=0)
        tensor = (tensor > 1.5).long()
        return tensor

def transformGeometric(config):
    print(config["data"]["img_size"])
    img_height, img_width = config["data"]["img_size"]
    p_horizontal_flip = config["augmentation"]["p_horizontal_flip"]
    

    return A.Compose([   
            A.RandomResizedCrop(size=(img_height, img_width)), 
            A.HorizontalFlip(p=p_horizontal_flip),            
        ])

def transformGraphic(config):
    p_brightness_contrast = config["augmentation"]["p_brightness_contrast"]

    return A.Compose([
        A.RandomBrightnessContrast(p=p_brightness_contrast),
        #A.GaussNoise(std_range=(0.1, 0.2), p=0.2),
        #A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), #default values
        A.ToTensorV2(),
    ])

def transformMask(config):
    return A.Compose([
        A.ToTensorV2(),
    ])


