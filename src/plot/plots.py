import matplotlib.pyplot as plt

from torchvision.transforms import ToPILImage
from torch.utils.data import DataLoader

def plot_image(dataloader: DataLoader, idx: int):

    img, mask = dataloader.dataset.__getitem__(idx)
    print(mask.shape)
    tpi = ToPILImage()
    img, mask = tpi(img)["image"], tpi(mask)
    
    print(f"Types de l'image : {type(img)}, et du masque {type(mask)}")
    fig, axs = plt.subplots(1, 2)
    axs[0].imshow(img)
    axs[1].imshow(mask)

    plt.show()