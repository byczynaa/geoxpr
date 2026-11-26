
import numpy as np

import torch

from PIL import Image



def image_to_tensor(image, add_batch_dim: bool = True) -> torch.Tensor:
    
    if isinstance(image, Image.Image):
        image = np.array(image)

    if isinstance(image, np.ndarray):
        tensor = torch.from_numpy(image)

    elif isinstance(image, torch.Tensor):
        tensor = image.detach().clone()
    
    else:
        raise TypeError(f"Type is not supported : {type(image)}")

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)

    elif tensor.ndim == 3:
        if tensor.shape[-1] in (1, 3, 4) and tensor.shape[0] not in (1, 3, 4):
            tensor = tensor.permute(2, 0, 1)

    elif tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError(f"For a single image (N, C, H, W), N must be equal to 1 (here N is: {tensor.shape[0]})")
    
        if tensor.shape[-1] in (1, 3, 4) and tensor.shape[1] not in (1, 3, 4):
            tensor = tensor.permute(0, 3, 1, 2)
    
        if not add_batch_dim:
            tensor = tensor.squeeze(0)
    else:
        raise ValueError(f"Number of dimension is not supported : {tensor.ndim}")
    
    if add_batch_dim and tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    return tensor.float()


def tensor_to_image(tensor: torch.Tensor, mean=None, std=None) -> np.ndarray:

    if isinstance(tensor, np.ndarray):
        img = tensor.copy()
    
    elif isinstance(tensor, torch.Tensor):
        img = tensor.detach().cpu().float().numpy()
    
    else:
        raise TypeError(f"Type is not supported : {type(tensor)}")
    
    if img.ndim == 4:
        if img.shape[0] != 1:
            raise ValueError(f"For a single image (N, C, H, W), N must be equal to 1 (here N is: {img.shape}")
        img = img.squeeze(0)
    
    
    if img.ndim == 3 and img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
        img = np.transpose(img, (1, 2, 0))
    
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img.squeeze(-1)
    
    if img.ndim == 3 and img.shape[-1] == 3:
        if mean is not None and std is not None:
            mean = np.array(mean, dtype=np.float32)
            std = np.array(std, dtype=np.float32)
            img = img * std + mean
    
        elif img.min() < 0 or img.max() > 1.0:
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    
        img = np.clip(img, 0.0, 1.0)
    return img