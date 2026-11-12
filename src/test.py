import torch

tensor = torch.rand(3, 256, 256)
tensor = tensor.squeeze(0)
tensor = tensor.sum(dim=0)
#tensor = tensor.transpose(tensor, 1, 2, 0)
tensor = tensor // 1
print(tensor)
print(tensor.shape)
tensor = tensor.squeeze(0)
print(tensor)
print(tensor.shape)