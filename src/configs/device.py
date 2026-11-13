import os
import platform
import torch

system = platform.system()

device = 'cpu'

if system == 'Windows' and torch.cuda.is_available():
    device = 'cuda'
elif system == 'Linux':
    device = 'cpu' #to be determined depending on what Linux uses
elif system == 'Darwin' and torch.mps.is_available():
    device = 'mps'