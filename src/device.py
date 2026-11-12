import os
import platform
import torch

system = platform.system()

if system == 'Windows':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
elif system == 'Linux':
    device = 'cpu' #to be determined depending on what Linux uses
elif system == 'Darwin':
    device = 'mps' if torch.mps.is_available() else 'cpu'
