import torch
import torch.nn as nn
import torch.nn.functional as F

class RoIAlign(nn.Module):
    def __init__(self, stride, output_size, sampling_ratio):
        super().__init__()

        self.stride = stride #ratio between the resolution of the image and the size of the feature map

        if isinstance(output_size, int):
            output_size = (output_size, output_size)

        self.output_size = output_size #number of bins returned to the head (7x7 for Box Head, 14x14 for Mask Head)
        self.sampling_ratio = sampling_ratio #number of points to take into account in each bin before deriving the mean 



    def forward(self, feature_map, regions):
        device = feature_map.device
        fm_h, fm_w = feature_map.shape[-2:]
        output_h, output_w = self.output_size
        output = torch.zeros(size=(feature_map.shape[0], feature_map.shape[1], output_h, output_w), dtype=feature_map.dtype, device=device) #output's shape: (B, C, H_out, W_out)

        #Making sure regions is not empty
        if regions.shape[0] == 0:
            return output

        batch_indexes, x1, y1, x2, y2 = torch.split(regions, 1, dim=1) #Shapes (N, 1)
        indexes = batch_indexes.squeeze(1).long() #Converting the batch indexes in integer (squeeze(1) because Shape (N, 1))

        #Projection of the box coordinates on the spatial scale of the feature map 
        x1, y1, x2, y2 = x1/self.stride, y1/self.stride, x2/self.stride, y2/self.stride

        #Here we're creating a grid in which we'll sample R (=sampling_ratio) values for each bin
        shift_x = torch.arange(self.sampling_ratio * output_w, dtype=torch.float32, device=device)
        shift_y = torch.arange(self.sampling_ratio * output_h, dtype=torch.float32, device=device)

        cy, cx = torch.meshgrid(shift_y, shift_x, indexing='ij')
        cx = (cx + 0.5)/(self.sampling_ratio * output_w)
        cy = (cy + 0.5)/(self.sampling_ratio * output_h)

        #Shape (N, 1) -> (N, 1, 1) to create the grid in one go
        x1, y1, x2, y2 = x1.unsqueeze(-1), y1.unsqueeze(-1), x2.unsqueeze(-1), y2.unsqueeze(-1)
        #Same: Shape (H_grid, W_grid) -> (1, H_grid, W_grid)
        cx, cy = cx.unsqueeze(0), cy.unsqueeze(0)

        #Projecting the grid inside the N ROIs
        #   For now cx and cy give values between (0,1)
        #   If we have x1=10.0, x2=18.0 for ROI 0 and cx=0.25, we want x_grid=12.0

        x_grid = x1 + cx * (x2 - x1)
        y_grid = y1 + cy * (y2 - y1)

        #F.grid_sample requires a normalization of the grid: 
        #   x_grid: [0, fm_w] -> [-1, 1]
        #   y_grid: [0, fm_h] -> [-1, 1]

        x_norm = 2 * x_grid / fm_w - 1
        y_norm = 2 * y_grid / fm_h - 1

        grid_norm = torch.stack([x_norm, y_norm], dim=-1)

        #For each (n, m) in grid[k] (the grid for an element of the batch):
        #F.grid_sample: 
        #   1. takes (x_norm, y_norm)
        #   2. finds its position in input[k]
        #   3. derives the bilinear weighted mean of its 4 neighbors

        for b in range(feature_map.shape[0]):
            mask = (indexes == b)
            if not mask.any():
                continue

            grid_b = grid_norm[mask]
            print(grid_b.shape[-1])
            fm_b = feature_map[b:b+1].expand(grid_b.shape[-1], -1, -1, -1)

            #Extracting the regions of interest from the grid
            extracted_regions = F.grid_sample(input=fm_b, grid=grid_b, mode="bilinear", padding_mode="zeros", align_corners=False)

            output[b] = F.avg_pool2d(extracted_regions, kernel_size=self.sampling_ratio, stride=self.sampling_ratio)

        return output