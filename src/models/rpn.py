import torch
import torch.nn as nn


#GO TO THIS SITE TO SEE AN IMPLEMENTATION : https://medium.com/@martinsmicheal198/implementing-faster-rcnn-from-scratch-in-pytorch-for-object-detection-part-one-0e06b9eb3938

class RPNHead(nn.Module):
    def __init__(self):
        return self




class RPN(nn.Module):
    #Receive a feature map from the ConvNeXt 

    def __init__(self, in_channels, mid_channels, image_shape, num_anchors=3, strides=[4, 8, 16, 32]):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)

        #classification head whose role is to affect a score to each anchor:
        #High score (foreground): the anchor is located on an instance and covers it accurately so we keep it
        #Low score (background): the anchor covers nothing or covers it inaccurately, we don't keep it
        #We keep 5-10% of the anchors which will be sent to the RoIAlign
        self.cls_layer = nn.Conv2d(mid_channels, num_anchors*2, kernel_size=1)

        #regression head to predict four deltas (dx, dy, dw, dh) per anchor to shift it toward ground truth
        self.reg_layer = nn.Conv2d(mid_channels, num_anchors*4, kernel_size=1)
        self.strides = strides
        self.image_shape = image_shape


class AnchorGenerator(nn.Module):
    def __init__(
        self, 
        sizes=((32,), (64,), (128,), (256,)), 
        ratios=((0.5, 1.0, 2.0),)*4,
    ):
        super().__init__()

        self.sizes = sizes
        self.ratios = ratios 

    def generate_level_anchors(self, feature_map, image_shape, anchor_sizes, ratios):
        #Reminder: the structure of the feature map is (B, C, H, W)
        device = feature_map.device
        img_h, img_w = image_shape
        fm_h, fm_w = feature_map.shape[-2:]
        stride_h, stride_w = img_h / fm_h, img_w / fm_w
    
        shift_x = torch.arange(fm_w, dtype=torch.float32, device=device)
        shift_y = torch.arange(fm_h, dtype=torch.float32, device=device)

        cy, cx = torch.meshgrid(shift_y, shift_x, indexing='ij')
        cy = (cy.reshape(-1) + 0.5) * stride_h
        cx = (cx.reshape(-1) + 0.5) * stride_w

        size = torch.tensor(anchor_sizes, dtype=torch.float32, device=device)
        ratio = torch.tensor(ratios, dtype=torch.float32, device=device)

        #Here we unsqueeze the tensors to use broadcasting
        wx = (anchor_sizes.unsqueeze(1) * ratio.unsqueeze(0).sqrt()).reshape(-1)
        hy = (anchor_sizes.unsqueeze(1) / ratio.unsqueeze(0).sqrt()).reshape(-1)

        x1 = (cx.unsqueeze(1) - wx.unsqueeze(0)/2)
        y1 = (cy.unsqueeze(1) - hy.unsqueeze(0)/2)
        x2 = (cx.unsqueeze(1) + wx.unsqueeze(0)/2)
        y2 = (cy.unsqueeze(1) + hy.unsqueeze(0)/2)

        anchors = torch.stack([x1, y1, x2, y2], dim=-1)
        return anchors.reshape(-1, 4)

    def forward(self, feature_maps, image_shape):
        if len(feature_maps) != len(self.anchor_sizes):
            raise ValueError(f"Number of features maps {len(feature_maps)} must be equal to the number of anchors {len(self.sizes)}")

        anchors_per_level = [self._generate_level_anchors(fm, image_shape) for fm, sizes, ratios in zip(feature_maps, self.sizes, self.ratios)]

        return torch.cat(anchors_per_level, dim=0)

    def apply_delta_to_anchor(self, delta, anchor):
        widths = anchor[:, :, 2] - anchor[:, :, 0]
        heights= anchor[:, :, 3] - anchor[:, : 1]
        ctr_x = anchor[:, :, 0] + 0.5 * widths
        ctr_y = anchor[:, :, 1] + 0,5 * heights
        dx, dy = delta[:, :, 0], delta[:, :, 1]
        dw, dh = delta[:, :, 2], delta[:, :, 3]

        #Clamping dw and dh to avoid exp(dw) = inf if dw gets high
        dw = dw.clamp(max=4)
        dh = dh.clamp(max=4)

        pred_ctr_x = ctr_x + dx * widths
        pred_ctr_y = ctr_y + dy * heights
        pred_w = torch.exp(dw) * widths
        pred_h = torch.exp(dh) * heights

        x1 = pred_ctr_x - 0.5 * pred_w
        y1 = pred_ctr_y - 0.5 * pred_h
        x2 = pred_ctr_x + 0.5 * pred_w
        y2 = pred_ctr_y + 0.5 * pred_h

        return torch.stack([x1, y1, x2, y2], dim=-1)