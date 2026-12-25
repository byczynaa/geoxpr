import torch
import torch.nn as nn

from torchvision.ops import nms, box_iou

#GO TO THIS SITE TO SEE AN IMPLEMENTATION : https://medium.com/@martinsmicheal198/implementing-faster-rcnn-from-scratch-in-pytorch-for-object-detection-part-one-0e06b9eb3938

class RPNHead(nn.Module):
    def __init__(self):
        return None

class RPN(nn.Module):
    #Receive a feature map from the ConvNeXt 

    def __init__(self, in_channels, mid_channels, image_shape, anchor_sizes, anchor_ratios, strides=[4, 8, 16, 32], min_size=10):
        super().__init__()
        self.anchor_sizes = anchor_sizes
        self.anchor_ratios = anchor_ratios
        self.num_anchor = len(self.anchor_sizes[0]) * len(self.anchor_ratios[0])

        self.conv = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)

        #classification head whose role is to affect a score to each anchor:
        #High score (foreground): the anchor is located on an instance and covers it accurately so we keep it
        #Low score (background): the anchor covers nothing or covers it inaccurately, we don't keep it
        #We keep 5-10% of the anchors which will be sent to the RoIAlign
        self.cls_layer = nn.Conv2d(mid_channels, self.num_anchor, kernel_size=1)
        #NOTE: here we chose mid->num_anchors which means that we'll be working with one logits only (the paper uses two, but it is the exact same thing: fg = 1 - bg)

        #regression head to predict four deltas (dx, dy, dw, dh) per anchor to shift it toward ground truth
        self.reg_layer = nn.Conv2d(mid_channels, self.num_anchor*4, kernel_size=1)

        #instancing the anchor generator
        self.anchor_generator = AnchorGenerator(sizes=self.anchor_sizes, ratios=self.anchor_ratios)

        self.strides = strides
        self.image_shape = image_shape
        self.min_size = min_size

    def apply_delta_to_anchor(self, delta, anchor):
        if len(anchor.shape)==2:
            anchor = anchor.unsqueeze(0)
        if len(delta.shape)==2:
            delta = delta.unsqueeze(0)
        
        img_w, img_h = self.image_shape

        widths = anchor[:, :, 2] - anchor[:, :, 0]
        heights= anchor[:, :, 3] - anchor[:, :, 1]
        ctr_x = anchor[:, :, 0] + 0.5 * widths
        ctr_y = anchor[:, :, 1] + 0.5 * heights
        dx, dy = delta[:, :, 0], delta[:, :, 1]
        dw, dh = delta[:, :, 2], delta[:, :, 3]

        #Clamping dw and dh to avoid exp(dw) = inf if dw gets high
        dw = dw.clamp(max=4)
        dh = dh.clamp(max=4)

        #Deriving the coordinates of the new box
        pred_ctr_x = ctr_x + dx * widths
        pred_ctr_y = ctr_y + dy * heights
        pred_w = torch.exp(dw) * widths
        pred_h = torch.exp(dh) * heights

        x1 = min(max(0, pred_ctr_x - 0.5 * pred_w), img_w)
        y1 = min(max(0, pred_ctr_y - 0.5 * pred_h), img_h)
        x2 = min(max(0, pred_ctr_x + 0.5 * pred_w), img_w)
        y2 = min(max(0, pred_ctr_y + 0.5 * pred_h), img_h)

        #Stacking the coordinates on last dimension to have a tensor of shape (B, n_anchors, 4)
        proposal_box = torch.stack([x1, y1, x2, y2], dim=-1)
        size_filter = (proposal_box[:, 3] - proposal_box[:, 1] > self.min_size) & (proposal_box[:, 2] - proposal_box[:, 0] > self.min_size)
        return 

    def apply_nms_to_images(self, rpn_cls, proposal_boxes):
        #Reminder:
        #-> the loss RPN is derived before calling apply_nms_to_images, thus the use of torch.no_grad() to avoid useless tracking and wasting computing time
        #-> rpn_cls: object-ness logits, useful for the classification loss and the deriving of the proposal scores
        #-> rpn_reg_delta: 4 shifts (dx, dy, dw, dh) predicted for each anchor, useful for the regression loss 
        final_anchor, final_rpn_cls, final_rpn_reg_delta, final_proposal, batch_index = [],[],[],[], []
        #Iterating through the batch to get the series of proposals of boxes for each image
        with torch.no_grad():
            for i in range(proposal_boxes.shape[0]):
                current_rpn_cls = rpn_cls[i]
                current_proposal_box = proposal_boxes[i]

                
                #Filtering the boxes that are smaller than the minimal size
                size_filter = (current_proposal_box[:, 3] - current_proposal_box[:, 1] > self.min_size) & (current_proposal_box[:, 3] - current_proposal_box[:, 1] > self.min_size)
                
                current_rpn_cls = current_rpn_cls[size_filter]
                current_proposal_box = current_proposal_box[size_filter]                    

                #Limiting the number of candidates that will be retained
                num_best_boxes = min(2000, current_proposal_box.shape[0]) 
                
                #Since we work with a single logit, we use sigmoid and not a softmax like the implementation
                #Deriving the object-ness score: estimated probability that the box contains an instance (foreground)  
                score = torch.sigmoid(current_rpn_cls)

                #Selecting the Region Of Interest
                topk_score, indices = score.topk(num_best_boxes)
                roi = current_proposal_box[indices]
                
                #Non-Maximum Suppression
                keep_indices = nms(roi, topk_score, iou_threshold=0.7)
                final_idx = indices[keep_indices[:1000]]
                k = final_idx.shape[0]

                final_proposal.append(current_proposal_box[final_idx])
                final_rpn_cls.append(current_rpn_cls[final_idx])
                batch_index.append(torch.full((k,),i, dtype= torch.long, device=proposal_boxes.device))

        return torch.cat(final_proposal, dim=0), torch.cat(batch_index, dim=0)

    def forward(self, x):
        feat = torch.relu(self.conv(x)) # (B,in_channels,7,7) -> (B,mid_channels,7,7)

        cls_logits = self.cls_layer(feat) # (B,mid_channels,7,7) -> (B,num_anchors*2,7,7)
        reg_layer = self.reg_layer(feat) # (B,mid_channels,7,7) -> (B,num_anchors*4,7,7)

        anchors = self.anchor_generator(x).unsqueeze(dim=0).expand(x.shape[0], -1, -1)
        rpn_cls = cls_logits.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 2)
        rpn_reg_delta = reg_layer.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 4)
        proposal_boxes = self.apply_delta_to_anchor(rpn_reg_delta, anchors)

        final_proposal, batch_index = self.apply_nms_to_images(rpn_cls, proposal_boxes)
        return final_proposal, batch_index
    
class AnchorGenerator(nn.Module):
    def __init__(
        self, 
        sizes=((32,), (64,), (128,), (256,)), 
        ratios=((0.5, 1.0, 2.0),)*4,
    ):
        super().__init__()

        self.sizes = sizes
        self.ratios = ratios 

    def generate_level_anchors(self, feature_map, image_shape, sizes, ratios):
        #Reminder: the structure of the feature map is (B, C, H, W)
        device = feature_map.device
        img_h, img_w = image_shape
        fm_h, fm_w = feature_map.shape[-2:]
        stride_h, stride_w = img_h / fm_h, img_w / fm_w
    
        #Generating the grids
        shift_x = torch.arange(fm_w, dtype=torch.float32, device=device)
        shift_y = torch.arange(fm_h, dtype=torch.float32, device=device)

        #Generating the coordinates of the centers from the grids
        cy, cx = torch.meshgrid(shift_y, shift_x, indexing='ij')
        cy = (cy.reshape(-1) + 0.5) * stride_h
        cx = (cx.reshape(-1) + 0.5) * stride_w

        sizes = torch.tensor(sizes, dtype=torch.float32, device=device)
        ratio = torch.tensor(ratios, dtype=torch.float32, device=device)

        #Here we unsqueeze the tensors to use broadcasting
        wx = (sizes.unsqueeze(1) * ratio.unsqueeze(0).sqrt()).reshape(-1)
        hy = (sizes.unsqueeze(1) / ratio.unsqueeze(0).sqrt()).reshape(-1)

        x1 = (cx.unsqueeze(1) - wx.unsqueeze(0)/2)
        y1 = (cy.unsqueeze(1) - hy.unsqueeze(0)/2)
        x2 = (cx.unsqueeze(1) + wx.unsqueeze(0)/2)
        y2 = (cy.unsqueeze(1) + hy.unsqueeze(0)/2)

        anchors = torch.stack([x1, y1, x2, y2], dim=-1)
        return anchors.reshape(-1, 4)

    def forward(self, feature_maps, image_shape):
        if len(feature_maps) != len(self.sizes):
            raise ValueError(f"Number of features maps {len(feature_maps)} must be equal to the number of anchors {len(self.sizes)}")

        anchors_per_level = [self.generate_level_anchors(fm, image_shape, sizes=self.sizes, ratios=self.ratios) for fm, sizes, ratios in zip(feature_maps, self.sizes, self.ratios)]

        return torch.cat(anchors_per_level, dim=0)

