"""
Prototype Replay mechanism for Faster RCNN incremental learning.
Adapted from YOLO version in ultralytics/engine/antiforget.py
"""
import torch
import torch.nn.functional as F


def restore_prototypes(prototypes, pad_mask, device):
    """
    Restore padded prototypes back to 5x5 feature maps and compute offsets.
    EXACTLY following YOLO's implementation.
    
    Args:
        prototypes (Tensor): Tensor of shape (N, C, 5, 5) containing prototype features.
        pad_mask (Tensor): Tensor of shape (N, 5, 5) indicating valid (1) and padded (0) regions.
        device: Device to use.
    
    Returns:
        Tuple[Tensor, Tensor, Tensor]: Restored prototypes (N, C, 5, 5), offset_y (N,), offset_x (N,)
    """
    num_prototypes = prototypes.shape[0]
    in_channels = prototypes.shape[1]
    
    restored_prototypes = torch.zeros([num_prototypes, in_channels, 5, 5], device=device)
    offset_y_batch = torch.zeros([num_prototypes], device=device, dtype=torch.long)
    offset_x_batch = torch.zeros([num_prototypes], device=device, dtype=torch.long)
    
    for k in range(num_prototypes):
        mask = pad_mask[k]  # [5, 5], 1=original, 0=padded
        proto = prototypes[k]  # [in_channels, 5, 5]
        
        # Find the valid region (original region) bounds in pad_mask
        valid_rows = torch.where(mask.sum(dim=1) > 0)[0]
        valid_cols = torch.where(mask.sum(dim=0) > 0)[0]
        
        if len(valid_rows) > 0 and len(valid_cols) > 0:
            # Get valid region bounds in pad_mask coordinates
            mask_h_start, mask_h_end = valid_rows[0].item(), valid_rows[-1].item() + 1
            mask_w_start, mask_w_end = valid_cols[0].item(), valid_cols[-1].item() + 1
            
            # Extract valid region from prototype (this is the original feature map region)
            valid_proto = proto[:, mask_h_start:mask_h_end, mask_w_start:mask_w_end]  # [in_channels, H', W']
            
            # Calculate restore offsets
            offset_y = (0 - mask_h_start) + (5 - mask_h_end)
            offset_x = (0 - mask_w_start) + (5 - mask_w_end)
            
            offset_y_batch[k] = offset_y
            offset_x_batch[k] = offset_x
            
            # Place valid region at the offset position in restored feature map
            restored_h_start = mask_h_start + offset_y
            restored_w_start = mask_w_start + offset_x
            restored_h_end = mask_h_end + offset_y
            restored_w_end = mask_w_end + offset_x
            
            # Place the valid region at the corresponding position
            restored_prototypes[k, :, restored_h_start:restored_h_end, restored_w_start:restored_w_end] = valid_proto
    
    return restored_prototypes, offset_y_batch, offset_x_batch


class PrototypeReplayLoss:
    """
    Prototype Replay loss for Faster RCNN.
    Computes classification and regression losses by replaying stored prototypes.
    """
    def __init__(self, model, base_model, prototypes, device, use_base_model=True):
        """
        Args:
            model: Current model (FasterRCNNIncremental)
            base_model: Base model from previous task (for supervision)
            prototypes: List of prototype tensors [num_prototypes, feat_dim + pad_mask_dim]
            device: Device to use
            use_base_model: If True, use base_model output as supervision; else use prototype's built-in supervision
        """
        self.model = model
        self.base_model = base_model
        self.prototypes = prototypes
        self.device = device
        self.use_base_model = use_base_model
        
        # Move prototypes to device
        if isinstance(prototypes, list):
            self.prototypes = [p.to(device) if p is not None else None for p in prototypes]
        else:
            self.prototypes = [prototypes.to(device)]
        
        # Freeze prototypes
        for p in self.prototypes:
            if p is not None:
                p.requires_grad_(False)
    
    def compute_proto_replay_loss(self):
        """
        Compute prototype replay classification and regression losses.
        EXACTLY following YOLO's implementation in antiforget.py.
        
        Returns:
            Tuple[Tensor, Tensor]: (cls_loss_proto, reg_loss_proto)
        """
        self.model.eval()  # Set to eval mode for feature extraction
        
        cls_loss_proto = 0.0
        reg_loss_proto = 0.0
        
        # For Faster RCNN, we only have one "layer" (ROI Head), similar to YOLO's detect.nl layers
        if len(self.prototypes) == 0 or all(p is None for p in self.prototypes):
            return torch.tensor(0.0, device=self.device), torch.tensor(0.0, device=self.device)
        
        # Process each "layer" (for Faster RCNN, we only have one layer)
        for lid in range(len(self.prototypes)):
            if self.prototypes[lid] is None or torch.numel(self.prototypes[lid]) == 0:
                continue
            
            proto_tensor = self.prototypes[lid]
            
            # Parse prototype tensor EXACTLY as YOLO does:
            # Format: [Feat(C*5*5) | Reg(4*reg_max) | Cls(nc) | Mask(25)]
            # For Faster RCNN: [Feat(C*5*5) | Reg(num_classes*4) | Cls(num_classes) | Mask(25)]
            num_classes = self.model.num_classes
            mask_dim = 25
            cls_dim = num_classes
            reg_dim = num_classes * 4
            feat_dim = proto_tensor.shape[1] - mask_dim - cls_dim - reg_dim
            in_channels = feat_dim // 25  # C*5*5 / 25 = C
            
            # Extract components EXACTLY as YOLO does
            pad_mask = proto_tensor[:, in_channels * 5 * 5 + reg_dim + cls_dim:].reshape(-1, 5, 5)
            prototypes = proto_tensor[:, :in_channels * 5 * 5].reshape(-1, in_channels, 5, 5)
            num_prototypes = prototypes.shape[0]
            
            # Restore prototypes EXACTLY as YOLO does
            prototypes, offset_y_batch, offset_x_batch = restore_prototypes(prototypes, pad_mask, self.device)
            
            # For Faster RCNN, box_predictor is FC layer, not conv layer like YOLO
            # YOLO does: reg_out = reg[lid](prototypes) and cls_out = cls[lid](prototypes)
            # We need to adapt: use adaptive pooling then FC
            box_predictor = self.model.model.roi_heads.box_predictor
            roi_features = F.adaptive_avg_pool2d(prototypes, (1, 1)).flatten(1)  # [num_prototypes, C]
            cls_out = box_predictor.cls_score(roi_features)  # [num_prototypes, num_classes]
            reg_out = box_predictor.bbox_pred(roi_features)  # [num_prototypes, num_classes * 4]
            
            # YOLO uses: y_positions = offset_y_batch + 2, x_positions = offset_x_batch + 2
            # Then extracts from conv output: reg_out[i, :, y_positions[i], x_positions[i]]
            # For Faster RCNN, we already have the output directly from FC layer
            # So we use cls_out and reg_out directly (no spatial extraction needed)
            
            if self.use_base_model and self.base_model is not None:
                # EXACTLY as YOLO does: use base_model output as supervision
                with torch.no_grad():
                    base_roi_features = F.adaptive_avg_pool2d(prototypes, (1, 1)).flatten(1)
                    base_cls_out = self.base_model.model.roi_heads.box_predictor.cls_score(base_roi_features)
                    base_reg_out = self.base_model.model.roi_heads.box_predictor.bbox_pred(base_roi_features)
                    
                    reg_supervision = base_reg_out  # [num_prototypes, num_classes * 4]
                    cls_supervision = base_cls_out  # [num_prototypes, num_classes]
            else:
                # EXACTLY as YOLO does: use prototype's built-in supervision
                reg_supervision = proto_tensor[:, in_channels * 5 * 5 : in_channels * 5 * 5 + reg_dim]
                cls_supervision = proto_tensor[:, in_channels * 5 * 5 + reg_dim : in_channels * 5 * 5 + reg_dim + cls_dim]
            
            # Classification loss EXACTLY as YOLO does
            cls_loss_proto += (F.binary_cross_entropy_with_logits(cls_out, cls_supervision.sigmoid()) -
                             F.binary_cross_entropy_with_logits(cls_supervision, cls_supervision.sigmoid()))
            
            # Regression loss: YOLO uses F.cross_entropy with reg_max (discrete)
            # For Faster RCNN, regression is continuous, so we use smooth_l1_loss
            # This is the only architectural adaptation needed
            reg_loss_proto += F.smooth_l1_loss(reg_out, reg_supervision)
        
        # Normalize EXACTLY as YOLO does
        total_prototypes = sum([self.prototypes[lid].shape[0] if self.prototypes[lid] is not None else 0 
                               for lid in range(len(self.prototypes))])
        if total_prototypes > 0:
            cls_loss_proto = cls_loss_proto / total_prototypes
            reg_loss_proto = reg_loss_proto / total_prototypes
        
        self.model.train()  # Set back to train mode
        
        return cls_loss_proto, reg_loss_proto

