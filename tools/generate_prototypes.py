#!/usr/bin/env python3
"""
Generate prototypes for Prototype Replay (PRoRP) mechanism for Faster RCNN.

This script generates prototypes by:
1. Loading a trained Faster RCNN model and dataset
2. For each training image, performing forward pass to get backbone features
3. For each ground truth bbox, collecting feature patches from backbone feature maps
4. Using K-means clustering to select representative prototypes
5. Saving prototypes

Adapted from YOLO version to Faster RCNN architecture.
"""
import argparse
import os
import sys
from pathlib import Path
import cv2
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import FasterRCNNIncremental
from datasets import build_voc_dataset, build_coco_dataset
from utils import load_config


def run_kmeans(features, k, max_iters=100):
    """
    Select k representative prototypes using K-Means clustering (Using cosine distance).
    
    Args:
        features (torch.Tensor): Feature matrix [n, dim].
        k (int): Number of prototypes to select.
        max_iters (int): Maximum iterations. Default: 100.
    
    Returns:
        torch.Tensor: Indices of k prototypes closest to cluster centroids [k].
    """
    # Normalize for cosine distance-based clustering
    features = F.normalize(features, dim=1)
    n, dim = features.shape
    
    if n <= k:
        return torch.arange(n, device=features.device)
    
    # Random initialization
    centers = features[torch.randperm(n, device=features.device)[:k]]
    
    # K-Means iteration
    for _ in range(max_iters):
        # E-step: assign to nearest center
        dists = torch.cdist(features, centers)
        labels = dists.argmin(dim=1)
        
        # M-step: update centers
        new_centers = torch.stack([
            features[labels == i].mean(0) if (labels == i).any() else centers[i]
            for i in range(k)
        ])
        
        # Check convergence
        if torch.norm(new_centers - centers) < 1e-4:
            break
        centers = new_centers
    
    # Return actual data points closest to centroids
    dists_to_centers = torch.cdist(features, centers)
    return dists_to_centers.argmin(dim=0)


def bbox_iou(box1, box2, xywh=True):
    """Calculate IoU between boxes."""
    if xywh:
        # Convert xywh to xyxy
        box1_xyxy = box1.clone()
        box1_xyxy[:, 0] = box1[:, 0] - box1[:, 2] / 2
        box1_xyxy[:, 1] = box1[:, 1] - box1[:, 3] / 2
        box1_xyxy[:, 2] = box1[:, 0] + box1[:, 2] / 2
        box1_xyxy[:, 3] = box1[:, 1] + box1[:, 3] / 2
        
        box2_xyxy = box2.clone()
        box2_xyxy[:, 0] = box2[:, 0] - box2[:, 2] / 2
        box2_xyxy[:, 1] = box2[:, 1] - box2[:, 3] / 2
        box2_xyxy[:, 2] = box2[:, 0] + box2[:, 2] / 2
        box2_xyxy[:, 3] = box2[:, 1] + box2[:, 3] / 2
    else:
        box1_xyxy = box1
        box2_xyxy = box2
    
    # Calculate intersection
    inter_x1 = torch.max(box1_xyxy[:, 0:1], box2_xyxy[:, 0:1].t())
    inter_y1 = torch.max(box1_xyxy[:, 1:2], box2_xyxy[:, 1:2].t())
    inter_x2 = torch.min(box1_xyxy[:, 2:3], box2_xyxy[:, 2:3].t())
    inter_y2 = torch.min(box1_xyxy[:, 3:4], box2_xyxy[:, 3:4].t())
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    
    # Calculate union
    box1_area = (box1_xyxy[:, 2] - box1_xyxy[:, 0]) * (box1_xyxy[:, 3] - box1_xyxy[:, 1])
    box2_area = (box2_xyxy[:, 2] - box2_xyxy[:, 0]) * (box2_xyxy[:, 3] - box2_xyxy[:, 1])
    union_area = box1_area.unsqueeze(1) + box2_area.unsqueeze(0) - inter_area
    
    # Calculate IoU
    iou = inter_area / (union_area + 1e-7)
    return iou


def extract_patches_from_feature_map(feat, gt_bbox_px, gt_cls, img_size, iou_threshold=0.5):
    """
    Extract 5x5 feature patches from backbone feature map that match GT.
    
    Args:
        feat: Backbone feature map [B, C, H, W]
        gt_bbox_px: GT bboxes in pixel coordinates [num_gt, 4] (xyxy format)
        gt_cls: GT class labels [num_gt]
        img_size: Original image size (h, w)
        iou_threshold: IoU threshold for matching
    
    Returns:
        List of (patch, cls, meta) tuples
    """
    B, C, H, W = feat.shape
    patches = []
    
    # Scale GT bboxes to feature map size
    scale_h = H / img_size[0]
    scale_w = W / img_size[1]
    
    gt_bbox_feat = gt_bbox_px.clone()
    gt_bbox_feat[:, 0] *= scale_w  # x1
    gt_bbox_feat[:, 1] *= scale_h  # y1
    gt_bbox_feat[:, 2] *= scale_w  # x2
    gt_bbox_feat[:, 3] *= scale_h  # y2
    
    # Convert to center format for easier matching
    gt_bbox_center = torch.zeros_like(gt_bbox_feat)
    gt_bbox_center[:, 0] = (gt_bbox_feat[:, 0] + gt_bbox_feat[:, 2]) / 2  # cx
    gt_bbox_center[:, 1] = (gt_bbox_feat[:, 1] + gt_bbox_feat[:, 3]) / 2  # cy
    gt_bbox_center[:, 2] = gt_bbox_feat[:, 2] - gt_bbox_feat[:, 0]  # w
    gt_bbox_center[:, 3] = gt_bbox_feat[:, 3] - gt_bbox_feat[:, 1]  # h
    
    # Pad feature map for 5x5 patches
    feat_padded = F.pad(feat, (2, 2, 2, 2), mode='constant', value=0)
    
    # Generate candidate positions (center of each spatial location)
    y_coords = torch.arange(H, device=feat.device, dtype=torch.float32)
    x_coords = torch.arange(W, device=feat.device, dtype=torch.float32)
    y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
    
    # Create candidate bboxes (5x5 patches centered at each location)
    candidate_centers = torch.stack([x_grid.flatten(), y_grid.flatten()], dim=1)  # [H*W, 2]
    candidate_bboxes = torch.zeros(H * W, 4, device=feat.device)
    candidate_bboxes[:, 0] = candidate_centers[:, 0]  # cx
    candidate_bboxes[:, 1] = candidate_centers[:, 1]  # cy
    candidate_bboxes[:, 2] = 5.0  # w
    candidate_bboxes[:, 3] = 5.0  # h
    
    # Calculate IoU between candidates and GT
    ious = bbox_iou(gt_bbox_center, candidate_bboxes, xywh=True)  # [num_gt, H*W]
    ious = torch.nan_to_num(ious).clamp(0, 1)
    
    # Extract patches for GT bboxes with IoU > threshold
    for gt_idx in range(len(gt_bbox_px)):
        best_candidate_idx = ious[gt_idx].argmax()
        max_iou = ious[gt_idx, best_candidate_idx]
        
        if max_iou > iou_threshold:
            y_idx = best_candidate_idx // W
            x_idx = best_candidate_idx % W
            
            # Extract 5x5 patch (accounting for padding)
            patch = feat_padded[0, :, y_idx:y_idx+5, x_idx:x_idx+5]  # [C, 5, 5]
            
            # Create pad mask (all 1s for now, as we're extracting from valid region)
            pad_mask = torch.ones(5, 5, device=feat.device)
            
            patches.append({
                'patch': patch.flatten(),  # [C*5*5]
                'cls': gt_cls[gt_idx],
                'meta': {
                    'y': y_idx.item(),
                    'x': x_idx.item(),
                    'iou': max_iou.item(),
                    'bbox_gt': gt_bbox_px[gt_idx].cpu().numpy(),
                },
                'pad_mask': pad_mask.flatten()  # [25]
            })
    
    return patches


def generate_prototypes(args):
    """Generate prototypes from trained model."""
    # Load config
    config = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print(f"Loading model from {args.model}...")
    checkpoint = torch.load(args.model, map_location=device)
    
    model = FasterRCNNIncremental(
        num_classes=config['model']['num_classes'],
        backbone=config['model']['backbone'],
        pretrained=False,
        pretrained_path=config['model'].get('pretrained_path', None),
        min_size=config['model'].get('min_size', 800),
        max_size=config['model'].get('max_size', 1333)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    
    # Build dataset
    dataset_name = config['dataset']['name']
    task_id = args.task_id if hasattr(args, 'task_id') else 0
    
    if dataset_name == 'voc':
        train_dataset = build_voc_dataset(config, task_id, is_train=True, cumulative=False)
    elif dataset_name == 'coco':
        train_dataset = build_coco_dataset(config, task_id, is_train=True, cumulative=False)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    # Hook to capture ROI features and box predictor outputs
    # Following YOLO's approach: capture features before detection head and outputs after
    captured_roi_features = []
    captured_cls_outputs = []
    captured_reg_outputs = []
    
    def roi_pooler_hook(module, input, output):
        # ROI pooling output: [num_rois, C, 7, 7]
        captured_roi_features.append(output.detach())
    
    def box_predictor_hook(module, input, output):
        # Box predictor receives ROI features and outputs cls_score and bbox_pred
        # We need to capture both the input (ROI features) and outputs
        pass
    
    # Register hook on ROI pooler
    roi_pooler_handle = model.model.roi_heads.box_roi_pool.register_forward_hook(roi_pooler_hook)
    
    # Hook box predictor to capture outputs
    original_box_predictor_forward = model.model.roi_heads.box_predictor.forward
    
    def box_predictor_forward_wrapper(features):
        # features: [num_rois, in_features]
        cls_score, bbox_pred = original_box_predictor_forward(features)
        captured_cls_outputs.append(cls_score.detach())
        captured_reg_outputs.append(bbox_pred.detach())
        return cls_score, bbox_pred
    
    model.model.roi_heads.box_predictor.forward = box_predictor_forward_wrapper
    
    # Collect prototypes
    collector = [[] for _ in range(config['model']['num_classes'])]
    
    print("Collecting prototypes...")
    for idx in tqdm(range(len(train_dataset))):
        img, target = train_dataset[idx]
        
        if len(target['boxes']) == 0:
            continue
        
        captured_roi_features.clear()
        captured_cls_outputs.clear()
        captured_reg_outputs.clear()
        
        # Forward pass with targets to get ROI features
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            targets = [{
                'boxes': target['boxes'].to(device),
                'labels': target['labels'].to(device)
            }]
            _ = model.model(img_tensor, targets)
        
        if len(captured_roi_features) == 0 or len(captured_cls_outputs) == 0:
            continue
        
        roi_features = captured_roi_features[0]  # [num_rois, C, 7, 7]
        cls_outputs = captured_cls_outputs[0]  # [num_rois, num_classes]
        reg_outputs = captured_reg_outputs[0]  # [num_rois, num_classes * 4]
        
        boxes = target['boxes'].to(device)  # [num_gt, 4] (xyxy)
        labels = target['labels'].to(device)  # [num_gt]
        
        # Extract 5x5 patches from 7x7 ROI features (center crop, matching YOLO's 5x5 approach)
        num_rois = roi_features.shape[0]
        if num_rois > 0:
            # Center crop 5x5 from 7x7: [num_rois, C, 7, 7] -> [num_rois, C, 5, 5]
            patches_5x5 = roi_features[:, :, 1:6, 1:6]  # Center 5x5 region
            pad_mask = torch.ones(num_rois, 5, 5, device=device)  # All valid (center crop)
            
            # Match ROI features to GT boxes
            # Get predicted class for each ROI
            pred_classes = cls_outputs.argmax(dim=1)  # [num_rois]
            pred_scores = cls_outputs.softmax(dim=1).max(dim=1)[0]  # [num_rois]
            
            # For each GT box, find best matching ROI
            num_gt = len(boxes)
            for gt_idx in range(num_gt):
                gt_label = labels[gt_idx].item()
                
                # Find ROIs with matching class and high confidence
                matching_mask = (pred_classes == gt_label) & (pred_scores > 0.5)
                matching_indices = torch.where(matching_mask)[0]
                
                if len(matching_indices) > 0:
                    # Use the highest confidence ROI
                    best_roi_idx = matching_indices[pred_scores[matching_indices].argmax()]
                else:
                    # If no match, skip this GT (following YOLO's approach of requiring correct classification)
                    continue
                
                patch = patches_5x5[best_roi_idx].flatten()  # [C*5*5]
                cls_out = cls_outputs[best_roi_idx]  # [num_classes]
                reg_out = reg_outputs[best_roi_idx]  # [num_classes * 4]
                mask = pad_mask[best_roi_idx].flatten()  # [25]
                
                # Combine: [Feat(C*5*5) | Reg(num_classes*4) | Cls(num_classes) | Mask(25)]
                # EXACTLY matching YOLO format: [Feat(25C) | Reg | Cls | Mask(25)]
                combined = torch.cat([patch, reg_out, cls_out, mask], dim=0)
                
                cls_idx = gt_label
                if cls_idx < len(collector):
                    collector[cls_idx].append({
                        'combined': combined,
                        'meta': {
                            'img_idx': idx,
                            'roi_idx': best_roi_idx.item(),
                            'bbox_gt': boxes[gt_idx].cpu().numpy(),
                        }
                    })
    
    # Restore original forward method and remove hooks
    model.model.roi_heads.box_predictor.forward = original_box_predictor_forward
    roi_pooler_handle.remove()
    
    # K-means clustering and save
    print("Clustering prototypes...")
    final_prototypes = []
    final_metas = []
    
    for cls_idx in range(config['model']['num_classes']):
        items = collector[cls_idx]
        if not items:
            continue
        
        # Extract combined tensors
        combined_tensors = torch.stack([item['combined'] for item in items])
        
        # Extract feature part for K-means (only use features for clustering, EXACTLY as YOLO does)
        # Format: [Feat(C*5*5) | Reg(num_classes*4) | Cls(num_classes) | Mask(25)]
        num_classes = config['model']['num_classes']
        mask_dim = 25
        cls_dim = num_classes
        reg_dim = num_classes * 4
        feat_dim = combined_tensors.shape[1] - mask_dim - cls_dim - reg_dim
        
        # Use features for K-means clustering (EXACTLY as YOLO does)
        feat_tensors = combined_tensors[:, :feat_dim]
        
        # K-means
        num_protos = min(args.num_protos, len(items))
        if num_protos > 0:
            indices = run_kmeans(feat_tensors, k=num_protos)
            
            # Select prototypes (keep the full combined tensor, EXACTLY as YOLO does)
            sel_combined = combined_tensors[indices]
            sel_metas = [items[i]['meta'] for i in indices]
            
            final_prototypes.append(sel_combined)
            final_metas.extend(sel_metas)
    
    if final_prototypes:
        final_prototypes_tensor = torch.cat(final_prototypes, dim=0).cpu()
    else:
        final_prototypes_tensor = torch.zeros(0)
    
    # Save (YOLO format: list of tensors, one per layer)
    # For Faster RCNN, we only have one "layer" (ROI Head)
    output_dict = {
        'prototypes': [final_prototypes_tensor],  # List format for compatibility with YOLO
        'meta_info': [final_metas]
    }
    
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    torch.save(output_dict, args.output)
    print(f"Saved {len(final_metas)} prototypes to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate prototypes for Faster RCNN')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    parser.add_argument('--output', type=str, required=True, help='Path to save prototypes')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    parser.add_argument('--num_protos', type=int, default=10, help='Number of prototypes per class')
    parser.add_argument('--iou_threshold', type=float, default=0.5, help='IoU threshold for matching')
    parser.add_argument('--task_id', type=int, default=0, help='Task ID for dataset')
    args = parser.parse_args()
    
    generate_prototypes(args)

