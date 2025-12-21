"""
Faster RCNN model for incremental learning
"""
import torch
import torch.nn as nn
import os
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from collections import OrderedDict


class FasterRCNNIncremental(nn.Module):
    """
    Faster RCNN with support for incremental learning
    """
    def __init__(self, num_classes, backbone='resnet50', pretrained=True, pretrained_path=None, 
                 min_size=800, max_size=1333, **kwargs):
        super(FasterRCNNIncremental, self).__init__()
        
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        if backbone == 'resnet50':
            # 1. 初始化模型，传入 min_size/max_size 解决报错
            self.model = fasterrcnn_resnet50_fpn(
                pretrained=False,
                min_size=min_size, 
                max_size=max_size,
                **kwargs
            )
            
            # 2. 手动加载本地预训练权重
            if pretrained_path and os.path.exists(pretrained_path):
                print(f"Loading local pretrained weights from: {pretrained_path}")
                try:
                    state_dict = torch.load(pretrained_path, map_location='cpu')
                    # 处理可能的 key 包装
                    if 'model' in state_dict: state_dict = state_dict['model']
                    elif 'state_dict' in state_dict: state_dict = state_dict['state_dict']
                    
                    # 智能前缀映射
                    new_state_dict = OrderedDict()
                    for k, v in state_dict.items():
                        if k.startswith('fc'): continue
                        if k.startswith('backbone'):
                            new_state_dict[k] = v
                        elif k.startswith('conv1') or k.startswith('bn1') or k.startswith('layer'):
                            new_key = f"backbone.body.{k}"
                            new_state_dict[new_key] = v
                        else:
                            new_state_dict[k] = v
                    
                    missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)
                    print(f"  Weights loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
                except Exception as e:
                    print(f"WARNING: Failed to load pretrained weights: {e}")
            elif pretrained_path:
                 print(f"WARNING: Pretrained path specified but not found: {pretrained_path}")

        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Replace the classifier head
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        self.features = {}
        # 移除旧的 _register_hooks，因为新的 VSPReg 会自己管理 hooks
    
    def forward(self, images, targets=None):
        if self.training:
            assert targets is not None
            return self.model(images, targets)
        else:
            return self.model(images)
    
    def expand_classifier(self, num_new_classes):
        old_num_classes = self.num_classes
        self.num_classes = old_num_classes + num_new_classes
        
        old_cls_score = self.model.roi_heads.box_predictor.cls_score
        old_bbox_pred = self.model.roi_heads.box_predictor.bbox_pred
        device = old_cls_score.weight.device
        in_features = old_cls_score.in_features
        
        new_cls_score = nn.Linear(in_features, self.num_classes).to(device)
        new_bbox_pred = nn.Linear(in_features, self.num_classes * 4).to(device)
        
        with torch.no_grad():
            new_cls_score.weight[:old_num_classes] = old_cls_score.weight
            new_cls_score.bias[:old_num_classes] = old_cls_score.bias
            new_bbox_pred.weight[:old_num_classes * 4] = old_bbox_pred.weight
            new_bbox_pred.bias[:old_num_classes * 4] = old_bbox_pred.bias
        
        self.model.roi_heads.box_predictor.cls_score = new_cls_score
        self.model.roi_heads.box_predictor.bbox_pred = new_bbox_pred
    
    def freeze_parameters(self, freeze_backbone=False, freeze_rpn=False):
        if freeze_backbone:
            for param in self.model.backbone.parameters():
                param.requires_grad = False
        if freeze_rpn:
            for param in self.model.rpn.parameters():
                param.requires_grad = False
    
    def save_checkpoint(self, path):
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'num_classes': self.num_classes,
            'backbone': self.backbone_name,
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path, strict=True):
        checkpoint = torch.load(path, map_location='cpu')
        self.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        return checkpoint
    
    def get_trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]