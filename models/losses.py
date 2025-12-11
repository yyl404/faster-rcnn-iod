"""
Loss functions for incremental learning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    Knowledge distillation loss for incremental learning
    """
    def __init__(self, distillation_type='feature', temperature=2.0):
        super(DistillationLoss, self).__init__()
        self.distillation_type = distillation_type
        self.temperature = temperature
    
    def forward(self, student_features, teacher_features, student_outputs=None, teacher_outputs=None):
        """
        Compute distillation loss
        
        Args:
            student_features: Features from student model
            teacher_features: Features from teacher model
            student_outputs: Classification outputs from student (optional)
            teacher_outputs: Classification outputs from teacher (optional)
        
        Returns:
            distillation_loss: Scalar tensor
        """
        loss = 0.0
        
        if self.distillation_type == 'feature':
            # Feature-based distillation
            loss = self._feature_distillation(student_features, teacher_features)
        
        elif self.distillation_type == 'response':
            # Response-based distillation (output logits)
            if student_outputs is not None and teacher_outputs is not None:
                loss = self._response_distillation(student_outputs, teacher_outputs)
        
        elif self.distillation_type == 'both':
            # Combine both feature and response distillation
            feature_loss = self._feature_distillation(student_features, teacher_features)
            if student_outputs is not None and teacher_outputs is not None:
                response_loss = self._response_distillation(student_outputs, teacher_outputs)
                loss = feature_loss + response_loss
            else:
                loss = feature_loss
        
        return loss
    
    def _feature_distillation(self, student_features, teacher_features):
        """
        Feature-based knowledge distillation using L2 distance
        """
        loss = 0.0
        count = 0
        
        for key in teacher_features.keys():
            if key in student_features:
                teacher_feat = teacher_features[key]
                student_feat = student_features[key]
                
                # Handle different feature types
                if isinstance(teacher_feat, torch.Tensor) and isinstance(student_feat, torch.Tensor):
                    # Ensure same shape
                    if teacher_feat.shape == student_feat.shape:
                        # L2 distance
                        loss += F.mse_loss(student_feat, teacher_feat.detach())
                        count += 1
                elif isinstance(teacher_feat, (list, tuple)) and isinstance(student_feat, (list, tuple)):
                    # Handle feature pyramids
                    for t_f, s_f in zip(teacher_feat, student_feat):
                        if isinstance(t_f, torch.Tensor) and isinstance(s_f, torch.Tensor):
                            if t_f.shape == s_f.shape:
                                loss += F.mse_loss(s_f, t_f.detach())
                                count += 1
        
        if count > 0:
            loss = loss / count
        
        return loss
    
    def _response_distillation(self, student_outputs, teacher_outputs):
        """
        Response-based knowledge distillation using KL divergence
        """
        # Apply temperature scaling and softmax
        student_soft = F.log_softmax(student_outputs / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_outputs / self.temperature, dim=1)
        
        # KL divergence loss
        loss = F.kl_div(student_soft, teacher_soft.detach(), reduction='batchmean')
        
        # Scale by temperature squared (as in Hinton et al.)
        loss = loss * (self.temperature ** 2)
        
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits
            targets: (N,) class labels
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class BalancedLoss(nn.Module):
    """
    Balanced loss for old and new classes
    """
    def __init__(self, old_classes, new_classes):
        super(BalancedLoss, self).__init__()
        self.old_classes = old_classes
        self.new_classes = new_classes
        self.total_classes = old_classes + new_classes
    
    def forward(self, logits, targets):
        """
        Apply balanced cross entropy loss
        
        Args:
            logits: (N, C) predictions
            targets: (N,) ground truth labels
        """
        # Separate old and new class samples
        old_mask = targets < self.old_classes
        new_mask = targets >= self.old_classes
        
        loss = 0.0
        
        if old_mask.sum() > 0:
            old_loss = F.cross_entropy(logits[old_mask], targets[old_mask])
            loss += old_loss
        
        if new_mask.sum() > 0:
            new_loss = F.cross_entropy(logits[new_mask], targets[new_mask])
            loss += new_loss
        
        return loss
