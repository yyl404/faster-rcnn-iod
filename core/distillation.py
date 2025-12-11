"""
Knowledge distillation manager for incremental learning
"""
import torch
import torch.nn as nn
import copy


class DistillationManager:
    """
    Manager for knowledge distillation in incremental learning
    """
    def __init__(self, model, config):
        """
        Args:
            model: Current model (student)
            config: Configuration dict
        """
        self.student_model = model
        self.teacher_model = None
        self.config = config
        
        self.distillation_enabled = config['incremental']['distillation']
        self.distillation_weight = config['incremental']['distillation_weight']
        self.temperature = config['incremental']['temperature']
    
    def create_teacher_from_student(self):
        """
        Create teacher model from current student model
        Called after finishing training on a task
        """
        if not self.distillation_enabled:
            return
        
        # Deep copy the student model
        self.teacher_model = copy.deepcopy(self.student_model)
        
        # Set teacher to eval mode and freeze parameters
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        print("Created teacher model for knowledge distillation")
    
    def get_teacher_model(self):
        """Get teacher model"""
        return self.teacher_model
    
    def compute_distillation_loss(self, student_features, teacher_features):
        """
        Compute distillation loss between student and teacher features
        
        Args:
            student_features: Dict of feature tensors from student
            teacher_features: Dict of feature tensors from teacher
        
        Returns:
            loss: Distillation loss
        """
        if not self.distillation_enabled or self.teacher_model is None:
            return torch.tensor(0.0)
        
        loss = 0.0
        count = 0
        
        # Feature distillation using L2 distance
        for key in teacher_features.keys():
            if key in student_features:
                teacher_feat = teacher_features[key]
                student_feat = student_features[key]
                
                if isinstance(teacher_feat, torch.Tensor) and isinstance(student_feat, torch.Tensor):
                    if teacher_feat.shape == student_feat.shape:
                        # Normalize features
                        teacher_feat_norm = nn.functional.normalize(teacher_feat, p=2, dim=-1)
                        student_feat_norm = nn.functional.normalize(student_feat, p=2, dim=-1)
                        
                        # L2 distance
                        loss += nn.functional.mse_loss(student_feat_norm, teacher_feat_norm.detach())
                        count += 1
        
        if count > 0:
            loss = loss / count
        
        return loss * self.distillation_weight
    
    def update_teacher(self):
        """
        Update teacher model to current student model
        Called after each task training
        """
        self.create_teacher_from_student()
    
    def has_teacher(self):
        """Check if teacher model exists"""
        return self.teacher_model is not None
