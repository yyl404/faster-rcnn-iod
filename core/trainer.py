"""
Incremental learning trainer (GPM/NSGP Compatible)
"""
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import copy
import torch.nn as nn
from .distillation import DistillationManager
from models.losses import DistillationLoss

class IncrementalTrainer:
    def __init__(self, model, config, device='cuda'):
        self.model = model
        self.config = config
        self.device = device
        self.model.to(self.device)
        
        # Training history
        self.history = {'train_loss': [], 'val_map': [], 'task_id': []}
    
    def train_task(self, task_id, train_dataset, val_dataset=None, evaluator=None):
        print(f"\n{'='*60}\nTraining Task {task_id}\n{'='*60}\n")
        
        # Freeze params if needed (Strategy A usually doesn't freeze, but relies on NSGP)
        self.model.freeze_parameters(
            freeze_backbone=self.config['incremental']['freeze_backbone'],
            freeze_rpn=self.config['incremental']['freeze_rpn']
        )
        
        from datasets.voc import collate_fn
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['training']['num_workers'],
            collate_fn=collate_fn
        )
        
        # 【关键修改】获取优化器，针对 Backbone 禁用 Weight Decay (如果启用 NSGP)
        # 如果是 Task 0，正常训练；如果是 Task > 0 (开启 NSGP)，则必须小心 Weight Decay
        # 为了稳妥，我们对 Backbone 始终使用较小或 0 的 Weight Decay，或者分组设置
        optimizer = self._get_optimizer(self.model, task_id)
        
        lr_scheduler = self._get_lr_scheduler(optimizer)
        num_epochs = self.config['training']['num_epochs']
        
        best_map = 0.0
        best_model_path = None
        checkpoint_dir = os.path.join(self.config['training']['checkpoint_dir'], f'task_{task_id}')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            avg_loss = self._train_one_epoch(train_loader, optimizer)
            
            if lr_scheduler:
                lr_scheduler.step()
                print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
            
            # Validation & Checkpoint
            current_map = 0.0
            if val_dataset and evaluator:
                print(f"  Validating Epoch {epoch + 1}...")
                res = evaluator.evaluate(val_dataset, task_id=task_id)
                current_map = res['mAP']
                print(f"  Epoch {epoch + 1} mAP: {current_map:.4f}")
            
            if (epoch + 1) % self.config['training']['save_interval'] == 0:
                self.model.save_checkpoint(os.path.join(checkpoint_dir, 'model_last.pth'))
                if current_map > best_map:
                    best_map = current_map
                    best_model_path = os.path.join(checkpoint_dir, 'model_best.pth')
                    self.model.save_checkpoint(best_model_path)
                    print(f"  ★ New Best: {best_map:.4f}")
        
        if best_model_path is None:
            best_model_path = os.path.join(checkpoint_dir, 'model_last.pth')
        return best_model_path
    
    def _train_one_epoch(self, train_loader, optimizer):
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc="  Training")
        
        for images, targets in pbar:
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Filter empty
            if not any(len(t['boxes']) > 0 for t in targets): continue
            
            loss_dict = self.model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            
            # Clip Grad
            if self.config['training']['clip_grad_norm'] > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['training']['clip_grad_norm'])
            
            optimizer.step()
            
            total_loss += losses.item()
            pbar.set_postfix_str(f"Loss: {losses.item():.4f}")
            
        return total_loss / len(train_loader)
    
    def _get_optimizer(self, model, task_id):
        """
        Setup optimizer with parameter groups.
        CRITICAL FOR NSGP: Disable weight decay for Backbone Conv weights if task_id > 0.
        """
        optimizer_name = self.config['training']['optimizer'].lower()
        lr = self.config['training']['learning_rate']
        momentum = self.config['training']['momentum']
        weight_decay = self.config['training']['weight_decay']
        
        # 分离参数组
        backbone_params = []
        other_params = []
        
        # 遍历所有参数
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            # 识别 Backbone 中的卷积权重 (Conv Weight)
            # NSGP 保护的是这些权重。如果应用 Weight Decay，会破坏正交投影的效果。
            # 因此，对于这些层，我们将 Weight Decay 设为 0。
            if 'backbone' in name and 'weight' in name and len(param.shape) == 4:
                backbone_params.append(param)
            else:
                other_params.append(param)
        
        # 如果是 Task 0，通常可以正常训练（或者为了一致性也分开）
        # 如果是 Task > 0 (NSGP开启)，必须对 Backbone 禁用 Weight Decay
        
        groups = [
            # Group 0: Backbone Conv Weights -> No Weight Decay (Protect Subspace)
            {'params': backbone_params, 'weight_decay': 0.0},
            
            # Group 1: Others (Biases, Head, BN) -> Normal Weight Decay
            {'params': other_params, 'weight_decay': weight_decay}
        ]
        
        if optimizer_name == 'sgd':
            return optim.SGD(groups, lr=lr, momentum=momentum)
        elif optimizer_name == 'adamw':
            return optim.AdamW(groups, lr=lr)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    def _get_lr_scheduler(self, optimizer):
        scheduler_name = self.config['training']['lr_scheduler'].lower()
        if scheduler_name == 'step':
            return optim.lr_scheduler.MultiStepLR(optimizer, milestones=self.config['training']['lr_steps'], gamma=self.config['training']['lr_gamma'])
        return None