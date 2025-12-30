"""
Incremental learning trainer (GPM/NSGP Compatible)
"""
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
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
    
    def train_task(self, task_id, train_dataset, val_dataset=None, evaluator=None, base_model=None,
                  vsp_loss=None, vsp_weight=1.0, proto_replay_loss=None, proto_replay_weight=1.0):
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
            
            avg_loss = self._train_one_epoch(train_loader, optimizer, base_model, vsp_loss, vsp_weight, 
                                            proto_replay_loss, proto_replay_weight, checkpoint_dir)
            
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
    
    def _train_one_epoch(self, train_loader, optimizer, base_model=None, vsp_loss=None, vsp_weight=1.0,
                        proto_replay_loss=None, proto_replay_weight=1.0, checkpoint_dir=None):
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc="  Training")
        
        # Track loss keys and column widths for table formatting
        loss_keys = None
        col_widths = None
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Generate pseudo labels
            if base_model is not None:
                with torch.no_grad():
                    pseudo_labels = base_model(images)
                    
                    # Filter pseudo labels by score threshold
                    pseudo_label_score_threshold = self.config['incremental'].get('pseudo_label_score_threshold', 0.5)
                    filtered_pseudo_labels = []
                    for pred in pseudo_labels:
                        keep = pred['scores'] > pseudo_label_score_threshold
                        filtered_pred = {
                            'boxes': pred['boxes'][keep],
                            'labels': pred['labels'][keep],
                            'scores': pred['scores'][keep]
                        }
                        filtered_pseudo_labels.append(filtered_pred)
                    pseudo_labels = filtered_pseudo_labels
                    
                    # # [临时] 可视化伪标签结果
                    # if checkpoint_dir is not None and batch_idx == 0:  # 只在第一个batch可视化
                    #     try:
                    #         import cv2
                    #         import numpy as np
                            
                    #         vis_dir = os.path.join(checkpoint_dir, 'pseudo_labels_vis')
                    #         os.makedirs(vis_dir, exist_ok=True)
                            
                    #         # 获取类别名称列表
                    #         class_names = self.config['dataset'].get('classes', None)
                    #         if class_names is None:
                    #             # 如果配置中没有类别名称，使用默认的ID格式
                    #             class_names = None
                            
                    #         for img_idx, (img_tensor, pseudo_pred) in enumerate(zip(images, pseudo_labels)):
                    #             # 将tensor转换为numpy array (CHW -> HWC)
                    #             img_np = img_tensor.cpu().permute(1, 2, 0).numpy()
                                
                    #             # 处理归一化：ToTensor会将[0,255]转为[0,1]
                    #             # 检查数值范围来决定是否需要反归一化
                    #             if img_np.max() <= 1.0:
                    #                 # 假设是[0,1]范围，直接转换
                    #                 img_np = (img_np * 255).astype(np.uint8)
                    #             else:
                    #                 # 可能是已经归一化的其他形式，尝试ImageNet反归一化
                    #                 mean = np.array([0.485, 0.456, 0.406])
                    #                 std = np.array([0.229, 0.224, 0.225])
                    #                 img_np = img_np * std + mean
                    #                 img_np = np.clip(img_np, 0, 1)
                    #                 img_np = (img_np * 255).astype(np.uint8)
                                
                    #             img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                                
                    #             # 绘制伪标签框
                    #             boxes = pseudo_pred['boxes'].cpu().numpy()
                    #             labels = pseudo_pred['labels'].cpu().numpy()
                    #             scores = pseudo_pred['scores'].cpu().numpy()
                                
                    #             # 只绘制置信度较高的检测框
                    #             score_threshold = 0.5
                    #             keep = scores > score_threshold
                    #             boxes = boxes[keep]
                    #             labels = labels[keep]
                    #             scores = scores[keep]
                                
                    #             for box, label, score in zip(boxes, labels, scores):
                    #                 x1, y1, x2, y2 = box.astype(int)
                    #                 cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                    
                    #                 # 获取类别名称
                    #                 if class_names is not None and label < len(class_names):
                    #                     class_name = class_names[label]
                    #                     text = f"{class_name}: {score:.2f}"
                    #                 else:
                    #                     text = f"cls{label}: {score:.2f}"
                                    
                    #                 cv2.putText(img_bgr, text, (x1, max(y1 - 10, 10)), 
                    #                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                
                    #             # 保存可视化结果
                    #             output_path = os.path.join(vis_dir, f'batch0_img{img_idx}_pseudo_labels.jpg')
                    #             cv2.imwrite(output_path, img_bgr)
                    #     except Exception as e:
                    #         # 如果可视化失败，不影响训练
                    #         import traceback
                    #         print(f"[Warning] Pseudo label visualization failed: {e}")
                    #         traceback.print_exc()
                    
                    targets = self.merge_targets([targets, pseudo_labels])

            # Filter empty
            if not any(len(t['boxes']) > 0 for t in targets): continue
            
            loss_dict = self.model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            if vsp_loss is not None and vsp_weight > 0:
                losses = losses + vsp_weight * vsp_loss.get_loss()
                loss_dict['vspreg_loss'] = vsp_loss.get_loss().detach()
            
            # Prototype Replay Loss
            if proto_replay_loss is not None and proto_replay_weight > 0:
                cls_loss_proto, reg_loss_proto = proto_replay_loss.compute_proto_replay_loss()
                proto_loss = cls_loss_proto + reg_loss_proto
                losses = losses + proto_replay_weight * proto_loss
                loss_dict['proto_cls_loss'] = cls_loss_proto.detach()
                loss_dict['proto_reg_loss'] = reg_loss_proto.detach()
            
            optimizer.zero_grad()
            losses.backward()
            
            # Clip Grad
            if self.config['training']['clip_grad_norm'] > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['training']['clip_grad_norm'])
            
            optimizer.step()
            
            total_loss += losses.item()
            
            # Initialize header and column widths on first batch or if keys changed
            current_keys = sorted(loss_dict.keys())
            if loss_keys != current_keys:
                loss_keys = current_keys
                # Calculate column widths: max(key_length, 12) to accommodate both header and values
                col_widths = [max(len(key), 12) for key in loss_keys]
                # Format and print header row (only once)
                header_parts = [f"{key:>{width}}" for key, width in zip(loss_keys, col_widths)]
                header = "  " + " | ".join(header_parts)
                pbar.write(header)
            
            # Format loss values with same widths as header
            loss_values = [f"{loss_dict[key].item():>{col_widths[i]}.4f}" 
                          for i, key in enumerate(loss_keys)]
            loss_row = "  " + " | ".join(loss_values)
            # Update postfix to show loss values in the same position
            pbar.set_description_str(loss_row)
            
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
    
    def merge_targets(self, targets_list):
        assert len(targets_list) > 0, f"Received empty targets list"
        for i in range(len(targets_list)):
            assert isinstance(targets_list[i], list), f"Expect list type for each targets, but received {type(targets_list[i])} for {i}-th targets"
        targets_merged = [{'boxes': None, 'labels': None} for _ in range(len(targets_list[0]))]
        for i in range(len(targets_list)):
            assert len(targets_list[i])==len(targets_merged), f"Expect all targets in the same len, but got {len(targets_merged)} for 0-th targets and {len(targets_list[i])} for {i}-th targets"
            for j in range(len(targets_list[i])):
                if targets_merged[j]['boxes'] is not None:
                    targets_merged[j]['boxes'] = torch.cat([targets_merged[j]['boxes'], targets_list[i][j]['boxes']])
                else:
                    targets_merged[j]['boxes'] = targets_list[i][j]['boxes']
                
                if targets_merged[j]['labels'] is not None:
                    targets_merged[j]['labels'] = torch.cat([targets_merged[j]['labels'], targets_list[i][j]['labels']])
                else:
                    targets_merged[j]['labels'] = targets_list[i][j]['labels']
        return targets_merged