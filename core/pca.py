"""
PCA / SVD Module for Feature Space Extraction
Corresponds to 'tools/pca.py' logic.
Computes feature covariance and extracts eigenbases (feature subspaces).
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

class FeatureSpaceCalculator:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        
        # 存储协方差矩阵
        self.covariances = {}
        # 存储计算出的特征子空间 (Eigenvectors)
        self.feature_spaces = {}
        
        self.hooks = []
        self.target_layers = {}
        
        # 自动识别 Backbone 中的 Conv2d 层
        for name, module in self.model.model.backbone.named_modules():
            if isinstance(module, nn.Conv2d):
                # 只选择有参数且需要梯度的卷积层
                if module.weight.requires_grad:
                    self.target_layers[f"backbone.{name}"] = module

    def _get_save_path(self, task_id):
        ckpt_dir = self.config['training']['checkpoint_dir']
        return os.path.join(ckpt_dir, f'feature_space_task_{task_id}.pt')

    def register_hooks(self):
        """注册 Forward Hook 用于收集输入特征 (Input Activations)"""
        self.covariances = {}
        self.hooks = []
        
        def get_hook(name, layer):
            def hook(module, input, output):
                # input[0]: [B, C_in, H, W]
                x = input[0].detach()
                
                k = layer.kernel_size
                s = layer.stride
                p = layer.padding
                d = layer.dilation
                g = layer.groups
                
                # 处理 Tuple 类型的 kernel_size
                if isinstance(k, int): k = (k, k)
                if isinstance(s, int): s = (s, s)
                if isinstance(p, int): p = (p, p)
                if isinstance(d, int): d = (d, d)

                # 提取特征 Patch
                if k[0] == 1 and k[1] == 1:
                    # 1x1 卷积优化：直接 reshape
                    # [B, C, H, W] -> [B, H, W, C] -> [N, C]
                    x_unfold = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
                else:
                    # 3x3 等卷积：使用 unfold 提取滑窗
                    # [B, C_in*k*k, L]
                    try:
                        x_unfold = F.unfold(x, kernel_size=k, dilation=d, padding=p, stride=s)
                        # [B, Dim, L] -> [B, L, Dim] -> [N, Dim]
                        x_unfold = x_unfold.transpose(1, 2).reshape(-1, x_unfold.shape[1])
                    except Exception as e:
                        # 如果显存不足，打印警告并跳过此 Batch
                        return

                # 降采样以减少计算量 (随机选 2000 个采样点)
                # ResNet 特征图较大，全量计算会导致显存爆炸
                n_samples = x_unfold.shape[0]
                if n_samples > 2000:
                    indices = torch.randperm(n_samples)[:2000]
                    x_unfold = x_unfold[indices]
                
                # 累积协方差 G = X^T * X
                # x_unfold: [N, Dim]
                # cov: [Dim, Dim]
                cov = torch.matmul(x_unfold.t(), x_unfold)
                
                if name not in self.covariances:
                    self.covariances[name] = cov
                else:
                    self.covariances[name] += cov
                    
            return hook

        for name, module in self.target_layers.items():
            handle = module.register_forward_hook(get_hook(name, module))
            self.hooks.append(handle)

    def compute_and_save(self, dataloader, task_id, threshold=0.97):
        """
        运行数据，计算 SVD，保存特征子空间
        threshold: 能量保留比例 (0.97 ~ 0.99)
        """
        print(f"\n[PCA] Computing Feature Spaces for Task {task_id}...")
        self.model.eval()
        self.register_hooks()
        
        # 1. 累积协方差
        max_batches = 100 # 限制 Batch 数
        with torch.no_grad():
            for i, (images, targets) in enumerate(tqdm(dataloader, desc="Accumulating Covariance")):
                if i >= max_batches: break
                images = [img.to(self.device) for img in images]
                self.model(images)
        
        # 移除 Hooks
        for h in self.hooks: h.remove()
        self.hooks = []
        
        # 2. SVD 分解获取特征子空间 (Feature Subspace)
        print("[PCA] Performing SVD...")
        self.feature_spaces = {}
        
        for name, cov in self.covariances.items():
            # SVD: Cov = U * S * V^T
            try:
                # 使用 float64 提高 SVD 稳定性
                U, S, _ = torch.linalg.svd(cov.double())
            except Exception as e:
                print(f"  [Warning] SVD failed for {name}: {e}, skipping.")
                continue
            
            # 选择 Top-K 特征向量
            total_energy = torch.sum(S)
            current_energy = 0.0
            k = 0
            for i in range(len(S)):
                current_energy += S[i]
                k += 1
                if current_energy / total_energy >= threshold:
                    break
            
            # 保存前 k 个特征向量 (Basis Vectors)
            # U[:, :k] shape: [Dim, k]
            self.feature_spaces[name] = U[:, :k].float()
        
        # 3. 保存
        save_path = self._get_save_path(task_id)
        torch.save(self.feature_spaces, save_path)
        print(f"[PCA] Feature spaces saved to {save_path}")
        
        # 清理
        self.covariances = {}
        torch.cuda.empty_cache()