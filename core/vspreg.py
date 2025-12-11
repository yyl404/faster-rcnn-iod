"""
Vector Space Projection Regularization (VSPReg) / Gradient Projection Module
Corresponds to 'ultralytics/engine/vspreg.py'.
Projects gradients to the Null Space of previous tasks.
"""
import os
import torch
import torch.nn as nn

class VSPRegHandler:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        self.hooks = []
        
        # 存储累积的特征子空间 (Basis Vectors)
        # key: layer_name, value: U [Dim, Rank]
        self.subspaces = {}

    def _get_save_path(self, task_id):
        ckpt_dir = self.config['training']['checkpoint_dir']
        return os.path.join(ckpt_dir, f'feature_space_task_{task_id}.pt')

    def load_subspaces(self, current_task_id):
        """
        加载之前所有任务的子空间，并进行正交并集 (Orthogonal Union)
        """
        if current_task_id == 0:
            return

        print(f"[VSPReg] Loading subspaces from previous {current_task_id} tasks...")
        
        # 逐个任务加载
        for t in range(current_task_id):
            path = self._get_save_path(t)
            if not os.path.exists(path):
                print(f"  [Warning] Subspace file not found: {path}")
                continue
                
            task_spaces = torch.load(path, map_location=self.device)
            
            for name, U_new in task_spaces.items():
                if name not in self.subspaces:
                    self.subspaces[name] = U_new
                else:
                    # 增量更新子空间：Orthogonal Union
                    # 拼接旧基和新基
                    U_old = self.subspaces[name]
                    # [Dim, k_old + k_new]
                    U_cat = torch.cat([U_old, U_new], dim=1)
                    
                    # QR 分解获取正交基
                    try:
                        # Q [Dim, Dim], R [Dim, k_total] -> full_matrices=False -> Q [Dim, k_total]
                        Q, _ = torch.linalg.qr(U_cat, mode='reduced')
                        
                        # 限制秩，防止子空间占满整个空间导致无法学习 (Leave some space for new tasks)
                        # 比如限制最多保留 95% 的维度
                        max_rank = int(U_cat.shape[0] * 0.95)
                        if Q.shape[1] > max_rank:
                             Q = Q[:, :max_rank]
                        
                        self.subspaces[name] = Q
                    except Exception as e:
                        print(f"  [Warning] QR failed for {name}: {e}, keeping old subspace.")
                        self.subspaces[name] = U_old

        print(f"[VSPReg] Loaded subspaces for {len(self.subspaces)} layers.")

    def register_hooks(self):
        """
        注册 Backward Hook 进行梯度投影
        Grad_new = Grad - Grad * (U * U^T)
        """
        self.remove_hooks()
        if not self.subspaces:
            return

        print("[VSPReg] Registering Gradient Projection Hooks...")
        
        # 查找对应的层
        layer_dict = dict(self.model.model.backbone.named_modules())
        
        count = 0
        for name, U in self.subspaces.items():
            # name 是 "backbone.layer1..."
            # layer_dict key 是 "layer1..." (因为我们是用 backbone.named_modules 遍历的)
            local_name = name.replace("backbone.", "")
            
            if local_name in layer_dict:
                module = layer_dict[local_name]
                if hasattr(module, 'weight') and module.weight.requires_grad:
                    # 确保 U 在正确的设备上
                    if U.device != module.weight.device:
                        self.subspaces[name] = U.to(module.weight.device)
                        U = self.subspaces[name]

                    # 注册 hook
                    h = module.weight.register_hook(self._get_proj_hook(U))
                    self.hooks.append(h)
                    count += 1
        
        print(f"[VSPReg] Hooks registered on {count} layers.")

    def _get_proj_hook(self, U):
        def hook(grad):
            # grad: [C_out, C_in, k, k]
            # U: [Dim, Rank], where Dim = C_in * k * k
            
            # Flatten Gradient: [C_out, Dim]
            shape = grad.shape
            g_flat = grad.reshape(shape[0], -1)
            
            # Projection: g_proj = g - g @ (U @ U^T)
            # 优化计算顺序: g_proj = g - (g @ U) @ U^T
            
            # 1. Project gradient onto subspace U: [C_out, Rank]
            g_inner = torch.matmul(g_flat, U)
            
            # 2. Project back to full space: [C_out, Dim]
            g_proj_component = torch.matmul(g_inner, U.t())
            
            # 3. Remove projected component (Keep orthogonal part)
            g_new = g_flat - g_proj_component
            
            return g_new.reshape(shape)
        return hook

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []