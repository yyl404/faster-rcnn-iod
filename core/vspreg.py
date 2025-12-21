"""
VSPRegLoss: Variance-Scaled Projection Regularization
对齐参考仓库 ultralytics/engine/vspreg.py，实现基于权重更新的投影正则。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import os


class VSPRegLoss:
    """
    基于主成分子空间的权重更新投影长度正则
    """

    def __init__(self, model_update, model_base, module_names, components, variances, means, alpha=1.0, beta=0.0):
        self.model_update = model_update
        self.model_base = model_base
        self.module_names = module_names
        self.components = components
        self.variances = variances
        self.means = means
        self.alpha = alpha
        self.beta = beta

        # 冻结并按累计能量截断（>0.9）
        for key in components.keys():
            _component = components[key]  # [g, n_comp, Dim]
            _scale = variances[key]       # [g, n_comp]
            _bias = means[key]            # [g, Dim]

            _scale_cumsum = torch.cumsum(_scale, dim=-1)
            _scale_cumsum_normalized = _scale_cumsum / _scale_cumsum[:, -1].clamp(min=1e-8)
            max_r = 0
            for i in range(len(_scale_cumsum_normalized)):
                for j in range(len(_scale_cumsum_normalized[i])):
                    if _scale_cumsum_normalized[i][j] > 0.9:
                        max_r = max(max_r, j)
                        break

            components[key] = _component[:, :max_r + 1]
            variances[key] = _scale[:, :max_r + 1]

            components[key].requires_grad_(False)
            variances[key].requires_grad_(False)
            means[key].requires_grad_(False)

        # 缓存模块引用（兼容前缀，如 'model.backbone.' 与 'backbone.'）
        self.update_modules, self.base_modules = {}, {}
        for n, m in model_update.named_modules():
            short = n.replace("model.", "") if n.startswith("model.") else n
            if short in module_names:
                self.update_modules[short] = m
        for n, m in model_base.named_modules():
            short = n.replace("model.", "") if n.startswith("model.") else n
            if short in module_names:
                self.base_modules[short] = m

    def set_parameters(self, components, variances, means, alpha=0.9, beta=0.1):
        self.components = components
        self.variances = variances
        self.means = means
        for key in components.keys():
            _component = components[key]
            _scale = variances[key]
            _bias = means[key]
            _scale_cumsum = torch.cumsum(_scale, dim=-1)
            _scale_cumsum_normalized = _scale_cumsum / _scale_cumsum[:, -1].clamp(min=1e-8)
            max_r = 0
            for i in range(len(_scale_cumsum_normalized)):
                for j in range(len(_scale_cumsum_normalized[i])):
                    if _scale_cumsum_normalized[i][j] > 0.9:
                        max_r = max(max_r, j)
                        break
            components[key] = _component[:, :max_r + 1]
            variances[key] = _scale[:, :max_r + 1]
            components[key].requires_grad_(False)
            variances[key].requires_grad_(False)
            means[key].requires_grad_(False)
        self.alpha = alpha
        self.beta = beta

    def get_loss(self):
        loss = 0.0
        for n in self.module_names:
            proj = self.components[n]         # [g, n_comp, Dim]
            scale = torch.sqrt(self.variances[n])  # [g, n_comp]
            bias = self.means[n]              # [g, Dim]

            u_mod = self.update_modules[n]
            b_mod = self.base_modules[n]

            if not isinstance(u_mod, nn.Conv2d) or not isinstance(b_mod, nn.Conv2d):
                continue

            update_w = u_mod.weight.reshape(u_mod.groups, u_mod.weight.shape[0] // u_mod.groups, -1)
            base_w = b_mod.weight.reshape(b_mod.groups, b_mod.weight.shape[0] // b_mod.groups, -1)
            delta_w = F.normalize(update_w - base_w, p=2, dim=2)  # [g, c_out//g, Dim]

            proj = proj.to(delta_w.device, delta_w.dtype)         # [g, n_comp, Dim]
            bias = bias.to(delta_w.device, delta_w.dtype)         # [g, Dim]
            scale = scale.to(delta_w.device, delta_w.dtype)       # [g, n_comp]

            # 投影长度 + 偏置项
            proj_len = (delta_w @ proj.transpose(1, 2)).norm(dim=2).mean()  # scalar
            bias_len = (delta_w @ bias.unsqueeze(-1)).squeeze(-1).norm(dim=1).mean()  # scalar

            loss = loss + self.alpha * proj_len + self.beta * bias_len

        loss = loss / max(1, len(self.module_names))
        return loss


def load_vsp_spaces(ckpt_dir: str, task_id: int, device):
    """
    加载指定任务保存的 PCA 结果（components/variances/means）
    """
    path = os.path.join(ckpt_dir, f"feature_space_task_{task_id}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"VSPReg space not found: {path}")
    data = torch.load(path, map_location=device)
    return data