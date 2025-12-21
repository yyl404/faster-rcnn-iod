"""
基于 https://github.com/yyl404/myultralytics/tree/incremental 中 tools/pca_on_gpu.py、
tools/pca.py 的增量 PCA 实现，并结合检测任务的前景框采样。
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from typing import Dict, List, Tuple

# --- 来自 tools/pca_on_gpu.py 的增量 PCA（保持接口一致） ---


class IncrementalPCAonGPU:
    def __init__(self, n_components=None, *, whiten=False, copy=True, batch_size=None, device="cuda"):
        self.n_components = n_components
        self.whiten = whiten
        self.copy = copy
        self.batch_size = batch_size
        self.device = device
        if n_components:
            self.n_components_ = n_components
        self.mean_ = None
        self.var_ = None
        self.n_samples_seen_ = 0

    def _validate_data(self, X, dtype=torch.float32, copy=True):
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=dtype).to(self.device)
        if X.device == torch.device("cpu"):
            X = X.to(self.device)
        if copy:
            X = X.clone()
        return X

    @staticmethod
    def _incremental_mean_and_var(X, last_mean, last_variance, last_sample_count):
        if X.shape[0] == 0:
            return last_mean, last_variance, last_sample_count
        if last_mean is None:
            last_mean = torch.zeros(X.shape[1], device=X.device)
        if last_variance is None:
            last_variance = torch.zeros(X.shape[1], device=X.device)
        new_sample_count = X.shape[0]
        new_mean = torch.mean(X, dim=0)
        new_sum_square = torch.sum((X - new_mean) ** 2, dim=0)
        updated_sample_count = last_sample_count + new_sample_count
        updated_mean = (last_sample_count * last_mean + new_sample_count * new_mean) / updated_sample_count
        updated_variance = (
            last_variance * (last_sample_count + new_sample_count * last_mean ** 2)
            + new_sum_square
            + new_sample_count * new_mean ** 2
        ) / updated_sample_count - updated_mean ** 2
        return updated_mean, updated_variance, updated_sample_count

    @staticmethod
    def _svd_flip(u, v, u_based_decision=True):
        if u_based_decision:
            max_abs_cols = torch.argmax(torch.abs(u), dim=0)
            signs = torch.sign(u[max_abs_cols, range(u.shape[1])])
        else:
            max_abs_rows = torch.argmax(torch.abs(v), dim=1)
            signs = torch.sign(v[range(v.shape[0]), max_abs_rows])
        u *= signs
        v *= signs[:, None]
        return u, v

    def fit(self, X, check_input=True):
        if check_input:
            X = self._validate_data(X)
        n_samples, n_features = X.shape
        if self.batch_size is None:
            self.batch_size_ = 5 * n_features
        else:
            self.batch_size_ = self.batch_size
        for start in range(0, n_samples, self.batch_size_):
            end = min(start + self.batch_size_, n_samples)
            X_batch = X[start:end]
            self.partial_fit(X_batch, check_input=False)
        return self

    def partial_fit(self, X, check_input=True):
        first_pass = not hasattr(self, "components_")
        if check_input:
            X = self._validate_data(X)
        n_samples, n_features = X.shape
        if first_pass:
            self.components_ = None
        if self.n_components is None:
            self.n_components_ = min(n_samples, n_features)
        col_mean, col_var, n_total_samples = self._incremental_mean_and_var(
            X, self.mean_, self.var_, torch.tensor([self.n_samples_seen_], device=X.device)
        )
        if self.n_samples_seen_ == 0:
            X -= col_mean
        else:
            col_batch_mean = torch.mean(X, dim=0)
            X -= col_batch_mean
            mean_correction_factor = torch.sqrt(
                torch.tensor((self.n_samples_seen_ / n_total_samples.item()) * n_samples, device=X.device)
            )
            mean_correction = mean_correction_factor * (self.mean_ - col_batch_mean)
            if self.singular_values_ is not None and self.components_ is not None:
                X = torch.vstack(
                    (
                        self.singular_values_.view((-1, 1)) * self.components_,
                        X,
                        mean_correction,
                    )
                )
        U, S, Vt = torch.linalg.svd(X, full_matrices=False)
        U, Vt = self._svd_flip(U, Vt, u_based_decision=False)
        explained_variance = S**2 / (n_total_samples.item() - 1)
        explained_variance_ratio = S**2 / torch.sum(col_var * n_total_samples.item())
        self.n_samples_seen_ = n_total_samples.item()
        self.components_ = Vt[: self.n_components_]
        self.singular_values_ = S[: self.n_components_]
        self.mean_ = col_mean
        self.var_ = col_var
        self.explained_variance_ = explained_variance[: self.n_components_]
        self.explained_variance_ratio_ = explained_variance_ratio[: self.n_components_]
        if self.n_components_ not in (n_samples, n_features):
            self.noise_variance_ = explained_variance[self.n_components_:].mean().item()
        else:
            self.noise_variance_ = 0.0
        return self

    def transform(self, X, check_input=True):
        if check_input:
            X = self._validate_data(X)
        if self.mean_ is None or self.components_ is None:
            raise ValueError("Model must be fitted before transforming data.")
        X = X.to(self.mean_.device)
        X -= self.mean_
        return torch.mm(X, self.components_.T)

    def fit_transform(self, X, check_input=True):
        self.fit(X, check_input=check_input)
        return self.transform(X)


# --- 结合前景框采样的特征空间计算 ---


class FeatureSpaceCalculator:
    def __init__(self, model, config, max_batches=100, sample_points=100):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        self.max_batches = max_batches
        self.sample_points = sample_points

        # 目标层：Backbone 中需要梯度的 Conv2d
        self.target_layers: Dict[str, nn.Conv2d] = {}
        for name, module in self.model.model.backbone.named_modules():
            if isinstance(module, nn.Conv2d) and module.weight.requires_grad:
                    self.target_layers[f"backbone.{name}"] = module

        # 每个层的增量 PCA 实例（分组逐个）
        self.pca_ops: Dict[str, List[IncrementalPCAonGPU]] = {}
        self.feature_cache: Dict[str, List[torch.Tensor]] = {}
        self.hooks = []
        self.feature_spaces: Dict[str, torch.Tensor] = {}
        self.current_bboxes: List[List[List[float]]] = []

        for name, module in self.target_layers.items():
            g = module.groups
            c_in = module.in_channels // g
            k_h, k_w = module.kernel_size
            dim = c_in * k_h * k_w
            self.pca_ops[name] = [IncrementalPCAonGPU(n_components=dim, device=self.device) for _ in range(g)]
            self.feature_cache[name] = []

    def _get_save_path(self, task_id: int) -> str:
        ckpt_dir = self.config["training"]["checkpoint_dir"]
        return os.path.join(ckpt_dir, f"feature_space_task_{task_id}.pt")

    def _get_sample_feature_indices(self, h_out: int, w_out: int) -> torch.Tensor:
        all_bboxes = []
        batch_ids = []
        for b_id, bboxes in enumerate(self.current_bboxes):
            for bbox in bboxes:
                all_bboxes.append(bbox)
                batch_ids.append(b_id)
        if len(all_bboxes) == 0:
            return torch.tensor([], device=self.device, dtype=torch.long)
        bbox_tensor = torch.tensor(all_bboxes, device=self.device)
        feat_coords = bbox_tensor * torch.tensor([w_out, h_out, w_out, h_out], device=self.device)
        x_min = torch.clamp(feat_coords[:, 0].long(), 0, w_out - 1)
        y_min = torch.clamp(feat_coords[:, 1].long(), 0, h_out - 1)
        x_max = torch.clamp(feat_coords[:, 2].long(), 0, w_out - 1)
        y_max = torch.clamp(feat_coords[:, 3].long(), 0, h_out - 1)
        sample_indices = []
        for i in range(len(x_min)):
            ys = torch.arange(y_min[i], y_max[i] + 1, device=self.device)
            xs = torch.arange(x_min[i], x_max[i] + 1, device=self.device)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            idx = batch_ids[i] * h_out * w_out + grid_y.flatten() * w_out + grid_x.flatten()
            sample_indices.append(idx)
        if not sample_indices:
            return torch.tensor([], device=self.device, dtype=torch.long)
        sample_indices = torch.cat(sample_indices)
        if len(sample_indices) > self.sample_points:
            sample_indices = sample_indices[torch.randperm(len(sample_indices), device=self.device)[: self.sample_points]]
        return sample_indices.long()

    def _hook(self, layer_name: str, unfold: bool = True):
        def fn(module, feat_in, feat_out):
            if not isinstance(module, nn.Conv2d):
                        return
            k = module.kernel_size
            s = module.stride
            p = module.padding
            d = module.dilation
            g = module.groups
            c_in = module.in_channels
            c_out = module.out_channels

            feat_in = feat_in[0]
            if p[0] > 0 or p[1] > 0:
                feat_in_padded = torch.nn.functional.pad(feat_in, (p[1], p[1], p[0], p[0]), mode="constant", value=0)
            else:
                feat_in_padded = feat_in
            bs, _, h_in, w_in = feat_in_padded.shape
            h_out, w_out = feat_out.shape[2], feat_out.shape[3]

            feat_in_grouped = feat_in_padded.reshape(bs, g, c_in // g, h_in, w_in)
            c_in_grouped = c_in // g

            if unfold:
                if d[0] > 1 or d[1] > 1:
                    eff_k_h = k[0] + (k[0] - 1) * (d[0] - 1)
                    eff_k_w = k[1] + (k[1] - 1) * (d[1] - 1)
                    feat_unfold_h = feat_in_grouped.unfold(3, eff_k_h, s[0])
                    feat_unfold = feat_unfold_h.unfold(4, eff_k_w, s[1])
                    feat_unfold = feat_unfold[:, :, :, :, :, :: d[0], :: d[1]]
                else:
                    feat_unfold_h = feat_in_grouped.unfold(3, k[0], s[0])
                    feat_unfold = feat_unfold_h.unfold(4, k[1], s[1])
                actual_k_h, actual_k_w = feat_unfold.shape[5], feat_unfold.shape[6]
                feat_unfold = feat_unfold.permute(1, 2, 5, 6, 0, 3, 4).contiguous()
                feat_reshaped = feat_unfold.view(g, c_in_grouped * actual_k_h * actual_k_w, bs * h_out * w_out)
            else:
                feat_reshaped = feat_in_grouped.permute(1, 2, 0, 3, 4).view(g, c_in_grouped, -1)

            sample_idx = self._get_sample_feature_indices(h_out, w_out) if unfold else self._get_sample_feature_indices(h_in, w_in)
            if sample_idx.numel() == 0:
                return
            if sample_idx.max().item() >= feat_reshaped.shape[2] or sample_idx.min().item() < 0:
                return
            feat_sampled = feat_reshaped[:, :, sample_idx]
            cache = self.feature_cache[layer_name]
            cache.append(feat_sampled)
            pca_list = self.pca_ops[layer_name]
            if sum([x.shape[2] for x in cache]) >= pca_list[0].n_components:
                feat_sampled = torch.cat(cache, dim=2)
                cache.clear()
                for ig in range(g):
                    pca_list[ig].partial_fit(feat_sampled[ig].T)

        return fn

    def _clear_feature_cache(self):
        for name, cache in self.feature_cache.items():
            if len(cache) == 0:
                continue
            g = len(self.pca_ops[name])
            feat_cat = torch.cat(cache, dim=2)
            cache.clear()
            for ig in range(g):
                op = self.pca_ops[name][ig]
                if not hasattr(op, "components_"):
                    op.n_components = feat_cat[ig].shape[1]
                op.partial_fit(feat_cat[ig].T)

    def compute_and_save(self, dataloader, task_id, threshold=0.97):
        print(f"\n[PCA] Computing Feature Spaces for Task {task_id}...")
        self.model.eval()
        self.hooks = []
        with torch.no_grad():
            for i, (images, targets) in enumerate(tqdm(dataloader, desc="Accumulating PCA")):
                if i >= self.max_batches:
                    break
                images = [img.to(self.device) for img in images]
                self.current_bboxes = []
                for img, tgt in zip(images, targets):
                    boxes = tgt["boxes"].to(self.device)
                    h, w = img.shape[1:]
                    if boxes.numel() == 0:
                        self.current_bboxes.append([])
                        continue
                    boxes_norm = boxes.clone()
                    boxes_norm[:, 0::2] /= w
                    boxes_norm[:, 1::2] /= h
                    boxes_norm = boxes_norm.clamp(0, 1)
                    self.current_bboxes.append(boxes_norm.tolist())
        
                # 注册 hook
                for name, module in self.target_layers.items():
                    h = module.register_forward_hook(self._hook(name, unfold=True))
                    self.hooks.append(h)

                _ = self.model(images)

                for h in self.hooks:
                    h.remove()
        self.hooks = []
        
        # 处理残留 cache
        self._clear_feature_cache()

        # 生成特征子空间，保存组件/方差/均值（按组），截断由 VSPRegLoss 内部完成
        self.feature_spaces = {}
        for name, pcas in self.pca_ops.items():
            comps = []
            variances = []
            means = []
            for op in pcas:
                if not hasattr(op, "components_"):
                    continue
                comps.append(op.components_)              # [n_comp, Dim]
                variances.append(op.explained_variance_)  # [n_comp]
                means.append(op.mean_)                    # [Dim]

            if comps:
                comp_tensor = torch.stack(comps).float()     # [g, n_comp, Dim]
                var_tensor = torch.stack(variances).float()  # [g, n_comp]
                mean_tensor = torch.stack(means).float()     # [g, Dim]
                self.feature_spaces[name] = {
                    "components": comp_tensor,
                    "variances": var_tensor,
                    "means": mean_tensor,
                }

        save_path = self._get_save_path(task_id)
        torch.save(self.feature_spaces, save_path)
        print(f"[PCA] Feature spaces saved to {save_path}")
        torch.cuda.empty_cache()