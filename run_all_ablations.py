"""
Automated Ablation Study Script (User Corrected Logic)
逻辑修正：
- 测试集：Task 0 Test Set (验证旧知识遗忘)。
- "Maintain/Fixed"：指固定使用 Task 0 (Oldest/Original) 的组件。
- "Switch"：指遍历 Task 0, Task 1, Task 2 的组件。

具体配置：
- Exp 1: RPN=Task0 (Fixed), Head=Iter, Feat=Iter (Follow Head)
- Exp 2: RPN=Task0 (Fixed), Reg=Task0 (Fixed), Cls=Iter, Feat=Iter (Follow Cls)
- Exp 3: Cls=Task0 (Fixed), RPN/Reg/Feat=Iter
- Exp 4: Head=Task0 (Fixed), RPN/Feat=Iter
- Exp 5: Head=Task0 (Fixed), Feat=Task0 (Fixed), RPN=Iter
"""
import torch
import torch.nn as nn
import argparse
import os
import copy
import json
import csv
import pandas as pd
from collections import OrderedDict
from models import FasterRCNNIncremental
from datasets import build_voc_dataset, build_coco_dataset
from core import Evaluator
from utils import load_config

# ==============================================================================
# 1. 混合模型与手术逻辑
# ==============================================================================

class HybridModel(nn.Module):
    def __init__(self, model_rpn, model_feature, model_head):
        super().__init__()
        self.model_rpn = model_rpn          # 提供 Proposals
        self.model_feature = model_feature  # 提供 RoI Pooling 的输入特征
        self.model_head = model_head        # 提供 RoI Head (分类/回归)
        self.training = False

    def __call__(self, images, targets=None):
        return self.forward(images, targets)

    def to(self, device):
        self.model_rpn.to(device)
        self.model_feature.to(device)
        self.model_head.to(device)
        return self

    def eval(self):
        self.model_rpn.eval()
        self.model_feature.eval()
        self.model_head.eval()
        return self

    def forward(self, images, targets=None):
        # 使用 Head 模型的 Transform 处理图片
        original_image_sizes = [img.shape[-2:] for img in images]
        images_list, targets = self.model_head.model.transform(images, targets)

        # Path A: RPN Proposals
        features_for_rpn = self.model_rpn.model.backbone(images_list.tensors)
        if isinstance(features_for_rpn, torch.Tensor): features_for_rpn = {'0': features_for_rpn}
        proposals, _ = self.model_rpn.model.rpn(images_list, features_for_rpn, targets)

        # Path B: RoI Features
        features_for_roi = self.model_feature.model.backbone(images_list.tensors)
        if isinstance(features_for_roi, torch.Tensor): features_for_roi = {'0': features_for_roi}

        # Path C: RoI Head 推理
        detections, _ = self.model_head.model.roi_heads(
            features_for_roi, 
            proposals, 
            images_list.image_sizes
        )

        detections = self.model_head.model.transform.postprocess(
            detections, images_list.image_sizes, original_image_sizes
        )
        return detections

def load_model_cached(path, config, device, cache):
    if path in cache: return cache[path]
    if not os.path.exists(path): raise FileNotFoundError(f"Checkpoint not found: {path}")
    
    print(f"  [IO] Loading: {os.path.basename(path)}")
    checkpoint = torch.load(path, map_location='cpu')
    num_classes = checkpoint.get('num_classes', config['model']['num_classes'])
    backbone = checkpoint.get('backbone', config['model']['backbone'])
    
    model = FasterRCNNIncremental(num_classes=num_classes, backbone=backbone, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    cache[path] = model
    return model

def surgery_roi_head(base_model, cls_source_model=None, reg_source_model=None):
    """手术：替换 Cls 或 Reg 层"""
    new_model = copy.deepcopy(base_model)
    box_predictor = new_model.model.roi_heads.box_predictor
    
    if cls_source_model:
        src_cls = cls_source_model.model.roi_heads.box_predictor.cls_score
        dst_cls = box_predictor.cls_score
        if src_cls.weight.shape == dst_cls.weight.shape:
            dst_cls.weight.data.copy_(src_cls.weight.data)
            dst_cls.bias.data.copy_(src_cls.bias.data)
    
    if reg_source_model:
        src_reg = reg_source_model.model.roi_heads.box_predictor.bbox_pred
        dst_reg = box_predictor.bbox_pred
        if src_reg.weight.shape == dst_reg.weight.shape:
            dst_reg.weight.data.copy_(src_reg.weight.data)
            dst_reg.bias.data.copy_(src_reg.bias.data)
            
    return new_model

# ==============================================================================
# 2. 实验执行逻辑
# ==============================================================================

def run_experiment(exp_name, config, device, dataset, cache, 
                   path_rpn, path_feat, path_head_base, path_head_cls=None, path_head_reg=None):
    # 加载组件
    model_rpn = load_model_cached(path_rpn, config, device, cache)
    model_feat = load_model_cached(path_feat, config, device, cache)
    base = load_model_cached(path_head_base, config, device, cache)
    cls_src = load_model_cached(path_head_cls, config, device, cache) if path_head_cls else None
    reg_src = load_model_cached(path_head_reg, config, device, cache) if path_head_reg else None
    
    if cls_src or reg_src:
        model_head = surgery_roi_head(base, cls_src, reg_src)
    else:
        model_head = base

    hybrid_model = HybridModel(model_rpn, model_feat, model_head)
    
    evaluator = Evaluator(hybrid_model, config, device)
    results = evaluator.evaluate(dataset, task_id=None) 
    return results

def main(args):
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 确定模型路径
    path_t0 = os.path.join(args.checkpoint_dir, 'task_0/model_best.pth')
    path_t1 = os.path.join(args.checkpoint_dir, 'task_1/model_best.pth')
    path_t2 = os.path.join(args.checkpoint_dir, 'task_2/model_best.pth')
    
    models = {
        '0': path_t0, # Task 0 (Oldest)
        '1': path_t1, # Task 1 (Middle)
        '2': path_t2  # Task 2 (Latest)
    }
    
    # 验证文件存在
    for k, p in models.items():
        if not os.path.exists(p):
            print(f"[Error] Model Task {k} not found at {p}")
            return

    # 2. 准备测试数据
    print(f"\nPreparing Test Dataset (Eval on Task {args.eval_task_id})...")
    if config['dataset']['name'] == 'voc':
        test_dataset = build_voc_dataset(config, args.eval_task_id, is_train=False)
    else:
        test_dataset = build_coco_dataset(config, args.eval_task_id, is_train=False)
    
    model_cache = {}
    results_list = []
    
    # 遍历顺序：Task 0 -> Task 1 -> Task 2
    tasks = ['0', '1', '2']
    
    print("\n" + "="*80)
    print(f"STARTING ABLATION STUDY (Logic: Fix Task0 components, Switch others)")
    print("="*80)

    # -----------------------------------------------------------
    # Exp 1: Switch RoI Head
    # Logic: RPN=Task0 (Fixed), Head=Iter, Feat=Iter (Follow Head)
    # -----------------------------------------------------------
    for t in tasks:
        exp_id = f"Exp1_Head_T{t}"
        print(f"\n>> {exp_id}: RPN=T0, Feat=T{t}, Head=T{t}")
        res = run_experiment(exp_id, config, device, test_dataset, model_cache,
                             path_rpn=models['0'],      # Fixed RPN (Task 0)
                             path_feat=models[t],       # Feat follows Head
                             path_head_base=models[t])  # Iterate Head
        results_list.append({"Experiment": "1: Switch Head", "Variant": f"Task {t}", "mAP": res['mAP'], "AP50": res.get('AP50', 0)})

    # -----------------------------------------------------------
    # Exp 2: Switch Cls (Maintain Reg)
    # Logic: RPN=Task0, Reg=Task0, Cls=Iter, Feat=Iter (Follow Cls)
    # -----------------------------------------------------------
    for t in tasks:
        exp_id = f"Exp2_Cls_T{t}"
        print(f"\n>> {exp_id}: RPN=T0, Reg=T0, Cls=T{t}, Feat=T{t}")
        res = run_experiment(exp_id, config, device, test_dataset, model_cache,
                             path_rpn=models['0'],
                             path_feat=models[t],        # Feat follows Cls
                             path_head_base=models['0'], # Reg Fixed (Task 0)
                             path_head_cls=models[t])    # Iterate Cls
        results_list.append({"Experiment": "2: Switch Cls", "Variant": f"Task {t}", "mAP": res['mAP'], "AP50": res.get('AP50', 0)})

    # -----------------------------------------------------------
    # Exp 3: Maintain Cls (Switch Backbone/RPN/Reg)
    # Logic: Cls=Task0 (Fixed), RPN/Reg/Feat=Iter
    # -----------------------------------------------------------
    for t in tasks:
        exp_id = f"Exp3_Src_T{t}"
        print(f"\n>> {exp_id}: Feat/RPN/Reg=T{t}, Cls=T0(Fixed)")
        res = run_experiment(exp_id, config, device, test_dataset, model_cache,
                             path_rpn=models[t],
                             path_feat=models[t],        
                             path_head_base=models[t],   # Reg follows Iter
                             path_head_cls=models['0'])  # Cls Fixed (Task 0)
        results_list.append({"Experiment": "3: Maintain Cls", "Variant": f"Task {t}", "mAP": res['mAP'], "AP50": res.get('AP50', 0)})

    # -----------------------------------------------------------
    # Exp 4: Maintain Head (Switch Backbone/RPN)
    # Logic: Head=Task0 (Fixed), RPN/Feat=Iter
    # -----------------------------------------------------------
    for t in tasks:
        exp_id = f"Exp4_Feat_T{t}"
        print(f"\n>> {exp_id}: Feat/RPN=T{t}, Head=T0(Fixed)")
        res = run_experiment(exp_id, config, device, test_dataset, model_cache,
                             path_rpn=models[t],
                             path_feat=models[t],
                             path_head_base=models['0']) # Head Fixed (Task 0)
        results_list.append({"Experiment": "4: Maintain Head", "Variant": f"Task {t}", "mAP": res['mAP'], "AP50": res.get('AP50', 0)})

    # -----------------------------------------------------------
    # Exp 5: Feature Alignment
    # Logic: Head=Task0 (Fixed), Feat=Task0 (Fixed), RPN=Iter
    # Document: "Switch RPN... but uniformly use features from Backbone-1 (here Task 0)"
    # -----------------------------------------------------------
    for t in tasks:
        exp_id = f"Exp5_RPN_T{t}"
        print(f"\n>> {exp_id}: RPN=T{t}, Feat=T0(Fixed), Head=T0(Fixed)")
        res = run_experiment(exp_id, config, device, test_dataset, model_cache,
                             path_rpn=models[t],         # Iterate RPN
                             path_feat=models['0'],      # Feat Fixed (Task 0)
                             path_head_base=models['0']) # Head Fixed (Task 0)
        results_list.append({"Experiment": "5: Feat Align", "Variant": f"Task {t}", "mAP": res['mAP'], "AP50": res.get('AP50', 0)})

    # ==============================================================================
    # 3. 输出汇总
    # ==============================================================================
    print("\n" + "="*80)
    print("FINAL ABLATION RESULTS SUMMARY")
    print("Mapping: Task 0=Oldest, Task 1=Middle, Task 2=Latest")
    print("="*80)
    
    header = f"{'Experiment':<20} | {'Variant':<10} | {'mAP':<8} | {'AP50':<8}"
    print(header)
    print("-" * len(header))
    for r in results_list:
        print(f"{r['Experiment']:<20} | {r['Variant']:<10} | {r['mAP']:.4f}   | {r['AP50']:.4f}")

    save_path = os.path.join(args.checkpoint_dir, 'ablation_final_matrix.csv')
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["Experiment", "Variant", "mAP", "AP50"])
        writer.writeheader()
        writer.writerows(results_list)
    print(f"\nSaved full results to: {save_path}")
    print("="*80 + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run All Ablation Experiments (3 Stages)')
    parser.add_argument('--config', type=str, required=True, help='Config file path')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints_voc1', 
                        help='Root dir containing task_0, task_1, task_2 folders')
    parser.add_argument('--eval_task_id', type=int, default=0, 
                        help='Task ID for Test Set (0=Old Classes)')
    
    args = parser.parse_args()
    main(args)