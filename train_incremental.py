"""
Main training script for incremental object detection
Updated with PCA and VSPReg (Orthogonal Gradient Projection)
"""
import os
import argparse
from copy import deepcopy
import torch
import numpy as np
import random
import json
import datetime
from collections import OrderedDict

from models import FasterRCNNIncremental
from core import IncrementalTrainer, Evaluator
from core.pca import FeatureSpaceCalculator
from core.vspreg import VSPRegLoss, load_vsp_spaces
from core.prototypes import PrototypeReplayLoss
from datasets import build_voc_dataset, build_coco_dataset
from utils import load_config, setup_logger, print_config
from utils.config import save_config


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main(args):
    config = load_config(args.config)
    
    # 断点恢复设置
    start_task = args.start_task if hasattr(args, 'start_task') else 0
    resume_from = args.resume_from if hasattr(args, 'resume_from') else None
    output_dir_arg = args.output_dir if hasattr(args, 'output_dir') else None
    
    if start_task > 0 and resume_from is None:
        raise ValueError(f"start_task={start_task} requires --resume_from to specify checkpoint directory")
    
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    base_ckpt_dir = config['training']['checkpoint_dir']
    
    # 源目录（加载用）与目标目录（本次输出）分离
    src_checkpoint_dir = resume_from
    if output_dir_arg:
        final_checkpoint_dir = output_dir_arg
    else:
        exp_dir_name = f"exp_{timestamp}"
        final_checkpoint_dir = os.path.join(base_ckpt_dir, exp_dir_name)
    
    logger = setup_logger(name='incremental_training', log_dir='./logs')
    if resume_from:
        logger.info(f"Resuming from checkpoint directory: {resume_from}")
        logger.info(f"Starting from Task {start_task}")
        logger.info(f"Current run output directory: {final_checkpoint_dir}")
    else:
        logger.info(f"Starting training. Output: {final_checkpoint_dir}")
    
    config['training']['checkpoint_dir'] = final_checkpoint_dir
    os.makedirs(final_checkpoint_dir, exist_ok=True)
    
    config_save_path = os.path.join(final_checkpoint_dir, 'config.yaml')
    if not os.path.exists(config_save_path):
        save_config(config, config_save_path)
    
    print_config(config)
    set_seed(42)
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    
    # Build model
    min_size = config['model'].get('min_size', 800)
    max_size = config['model'].get('max_size', 1333)
    
    model = FasterRCNNIncremental(
        # num_classes=config['model']['num_classes'],
        num_classes=len(config['dataset']['task_splits'][0])+1,
        backbone=config['model']['backbone'],
        pretrained=config['model']['pretrained'],
        pretrained_path=config['model'].get('pretrained_path', None),
        min_size=min_size,
        max_size=max_size
    )
    
    # 获取数据集名称（需要在加载checkpoint之前）
    dataset_name = config['dataset']['name']
    num_tasks = len(config['dataset']['task_splits'])
    
    # 如果从断点恢复，加载之前任务的模型
    if start_task > 0:
        # 加载最后一个任务的checkpoint（从源目录）
        prev_task = start_task - 1
        if src_checkpoint_dir is None:
            raise ValueError("resume_from must be provided when start_task > 0")
        prev_checkpoint_path = os.path.join(src_checkpoint_dir, f'task_{prev_task}', 'model_best.pth')
        if not os.path.exists(prev_checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {prev_checkpoint_path}. Cannot resume from task {start_task}.")
        
        logger.info(f"Loading checkpoint from Task {prev_task}: {prev_checkpoint_path}")
        checkpoint = torch.load(prev_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Model loaded successfully. Current num_classes: {model.num_classes}")
        
        # 如果之前任务有扩展分类器，需要确保模型已经扩展
        cumulative_classes = sum(len(config['dataset']['task_splits'][i]) for i in range(start_task))
        if dataset_name == 'voc':
            expected_classes = cumulative_classes + 1  # +1 for background
        else:  # coco
            expected_classes = cumulative_classes + 1  # +1 for background
        
        if model.num_classes < expected_classes:
            logger.warning(f"Model num_classes ({model.num_classes}) < expected ({expected_classes}). Expanding classifier...")
            num_new = expected_classes - model.num_classes
            model.expand_classifier(num_new)
    
    logger.info(f"Built model.")
    
    trainer = IncrementalTrainer(model, config, device)
    evaluator = Evaluator(model, config, device)
    
    # 初始化 PCA 和 VSPReg 处理器
    pca_calculator = FeatureSpaceCalculator(model, config)
    # 可控开关
    enable_pca = config['incremental'].get('enable_pca', True)
    enable_vspreg = config['incremental'].get('enable_vspreg', True)
    enable_pseudo_labels = config['incremental'].get('enable_pseudo_labels', True)
    enable_proto_replay = config['incremental'].get('enable_proto_replay', True)
    vsp_alpha = config['incremental'].get('vsp_alpha', 0.9)
    vsp_beta = config['incremental'].get('vsp_beta', 0.1)
    vsp_weight = config['incremental'].get('vsp_weight', 1.0)
    proto_replay_weight = config['incremental'].get('proto_replay_weight', 1.0)
    proto_replay_use_base_model = config['incremental'].get('proto_replay_use_base_model', True)
    
    results_all_tasks = OrderedDict()
    
    # 如果从断点恢复，加载源目录的历史结果（仅作参考，不覆盖本次输出）
    if resume_from and src_checkpoint_dir:
        results_path = os.path.join(src_checkpoint_dir, 'results.json')
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                results_all_tasks = json.load(f)
            logger.info(f"Loaded previous results from {results_path} (source only)")
    
    for task_id in range(start_task, num_tasks):
        logger.info(f"\n{'='*80}\nTask {task_id}\n{'='*80}")

        # Copy base model
        if task_id > 0 and (enable_pseudo_labels or enable_vspreg or enable_proto_replay):
            base_model = deepcopy(model)
            base_model.eval()
            base_model.model.roi_heads.score_threshold = 0.5
            for name, parameter in base_model.named_parameters():
                parameter.requires_grad_(False)
        else:
            base_model = None
        
        # 1. Build Datasets
        if dataset_name == 'voc':
            train_dataset = build_voc_dataset(config, task_id, is_train=True, cumulative=False)
            val_dataset = build_voc_dataset(config, task_id, is_train=False, cumulative=False)
        elif dataset_name == 'coco':
            train_dataset = build_coco_dataset(config, task_id, is_train=True, cumulative=False)
            val_dataset = build_coco_dataset(config, task_id, is_train=False, cumulative=False)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        # 2. Apply VSPReg (Variance-Scaled Projection Regularization Loss)
        vsp_loss = None
        if enable_vspreg and task_id > 0:
            logger.info(f"[VSPReg] Loading PCA subspaces for Task {task_id-1} ...")
            pca_source_dir = src_checkpoint_dir if src_checkpoint_dir else config['training']['checkpoint_dir']
            subspaces = load_vsp_spaces(pca_source_dir, task_id - 1, device)
            components = {k: v['components'] for k, v in subspaces.items()}
            variances = {k: v['variances'] for k, v in subspaces.items()}
            means = {k: v['means'] for k, v in subspaces.items()}
            module_names = list(subspaces.keys())
            vsp_loss = VSPRegLoss(model, base_model, module_names, components, variances, means,
                                  alpha=vsp_alpha, beta=vsp_beta)
        
        # 2.5. Load Prototype Replay
        proto_replay_loss = None
        if enable_proto_replay and task_id > 0:
            proto_path = os.path.join(src_checkpoint_dir if src_checkpoint_dir else config['training']['checkpoint_dir'],
                                     f'prototypes_task_{task_id-1}.pt')
            if os.path.exists(proto_path):
                logger.info(f"[Prototype Replay] Loading prototypes from Task {task_id-1}...")
                proto_data = torch.load(proto_path, map_location=device)
                prototypes = proto_data['prototypes']
                proto_replay_loss = PrototypeReplayLoss(
                    model, base_model, prototypes, device,
                    use_base_model=proto_replay_use_base_model
                )
                logger.info(f"[Prototype Replay] Loaded {sum(p.shape[0] if p is not None else 0 for p in prototypes)} prototypes")
            else:
                logger.warning(f"[Prototype Replay] Prototype file not found: {proto_path}. Skipping prototype replay.")
        
        # 3. Expand Classifier
        if task_id > 0:
            num_new_classes = len(config['dataset']['task_splits'][task_id])
            model.expand_classifier(num_new_classes)
        
        # 4. Train
        best_model_path = trainer.train_task(task_id, train_dataset, val_dataset,
                                             evaluator=evaluator,
                                             base_model=base_model if enable_pseudo_labels else None,
                                             vsp_loss=vsp_loss, vsp_weight=vsp_weight if enable_vspreg else 0.0,
                                             proto_replay_loss=proto_replay_loss,
                                             proto_replay_weight=proto_replay_weight if enable_proto_replay else 0.0)
        
        # 5. Load Best Model
        if best_model_path and os.path.exists(best_model_path):
            logger.info(f"Loading best model for evaluation/PCA...")
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        # 6. Run PCA (Compute & Save Feature Space)
        if enable_pca and task_id < num_tasks - 1:
            pca_path = pca_calculator._get_save_path(task_id)
            if os.path.exists(pca_path) and task_id < start_task:
                logger.info(f"[PCA] Feature space for Task {task_id} already exists. Skipping PCA computation.")
            else:
                logger.info(f"[PCA] Calculating Feature Space for Task {task_id}...")
            from datasets.voc import collate_fn 
            pca_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=4, shuffle=True, num_workers=4, collate_fn=collate_fn
            )
            pca_calculator.compute_and_save(pca_loader, task_id=task_id)
        
        # 6.5. Generate Prototypes (for next task)
        if enable_proto_replay and task_id < num_tasks - 1:
            proto_path = os.path.join(final_checkpoint_dir, f'prototypes_task_{task_id}.pt')
            if os.path.exists(proto_path) and task_id < start_task:
                logger.info(f"[Prototype] Prototypes for Task {task_id} already exist. Skipping generation.")
            else:
                logger.info(f"[Prototype] Generating prototypes for Task {task_id}...")
                try:
                    import subprocess
                    import sys
                    tools_dir = os.path.join(os.path.dirname(__file__), 'tools')
                    generate_script = os.path.join(tools_dir, 'generate_prototypes.py')
                    
                    cmd = [
                        sys.executable, generate_script,
                        '--model', best_model_path,
                        '--config', args.config,
                        '--output', proto_path,
                        '--device', str(device),
                        '--num_protos', str(config['incremental'].get('num_protos_per_class', 10)),
                        '--iou_threshold', str(config['incremental'].get('proto_iou_threshold', 0.5)),
                        '--task_id', str(task_id)
                    ]
                    subprocess.run(cmd, check=True)
                    logger.info(f"[Prototype] Prototypes saved to {proto_path}")
                except Exception as e:
                    logger.error(f"[Prototype] Failed to generate prototypes: {e}")
                    import traceback
                    traceback.print_exc()
        
        # 7. Comprehensive Evaluation
        logger.info(f"Evaluating Task {task_id}...")
        
        # (A) New Task Evaluation (task_X_new)
        if dataset_name == 'voc':
            test_new = build_voc_dataset(config, task_id, is_train=False, cumulative=False)
        else:
            test_new = build_coco_dataset(config, task_id, is_train=False, cumulative=False)
            
        res_new = evaluator.evaluate(test_new, task_id)
        
        # Format "class_ap" keys as strings for JSON
        res_new['class_ap'] = {str(k): v for k, v in res_new['class_ap'].items()}
        results_all_tasks[f'task_{task_id}_new'] = res_new
        
        # (B) Global Evaluation (task_X_global)
        # Evaluate on all classes seen so far (Task 0 ... Task current)
        logger.info(f"  [Eval] Global (Task 0..{task_id})...")
        if dataset_name == 'voc':
            test_global = build_voc_dataset(config, task_id, is_train=False, cumulative=True)
        else:
            test_global = build_coco_dataset(config, task_id, is_train=False, cumulative=True)
            
        res_global = evaluator.evaluate(test_global, task_id)
        res_global['class_ap'] = {str(k): v for k, v in res_global['class_ap'].items()}
        results_all_tasks[f'task_{task_id}_global'] = res_global
        
        # (C) Previous Tasks Evaluation (Forgetting Check)
        if task_id > 0:
            logger.info(f"  [Eval] Previous Tasks (Forgetting Check)...")
            for prev in range(task_id):
                if dataset_name == 'voc':
                    test_old = build_voc_dataset(config, prev, is_train=False, cumulative=False)
                else:
                    test_old = build_coco_dataset(config, prev, is_train=False, cumulative=False)
                
                res_old = evaluator.evaluate(test_old, prev)
                res_old['class_ap'] = {str(k): v for k, v in res_old['class_ap'].items()}
                results_all_tasks[f'task_{task_id}_on_task_{prev}'] = res_old
        
        # Save Results
        res_path = os.path.join(final_checkpoint_dir, 'results.json')
        with open(res_path, 'w') as f:
            def convert(o): return float(o) if isinstance(o, np.float32) else o
            json.dump(results_all_tasks, f, indent=2, default=convert)
        
        logger.info(f"Results saved to: {res_path}")

    # Summary
    print("\n" + "="*100)
    print("TRAINING & EVALUATION COMPLETE")
    print("="*100)

if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('yyl-train-rcnn')
    parser = argparse.ArgumentParser(description='Incremental Learning Training Script')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to configuration YAML file')
    parser.add_argument('--start_task', type=int, default=0,
                        help='Start training from this task (0-indexed). Requires --resume_from.')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Checkpoint directory to resume from (e.g., ./checkpoints_voc/exp_20251215_162841)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for current run. If not set, a new exp_<timestamp> will be created.')
    args = parser.parse_args()
    main(args)