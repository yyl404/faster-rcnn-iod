"""
Main training script for incremental object detection
Updated with PCA and VSPReg (Orthogonal Gradient Projection)
"""
import os
import argparse
import torch
import numpy as np
import random
import json
import datetime
from collections import OrderedDict

from models import FasterRCNNIncremental
from core import IncrementalTrainer, Evaluator
from core.pca import FeatureSpaceCalculator
from core.vspreg import VSPRegHandler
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
    
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    base_ckpt_dir = config['training']['checkpoint_dir']
    exp_dir_name = f"exp_{timestamp}"
    final_checkpoint_dir = os.path.join(base_ckpt_dir, exp_dir_name)
    config['training']['checkpoint_dir'] = final_checkpoint_dir
    os.makedirs(final_checkpoint_dir, exist_ok=True)
    
    config_save_path = os.path.join(final_checkpoint_dir, 'config.yaml')
    save_config(config, config_save_path)
    
    logger = setup_logger(name='incremental_training', log_dir='./logs')
    logger.info(f"Starting training. Output: {final_checkpoint_dir}")
    
    print_config(config)
    set_seed(42)
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    
    # Build model
    min_size = config['model'].get('min_size', 800)
    max_size = config['model'].get('max_size', 1333)
    
    model = FasterRCNNIncremental(
        num_classes=config['model']['num_classes'],
        backbone=config['model']['backbone'],
        pretrained=config['model']['pretrained'],
        pretrained_path=config['model'].get('pretrained_path', None),
        min_size=min_size,
        max_size=max_size
    )
    logger.info(f"Built model.")
    
    trainer = IncrementalTrainer(model, config, device)
    evaluator = Evaluator(model, config, device)
    
    # 初始化 PCA 和 VSPReg 处理器
    pca_calculator = FeatureSpaceCalculator(model, config)
    vsp_handler = VSPRegHandler(model, config)
    
    num_tasks = len(config['dataset']['task_splits'])
    results_all_tasks = OrderedDict()
    dataset_name = config['dataset']['name']
    
    for task_id in range(num_tasks):
        logger.info(f"\n{'='*80}\nTask {task_id}\n{'='*80}")
        
        # 1. Build Datasets
        if dataset_name == 'voc':
            train_dataset = build_voc_dataset(config, task_id, is_train=True, cumulative=False)
            val_dataset = build_voc_dataset(config, task_id, is_train=False, cumulative=False)
        elif dataset_name == 'coco':
            train_dataset = build_coco_dataset(config, task_id, is_train=True, cumulative=False)
            val_dataset = build_coco_dataset(config, task_id, is_train=False, cumulative=False)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        # 2. Apply VSPReg (Gradient Projection)
        if task_id > 0:
            logger.info(f"[VSPReg] Applying Gradient Projection for Task {task_id}...")
            vsp_handler.load_subspaces(current_task_id=task_id)
            vsp_handler.register_hooks()
        
        # 3. Expand Classifier
        if task_id > 0:
            num_new_classes = len(config['dataset']['task_splits'][task_id])
            model.expand_classifier(num_new_classes)
        
        # 4. Train
        best_model_path = trainer.train_task(task_id, train_dataset, val_dataset, evaluator=evaluator)
        
        # 训练结束后移除 VSPReg hook
        vsp_handler.remove_hooks()
        
        # 5. Load Best Model
        if best_model_path and os.path.exists(best_model_path):
            logger.info(f"Loading best model for evaluation/PCA...")
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        # 6. Run PCA (Compute & Save Feature Space)
        if task_id < num_tasks - 1:
            logger.info(f"[PCA] Calculating Feature Space for Task {task_id}...")
            from datasets.voc import collate_fn 
            pca_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=4, shuffle=True, num_workers=4, collate_fn=collate_fn
            )
            pca_calculator.compute_and_save(pca_loader, task_id=task_id)
        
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    main(args)