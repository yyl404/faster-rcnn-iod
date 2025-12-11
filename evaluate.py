"""
Evaluation script for incremental object detection
"""
import os
import argparse
import torch

from models import FasterRCNNIncremental
from core import Evaluator
from datasets import build_voc_dataset, build_coco_dataset
from utils import load_config, setup_logger


def main(args):
    # Load configuration
    config = load_config(args.config)
    
    # Setup logger
    logger = setup_logger(name='evaluation', log_dir='./logs')
    logger.info("Starting evaluation")
    
    # Set device
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Build model
    model = FasterRCNNIncremental(
        num_classes=config['model']['num_classes'],
        backbone=config['model']['backbone'],
        pretrained=False
    )
    
    # Load checkpoint
    if args.checkpoint:
        logger.info(f"Loading checkpoint from: {args.checkpoint}")
        model.load_checkpoint(args.checkpoint)
    else:
        logger.warning("No checkpoint provided, using random weights")
    
    model.to(device)
    
    # Create evaluator
    evaluator = Evaluator(model, config, device)
    
    # Determine which task to evaluate
    if args.task_id is not None:
        task_ids = [args.task_id]
    else:
        # Evaluate on all tasks
        task_ids = list(range(len(config['dataset']['task_splits'])))
    
    # Evaluate on each task
    all_results = {}
    
    for task_id in task_ids:
        logger.info(f"\nEvaluating on Task {task_id}")
        logger.info(f"Classes: {config['dataset']['task_splits'][task_id]}")
        
        # Build dataset
        dataset_name = config['dataset']['name']
        
        if dataset_name == 'voc':
            test_dataset = build_voc_dataset(config, task_id, is_train=False)
        elif dataset_name == 'coco':
            test_dataset = build_coco_dataset(config, task_id, is_train=False)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        logger.info(f"Test dataset size: {len(test_dataset)}")
        
        # Evaluate
        results = evaluator.evaluate(test_dataset, task_id)
        all_results[f'task_{task_id}'] = results
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("Evaluation Summary:")
    logger.info("="*60)
    
    for task_id in task_ids:
        mAP = all_results[f'task_{task_id}']['mAP']
        logger.info(f"Task {task_id} mAP: {mAP:.4f}")
    
    # Compute average mAP
    avg_mAP = sum(results['mAP'] for results in all_results.values()) / len(all_results)
    logger.info(f"\nAverage mAP: {avg_mAP:.4f}")
    logger.info("="*60 + "\n")
    
    # Save results
    if args.save_results:
        import json
        results_path = args.save_results
        
        results_json = {}
        for key, value in all_results.items():
            results_json[key] = {
                'mAP': float(value['mAP']),
                'class_ap': {str(k): float(v) for k, v in value['class_ap'].items()}
            }
        
        with open(results_path, 'w') as f:
            json.dump(results_json, f, indent=2)
        
        logger.info(f"Results saved to: {results_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Incremental Object Detection Model')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--task_id', type=int, default=None,
                        help='Task ID to evaluate (None for all tasks)')
    parser.add_argument('--save_results', type=str, default='./eval_results.json',
                        help='Path to save evaluation results')
    
    args = parser.parse_args()
    main(args)
