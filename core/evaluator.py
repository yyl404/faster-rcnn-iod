"""
Evaluator for object detection
"""
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from collections import defaultdict


class Evaluator:
    """
    Evaluator for object detection using mAP metric (COCO style: AP, AP50, AP75)
    """
    def __init__(self, model, config, device='cuda'):
        self.model = model
        self.config = config
        self.device = device
        
        self.model.to(self.device)
    
    def evaluate(self, dataset, task_id=None):
        """
        Evaluate model on dataset and calculate COCO-style metrics
        """
        print(f"\n{'='*60}")
        print(f"Evaluating{' Task ' + str(task_id) if task_id is not None else ''}")
        print(f"{'='*60}\n")
        
        self.model.eval()
        
        # Create dataloader
        from datasets.voc import collate_fn
        test_loader = DataLoader(
            dataset,
            batch_size=self.config['evaluation']['batch_size'],
            shuffle=False,
            num_workers=self.config['training']['num_workers'],
            collate_fn=collate_fn
        )
        
        # Collect predictions and ground truths
        all_predictions = []
        all_ground_truths = []
        
        with torch.no_grad():
            for images, targets in tqdm(test_loader, desc="Evaluating"):
                images = [img.to(self.device) for img in images]
                predictions = self.model(images)
                
                predictions = [{k: v.cpu() for k, v in pred.items()} for pred in predictions]
                targets = [{k: v.cpu() for k, v in t.items()} for t in targets]
                
                all_predictions.extend(predictions)
                all_ground_truths.extend(targets)
        
        # --- Calculate Metrics ---
        # 1. Calculate AP50
        results_50 = self._compute_map(all_predictions, all_ground_truths, iou_threshold=0.5)
        ap50 = results_50['mAP']
        
        # 2. Calculate AP75
        results_75 = self._compute_map(all_predictions, all_ground_truths, iou_threshold=0.75)
        ap75 = results_75['mAP']
        
        # 3. Calculate COCO mAP (0.5:0.95 step 0.05)
        thresholds = np.arange(0.5, 0.96, 0.05)
        ap_list = []
        for iou in thresholds:
            # Optimize: for 0.5 and 0.75 we already have results
            if np.isclose(iou, 0.5):
                ap_list.append(ap50)
            elif np.isclose(iou, 0.75):
                ap_list.append(ap75)
            else:
                res = self._compute_map(all_predictions, all_ground_truths, iou_threshold=iou)
                ap_list.append(res['mAP'])
        
        coco_map = np.mean(ap_list)
        
        results = {
            'mAP': coco_map,        # COCO style mAP (0.5:0.95)
            'AP50': ap50,           # VOC style mAP (0.5)
            'AP75': ap75,           # Strict metric
            'class_ap': results_50['class_ap']  # Report class breakdown for AP50
        }
        
        # Print results
        print(f"\nEvaluation Results:")
        print(f"  AP (0.5:0.95): {coco_map:.4f}")
        print(f"  AP50         : {ap50:.4f}")
        print(f"  AP75         : {ap75:.4f}")
        
        if 'class_ap' in results:
            print("\nPer-class AP50:")
            for class_id, ap in results['class_ap'].items():
                print(f"  Class {class_id}: {ap:.4f}")
        
        return results
    
    def _compute_map(self, predictions, ground_truths, iou_threshold=0.5):
        """Compute mAP at specific IoU threshold"""
        class_predictions = defaultdict(list)
        class_ground_truths = defaultdict(list)
        
        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            if len(pred['boxes']) > 0:
                for box, label, score in zip(pred['boxes'], pred['labels'], pred['scores']):
                    class_predictions[label.item()].append({
                        'image_id': img_idx,
                        'box': box.numpy(),
                        'score': score.item()
                    })
            
            if len(gt['boxes']) > 0:
                for box, label in zip(gt['boxes'], gt['labels']):
                    if label.item() not in class_ground_truths:
                        class_ground_truths[label.item()] = defaultdict(list)
                    class_ground_truths[label.item()][img_idx].append({
                        'box': box.numpy(),
                        'detected': False
                    })
        
        class_ap = {}
        for class_id in class_ground_truths.keys():
            if class_id not in class_predictions:
                class_ap[class_id] = 0.0
                continue
            
            preds = class_predictions[class_id]
            preds = sorted(preds, key=lambda x: x['score'], reverse=True)
            total_gts = sum(len(gts) for gts in class_ground_truths[class_id].values())
            
            tp = np.zeros(len(preds))
            fp = np.zeros(len(preds))
            
            for pred_idx, pred in enumerate(preds):
                img_id = pred['image_id']
                pred_box = pred['box']
                
                if img_id not in class_ground_truths[class_id]:
                    fp[pred_idx] = 1
                    continue
                
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, gt in enumerate(class_ground_truths[class_id][img_id]):
                    iou = self._compute_iou(pred_box, gt['box'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                if best_iou >= iou_threshold:
                    if not class_ground_truths[class_id][img_id][best_gt_idx]['detected']:
                        tp[pred_idx] = 1
                        class_ground_truths[class_id][img_id][best_gt_idx]['detected'] = True
                    else:
                        fp[pred_idx] = 1
                else:
                    fp[pred_idx] = 1
            
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            recalls = tp_cumsum / max(total_gts, 1)
            precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
            
            ap = self._compute_ap(recalls, precisions)
            class_ap[class_id] = ap
        
        if len(class_ap) > 0:
            mAP = np.mean(list(class_ap.values()))
        else:
            mAP = 0.0
        
        return {'mAP': mAP, 'class_ap': class_ap}
    
    def _compute_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        return intersection / max(union, 1e-6)
    
    def _compute_ap(self, recalls, precisions):
        recalls = np.concatenate([[0], recalls, [1]])
        precisions = np.concatenate([[0], precisions, [0]])
        for i in range(len(precisions) - 2, -1, -1):
            precisions[i] = max(precisions[i], precisions[i + 1])
        
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11.0
        return ap