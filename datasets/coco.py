"""
COCO dataset loader for incremental learning
"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from pycocotools.coco import COCO
import numpy as np
from typing import Dict, List, Sequence, Tuple

# 缓存拆分结果，避免重复解析大文件
_SPLIT_CACHE: Dict[Tuple[str, Tuple[Tuple[int, ...], ...]], List[List[int]]] = {}


def build_incremental_image_splits(ann_file: str, task_splits: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    按增量任务划分 COCO 图像列表。基于图像包含的类别，将图像分配给相关任务中 ratio 最低的阶段。
    返回：List[task_id][img_id]
    """
    cache_key = (ann_file, tuple(tuple(s) for s in task_splits))
    if cache_key in _SPLIT_CACHE:
        return _SPLIT_CACHE[cache_key]

    coco = COCO(ann_file)
    img_ids = list(sorted(coco.imgs.keys()))

    coco_labels_to_continuous: Dict[int, int] = {}
    coco_categories = sorted(coco.getCatIds())
    for idx, cat_id in enumerate(coco_categories):
        coco_labels_to_continuous[cat_id] = idx + 1  # 1-based

    num_tasks = len(task_splits)
    ratio = [0.0 for _ in range(num_tasks)]
    task_image_ids: List[List[int]] = [[] for _ in range(num_tasks)]

    for img_id in img_ids:
        ann_ids = coco.getAnnIds(imgIds=img_id, iscrowd=False)
        if len(ann_ids) == 0:
            continue
        anns = coco.loadAnns(ann_ids)
        labels_minus1 = []
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id not in coco_labels_to_continuous:
                continue
            lbl = coco_labels_to_continuous[cat_id] - 1  # 与 task_splits 中的 0-based 对齐
            labels_minus1.append(lbl)
        if not labels_minus1:
            continue

        related = []
        for t_idx, cls_ids in enumerate(task_splits):
            if any(lbl in cls_ids for lbl in labels_minus1):
                related.append(t_idx)
        if not related:
            continue

        target_task = min(related, key=lambda t: ratio[t])
        task_image_ids[target_task].append(img_id)
        task_class_count = max(1, len(task_splits[target_task]))
        ratio[target_task] = len(task_image_ids[target_task]) / float(task_class_count)

    _SPLIT_CACHE[cache_key] = task_image_ids
    return task_image_ids


class COCOIncrementalDataset(Dataset):
    def __init__(self, root, ann_file, task_classes=None, transforms=None, image_ids: List[int] = None):
        self.root = root
        self.transforms = transforms
        self.task_classes = task_classes
        
        self.coco = COCO(ann_file)
        if image_ids is not None:
            self.ids = list(sorted(image_ids))
        else:
            self.ids = list(sorted(self.coco.imgs.keys()))
        
        self.coco_labels_to_continuous = {}
        coco_categories = sorted(self.coco.getCatIds())
        for idx, cat_id in enumerate(coco_categories):
            self.coco_labels_to_continuous[cat_id] = idx + 1
        
        self._filter_images()
    
    def _filter_images(self):
        valid_ids = []
        for img_id in self.ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
            if len(ann_ids) > 0:
                valid_ids.append(img_id)
        self.ids = valid_ids
    
    def __len__(self):
        return len(self.ids)
    
    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.root, img_info['file_name'])
        img = Image.open(img_path).convert('RGB')
        
        ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)
        
        boxes = []
        labels = []
        areas = []
        iscrowd = []
        
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w <= 0 or h <= 0:
                continue
            if ann['category_id'] not in self.coco_labels_to_continuous:
                continue
            
            label = self.coco_labels_to_continuous[ann['category_id']]
            if self.task_classes is not None and label not in self.task_classes:
                continue
            
            boxes.append([x, y, x + w, y + h])
            labels.append(label)
            areas.append(ann['area'])
            iscrowd.append(ann.get('iscrowd', 0))
        
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        
        target = {'boxes': boxes, 'labels': labels, 'image_id': torch.tensor([img_id]), 'area': areas, 'iscrowd': iscrowd}
        
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        return img, target


def build_coco_dataset(config, task_id=0, is_train=True, cumulative=True):
    from .transforms import get_transform
    data_root = config['dataset']['data_root']
    
    if is_train:
        ann_file = os.path.join(data_root, config['dataset']['train_ann'])
        img_dir = os.path.join(data_root, config['dataset']['train_img_dir'])
    else:
        ann_file = os.path.join(data_root, config['dataset']['val_ann'])
        img_dir = os.path.join(data_root, config['dataset']['val_img_dir'])
    
    task_splits = config['dataset']['task_splits']
    task_classes = []
    
    # 预划分每个增量任务的图像
    task_image_splits = build_incremental_image_splits(ann_file, task_splits)
    if cumulative:
        selected_image_ids = []
        for i in range(task_id + 1):
            selected_image_ids.extend(task_image_splits[i])
    else:
        selected_image_ids = task_image_splits[task_id]

    if cumulative:
        for i in range(task_id + 1):
            task_classes.extend([c + 1 for c in task_splits[i]])
    else:
        task_classes = [c + 1 for c in task_splits[task_id]]
    
    transforms = get_transform(is_train)
    return COCOIncrementalDataset(
        root=img_dir, ann_file=ann_file, task_classes=task_classes,
        transforms=transforms, image_ids=selected_image_ids
    )


def collate_fn(batch):
    return tuple(zip(*batch))