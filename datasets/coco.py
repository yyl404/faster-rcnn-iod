"""
COCO dataset loader for incremental learning
"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from pycocotools.coco import COCO
import numpy as np


class COCOIncrementalDataset(Dataset):
    def __init__(self, root, ann_file, task_classes=None, transforms=None):
        self.root = root
        self.transforms = transforms
        self.task_classes = task_classes
        
        self.coco = COCO(ann_file)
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
            if w <= 0 or h <= 0: continue
            if ann['category_id'] not in self.coco_labels_to_continuous: continue
            
            label = self.coco_labels_to_continuous[ann['category_id']]
            if self.task_classes is not None and label not in self.task_classes: continue
            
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
    
    if cumulative:
        for i in range(task_id + 1):
            task_classes.extend([c + 1 for c in task_splits[i]])
    else:
        task_classes = [c + 1 for c in task_splits[task_id]]
    
    transforms = get_transform(is_train)
    return COCOIncrementalDataset(root=img_dir, ann_file=ann_file, task_classes=task_classes, transforms=transforms)

def collate_fn(batch):
    return tuple(zip(*batch))