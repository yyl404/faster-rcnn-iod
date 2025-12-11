"""
PASCAL VOC dataset loader for incremental learning
"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import xml.etree.ElementTree as ET
import numpy as np


class VOCIncrementalDataset(Dataset):
    def __init__(self, root, year='2007', image_set='trainval', 
                 task_classes=None, transforms=None):
        self.root = root
        self.year = year
        self.image_set = image_set
        self.transforms = transforms
        self.task_classes = task_classes
        
        # VOC class names (20 classes + background)
        self.classes = [
            '__background__', 
            'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
            'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
            'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
        ]
        
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.images = []
        self.annotations = []
        self._load_dataset()
    
    def _load_dataset(self):
        years = self.year.split('0712') if '0712' in self.year else [self.year]
        for year in years:
            if not year: year = '2007'
            voc_root = os.path.join(self.root, f'VOC{year}')
            image_set_file = os.path.join(voc_root, 'ImageSets', 'Main', f'{self.image_set}.txt')
            
            if not os.path.exists(image_set_file):
                continue
            
            with open(image_set_file, 'r') as f:
                file_names = [x.strip() for x in f.readlines()]
            
            for file_name in file_names:
                img_path = os.path.join(voc_root, 'JPEGImages', f'{file_name}.jpg')
                ann_path = os.path.join(voc_root, 'Annotations', f'{file_name}.xml')
                if os.path.exists(img_path) and os.path.exists(ann_path):
                    self.images.append(img_path)
                    self.annotations.append(ann_path)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        ann_path = self.annotations[idx]
        
        img = Image.open(img_path).convert('RGB')
        # 【修复】这里将 idx 作为 image_id 传递进去
        target = self._parse_annotation(ann_path, idx)
        
        if self.task_classes is not None:
            keep_indices = []
            for i, label in enumerate(target['labels']):
                if label.item() in self.task_classes:
                    keep_indices.append(i)
            
            if len(keep_indices) == 0:
                target['boxes'] = torch.zeros((0, 4), dtype=torch.float32)
                target['labels'] = torch.zeros((0,), dtype=torch.int64)
                target['area'] = torch.zeros((0,), dtype=torch.float32)
                target['iscrowd'] = torch.zeros((0,), dtype=torch.int64)
            else:
                target['boxes'] = target['boxes'][keep_indices]
                target['labels'] = target['labels'][keep_indices]
                target['area'] = target['area'][keep_indices]
                target['iscrowd'] = target['iscrowd'][keep_indices]
        
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        
        return img, target
    
    # 【修复】增加 image_id 参数
    def _parse_annotation(self, ann_path, image_id):
        tree = ET.parse(ann_path)
        root = tree.getroot()
        boxes = []
        labels = []
        iscrowd = []
        
        for obj in root.findall('object'):
            difficult = int(obj.find('difficult').text)
            if difficult == 1: continue
            
            class_name = obj.find('name').text
            if class_name not in self.class_to_idx: continue
            
            bbox = obj.find('bndbox')
            boxes.append([
                float(bbox.find('xmin').text), float(bbox.find('ymin').text),
                float(bbox.find('xmax').text), float(bbox.find('ymax').text)
            ])
            labels.append(self.class_to_idx[class_name])
            iscrowd.append(0)
        
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.zeros((0,), dtype=torch.float32)
        
        # 这里现在可以使用传入的 image_id 了
        return {'boxes': boxes, 'labels': labels, 'image_id': torch.tensor([image_id]), 'area': area, 'iscrowd': iscrowd}


def build_voc_dataset(config, task_id=0, is_train=True, cumulative=True):
    from .transforms import get_transform
    
    # 优先使用 test_data_root
    if not is_train and 'test_data_root' in config['dataset']:
        root = config['dataset']['test_data_root']
    else:
        root = config['dataset']['data_root']
        
    year = config['dataset']['year']
    image_set = config['dataset']['image_set'] if is_train else config['dataset']['test_set']
    
    task_splits = config['dataset']['task_splits']
    task_classes = []
    
    if cumulative:
        for i in range(task_id + 1):
            task_classes.extend(task_splits[i])
    else:
        task_classes = task_splits[task_id]
    
    transforms = get_transform(is_train)
    
    return VOCIncrementalDataset(
        root=root, year=year, image_set=image_set,
        task_classes=task_classes, transforms=transforms
    )

def collate_fn(batch):
    return tuple(zip(*batch))