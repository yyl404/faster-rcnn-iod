"""
PASCAL VOC dataset loader for incremental learning
"""
import os
import warnings
import torch
from torch.utils.data import Dataset
from PIL import Image
import xml.etree.ElementTree as ET
import numpy as np
from typing import Dict, List, Sequence, Tuple

# 全局类别定义，便于数据划分与解析共用
VOC_CLASSES: List[str] = [
    '__background__',
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
    'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]
VOC_CLASS_TO_IDX: Dict[str, int] = {cls: idx for idx, cls in enumerate(VOC_CLASSES)}

# 缓存拆分结果，避免重复解析
_SPLIT_CACHE: Dict[Tuple[str, str, str, Tuple[Tuple[int, ...], ...]], List[List[Tuple[str, str]]]] = {}


def _extract_labels(ann_path: str) -> Sequence[int]:
    """从 VOC 标注文件中提取类别标签索引"""
    if not os.path.exists(ann_path):
        return []
    try:
        tree = ET.parse(ann_path)
    except ET.ParseError:
        return []
    root = tree.getroot()
    labels = []
    for obj in root.findall('object'):
        difficult = obj.find('difficult')
        if difficult is not None and int(difficult.text) == 1:
            continue
        class_name = obj.find('name').text
        if class_name in VOC_CLASS_TO_IDX:
            labels.append(VOC_CLASS_TO_IDX[class_name])
    return labels


def build_incremental_image_splits(root: str, year: str, image_set: str,
                                   task_splits: Sequence[Sequence[int]]) -> List[List[Tuple[str, str]]]:
    """
    按增量任务划分图像列表。依据图像包含的类别，将图像分配给 ratio 最低的相关任务。
    返回格式：List[task_id][(year, file_name)]
    """
    cache_key = (root, year, image_set, tuple(tuple(s) for s in task_splits))
    if cache_key in _SPLIT_CACHE:
        return _SPLIT_CACHE[cache_key]

    years = year.split('0712') if '0712' in year else [year]
    records: List[Tuple[str, str]] = []
    for y in years:
        y = y or '2007'
        voc_root = os.path.join(root, f'VOC{y}')
        image_set_file = os.path.join(voc_root, 'ImageSets', 'Main', f'{image_set}.txt')
        if not os.path.exists(image_set_file):
            continue
        with open(image_set_file, 'r') as f:
            file_names = [x.strip() for x in f.readlines()]
        records.extend([(y, fn) for fn in file_names])

    num_tasks = len(task_splits)
    ratio = [0.0 for _ in range(num_tasks)]
    task_image_ids: List[List[Tuple[str, str]]] = [[] for _ in range(num_tasks)]

    for y, file_name in records:
        ann_path = os.path.join(root, f'VOC{y}', 'Annotations', f'{file_name}.xml')
        labels = _extract_labels(ann_path)
        if not labels:
            continue

        related_tasks = []
        for idx, cls_ids in enumerate(task_splits):
            if any(lbl in cls_ids for lbl in labels):
                related_tasks.append(idx)

        if not related_tasks:
            continue

        # 选择当前 ratio 最低的相关任务
        target_task = min(related_tasks, key=lambda t: ratio[t])
        task_image_ids[target_task].append((y, file_name))
        task_class_count = max(1, len(task_splits[target_task]))
        ratio[target_task] = len(task_image_ids[target_task]) / float(task_class_count)

    _SPLIT_CACHE[cache_key] = task_image_ids
    return task_image_ids


class VOCIncrementalDataset(Dataset):
    def __init__(self, root, year='2007', image_set='trainval', 
                 task_classes=None, transforms=None, task_id=0,
                 task_splits=None, image_ids: List[Tuple[str, str]] = None):
        self.root = root
        self.year = year
        self.image_set = image_set
        self.transforms = transforms
        self.task_classes = task_classes
        self.task_id = task_id
        self.task_splits = task_splits
        self.provided_image_ids = image_ids
        
        # VOC class names (20 classes + background)
        self.classes = VOC_CLASSES
        self.class_to_idx = VOC_CLASS_TO_IDX
        
        self.images = []
        self.annotations = []
        self._load_dataset()
    
    def _load_dataset(self):
        if self.provided_image_ids is not None:
            # 已经由外部按任务划分好的 (year, file_name) 列表
            records = self.provided_image_ids
        else:
            years = self.year.split('0712') if '0712' in self.year else [self.year]
            records = []
            for year in years:
                year = year or '2007'
                voc_root = os.path.join(self.root, f'VOC{year}')
                image_set_file = os.path.join(voc_root, 'ImageSets', 'Main', f'{self.image_set}.txt')
                
                if not os.path.exists(image_set_file):
                    continue
                
                with open(image_set_file, 'r') as f:
                    file_names = [x.strip() for x in f.readlines()]
                    records.extend([(year, fn) for fn in file_names])
            
        for year, file_name in records:
            year = year or '2007'
            voc_root = os.path.join(self.root, f'VOC{year}')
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
            if class_name not in self.class_to_idx:
                warnings.warn(f"Encountered unexpected class name {class_name}, skipped")
                continue
            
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
    
    # 预先划分每个增量任务对应的图像列表
    task_image_splits = build_incremental_image_splits(root, year, image_set, task_splits)
    if cumulative:
        selected_image_ids = []
        for i in range(task_id + 1):
            selected_image_ids.extend(task_image_splits[i])
    else:
        selected_image_ids = task_image_splits[task_id]
    
    if cumulative:
        for i in range(task_id + 1):
            task_classes.extend(task_splits[i])
    else:
        task_classes = task_splits[task_id]
    
    transforms = get_transform(is_train)
    
    return VOCIncrementalDataset(
        root=root, year=year, image_set=image_set,
        task_classes=task_classes, transforms=transforms,
        task_id=task_id, task_splits=task_splits, image_ids=selected_image_ids
    )

def collate_fn(batch):
    return tuple(zip(*batch))