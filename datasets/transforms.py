"""
Data augmentation transforms for object detection
Enhanced with RandomCrop for better performance.
"""
import torch
import torchvision.transforms as T
from torchvision.transforms import functional as F
import random
import math
from PIL import Image

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

class ToTensor:
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target

class RandomHorizontalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            image = F.hflip(image)
            width = image.width if isinstance(image, Image.Image) else image.shape[-1]
            if "boxes" in target and len(target["boxes"]) > 0:
                boxes = target["boxes"]
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
                target["boxes"] = boxes
        return image, target

class RandomPhotometricDistort:
    def __init__(self):
        self.brightness = 0.125
        self.contrast = 0.5
        self.saturation = 0.5
        self.hue = 0.05

    def __call__(self, image, target):
        if isinstance(image, torch.Tensor): return image, target
        
        # Random brightness
        if random.random() < 0.5:
            delta = random.uniform(-self.brightness, self.brightness)
            image = F.adjust_brightness(image, 1 + delta)
        
        # Random contrast
        if random.random() < 0.5:
            delta = random.uniform(-self.contrast, self.contrast)
            image = F.adjust_contrast(image, 1 + delta)
            
        # Random saturation
        if random.random() < 0.5:
            delta = random.uniform(-self.saturation, self.saturation)
            image = F.adjust_saturation(image, 1 + delta)
            
        # Random hue
        if random.random() < 0.5:
            delta = random.uniform(-self.hue, self.hue)
            image = F.adjust_hue(image, delta)
            
        return image, target

class RandomIoUCrop:
    """
    随机裁剪增强：模拟 SSD/YOLO 的裁剪策略。
    裁剪后的图片必须包含物体的中心，或者随机裁剪。
    这能极大增加小目标的鲁棒性。
    """
    def __init__(self, min_scale=0.3, max_scale=1.0, min_aspect_ratio=0.5, max_aspect_ratio=2.0, trials=50):
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.trials = trials

    def __call__(self, image, target):
        # 50% 的概率不裁剪，保持原样
        if random.random() < 0.5:
            return image, target

        if isinstance(image, torch.Tensor): return image, target
        
        w, h = image.size
        boxes = target['boxes']
        labels = target['labels']
        
        # 尝试裁剪 trials 次
        for _ in range(self.trials):
            # 1. 随机生成裁剪框参数
            scale = random.uniform(self.min_scale, self.max_scale)
            aspect_ratio = random.uniform(self.min_aspect_ratio, self.max_aspect_ratio)
            
            # 计算裁剪宽高
            # w * h * scale = w_crop * h_crop
            # w_crop / h_crop = aspect_ratio
            # => h_crop = sqrt(w * h * scale / aspect_ratio)
            h_crop = int(math.sqrt(w * h * scale / aspect_ratio))
            w_crop = int(h_crop * aspect_ratio)
            
            # 检查是否越界
            if w_crop > w or h_crop > h:
                continue
            
            # 随机选择左上角
            left = random.randint(0, w - w_crop)
            top = random.randint(0, h - h_crop)
            
            rect = torch.tensor([left, top, left + w_crop, top + h_crop], dtype=torch.float32)
            
            # 2. 检查是否保留了至少一个物体的中心点 (Center)
            if len(boxes) > 0:
                centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0
                # 检查中心点是否在裁剪框内
                mask = (centers[:, 0] > left) & (centers[:, 0] < left + w_crop) & \
                       (centers[:, 1] > top) & (centers[:, 1] < top + h_crop)
                
                if not mask.any():
                    continue
                
                # 筛选保留的框
                current_boxes = boxes[mask].clone()
                current_labels = labels[mask].clone()
                current_iscrowd = target['iscrowd'][mask].clone() if 'iscrowd' in target else None
                current_area = target['area'][mask].clone() if 'area' in target else None
                current_img_id = target['image_id']

                # 3. 调整坐标到新图片
                current_boxes[:, 0] -= left
                current_boxes[:, 1] -= top
                current_boxes[:, 2] -= left
                current_boxes[:, 3] -= top
                
                # 截断坐标，防止超出图片边界
                current_boxes[:, 0].clamp_(min=0, max=w_crop)
                current_boxes[:, 1].clamp_(min=0, max=h_crop)
                current_boxes[:, 2].clamp_(min=0, max=w_crop)
                current_boxes[:, 3].clamp_(min=0, max=h_crop)
                
                # 过滤掉无效框 (宽或高太小)
                keep = (current_boxes[:, 2] > current_boxes[:, 0] + 1) & (current_boxes[:, 3] > current_boxes[:, 1] + 1)
                if not keep.any():
                    continue
                
                current_boxes = current_boxes[keep]
                current_labels = current_labels[keep]
                if current_iscrowd is not None: current_iscrowd = current_iscrowd[keep]
                if current_area is not None: current_area = current_area[keep]

                # 4. 执行裁剪
                image = image.crop((left, top, left + w_crop, top + h_crop))
                
                target['boxes'] = current_boxes
                target['labels'] = current_labels
                if current_iscrowd is not None: target['iscrowd'] = current_iscrowd
                if current_area is not None: target['area'] = current_area
                
                return image, target
        
        # 如果尝试失败，返回原图
        return image, target

def get_transform(is_train=True):
    transforms = []
    if is_train:
        # 1. 颜色抖动
        transforms.append(RandomPhotometricDistort())
        # 2. 随机裁剪 (新增!)
        transforms.append(RandomIoUCrop())
        # 3. 水平翻转
        transforms.append(RandomHorizontalFlip(0.5))
    
    transforms.append(ToTensor())
    # 注意：Resize 和 Normalize 由 FasterRCNN 模型内部处理，这里不需要加
    return Compose(transforms)