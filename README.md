# Incremental Learning Framework for Faster RCNN

A modular framework for incremental object detection based on Faster RCNN.

## Features
- Faster RCNN baseline with ResNet50 backbone
- Incremental learning with knowledge distillation
- Support for VOC and COCO datasets
- Configurable training pipeline
- Easy to extend with new methods

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Preparation

### PASCAL VOC
Download VOC2007 and VOC2012 datasets and organize as:
```
data/
  VOCdevkit/
    VOC2007/
      Annotations/
      ImageSets/
      JPEGImages/
    VOC2012/
      ...
```

### COCO
Download COCO dataset and organize as:
```
data/
  coco/
    annotations/
      instances_train2017.json
      instances_val2017.json
    train2017/
    val2017/
```

## Configuration

Edit `configs/voc_incremental.yaml` or `configs/coco_incremental.yaml` to configure:
- Task splits (which classes in each incremental task)
- Training hyperparameters
- Model architecture settings
- Distillation parameters

## Training

### Incremental Learning on VOC
```bash
python train_incremental.py --config configs/voc_incremental.yaml
```

### Incremental Learning on COCO
```bash
python train_incremental.py --config configs/coco_incremental.yaml
```

## Evaluation

```bash
python evaluate.py --config configs/voc_incremental.yaml --checkpoint checkpoints/task_X/model_best.pth
```

## Project Structure

```
├── configs/                 # Configuration files
├── data/                    # Dataset directory
├── models/                  # Model definitions
│   ├── faster_rcnn.py      # Faster RCNN model
│   ├── backbone.py         # Backbone networks
│   └── losses.py           # Loss functions
├── datasets/                # Dataset loaders
│   ├── voc.py             # VOC dataset
│   ├── coco.py            # COCO dataset
│   └── transforms.py      # Data augmentation
├── core/                    # Core training logic
│   ├── trainer.py         # Training engine
│   ├── evaluator.py       # Evaluation engine
│   └── distillation.py    # Knowledge distillation
├── utils/                   # Utility functions
├── train_incremental.py    # Main training script
└── evaluate.py             # Evaluation script
```

## Extending the Framework

To add new incremental learning methods:
1. Modify `core/distillation.py` to add new distillation losses
2. Update `models/losses.py` for custom losses
3. Extend `core/trainer.py` for custom training logic

## Citation

If you use this framework, please cite:
```
Faster ILOD: Incremental Learning for Object Detectors based on Faster RCNN
```
