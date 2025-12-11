"""
Dataset preparation helper script
"""
import os
import argparse
import shutil
import zipfile


def copy_directory(src, dst):
    """Copy directory with progress"""
    print(f"Copying {src} -> {dst}")
    if os.path.exists(dst):
        print(f"  Target already exists, skipping")
        return
    shutil.copytree(src, dst)
    print("  Copy complete!")


def prepare_voc(data_root, voc_source):
    """Prepare VOC dataset from local source"""
    print("\n" + "="*60)
    print("Preparing PASCAL VOC Dataset")
    print("="*60 + "\n")
    
    if not os.path.exists(voc_source):
        print(f"❌ VOC source directory not found: {voc_source}")
        print("Please check the path and try again.")
        return
    
    voc_dir = os.path.join(data_root, 'VOCdevkit')
    os.makedirs(voc_dir, exist_ok=True)
    
    # Check source structure
    images_src = os.path.join(voc_source, 'images')
    labels_src = os.path.join(voc_source, 'labels')
    
    if not os.path.exists(images_src):
        print(f"❌ Images directory not found: {images_src}")
        return
    
    # Detect version based on image count
    image_files = [f for f in os.listdir(images_src) if f.endswith(('.jpg', '.png', '.jpeg'))]
    num_images = len(image_files)
    print(f"Found {num_images} images in source")
    
    # VOC2007 has ~10K images, VOC2012 has ~17K images
    if num_images > 15000:
        version = 'VOC2012'
    else:
        version = 'VOC2007'
    
    print(f"Detected dataset version: {version}")
    
    voc_target = os.path.join(voc_dir, version)
    os.makedirs(voc_target, exist_ok=True)
    
    # Copy images to JPEGImages
    jpeg_target = os.path.join(voc_target, 'JPEGImages')
    if not os.path.exists(jpeg_target):
        copy_directory(images_src, jpeg_target)
    else:
        print(f"JPEGImages already exists at {jpeg_target}")
    
    # Copy labels (YOLO format)
    if os.path.exists(labels_src):
        labels_target = os.path.join(voc_target, 'labels')
        if not os.path.exists(labels_target):
            copy_directory(labels_src, labels_target)
        else:
            print(f"Labels already exists at {labels_target}")
    
    # Create ImageSets directory structure
    imagesets_dir = os.path.join(voc_target, 'ImageSets', 'Main')
    os.makedirs(imagesets_dir, exist_ok=True)
    
    # Generate image lists
    print("\nGenerating ImageSets lists...")
    image_ids = sorted([os.path.splitext(f)[0] for f in image_files])
    
    # Split: 80% train, 20% val
    num_train = int(len(image_ids) * 0.8)
    train_ids = image_ids[:num_train]
    val_ids = image_ids[num_train:]
    
    # Write train.txt
    train_file = os.path.join(imagesets_dir, 'train.txt')
    with open(train_file, 'w') as f:
        f.write('\n'.join(train_ids))
    print(f"  Created train.txt with {len(train_ids)} images")
    
    # Write val.txt
    val_file = os.path.join(imagesets_dir, 'val.txt')
    with open(val_file, 'w') as f:
        f.write('\n'.join(val_ids))
    print(f"  Created val.txt with {len(val_ids)} images")
    
    # Write trainval.txt
    trainval_file = os.path.join(imagesets_dir, 'trainval.txt')
    with open(trainval_file, 'w') as f:
        f.write('\n'.join(image_ids))
    print(f"  Created trainval.txt with {len(image_ids)} images")
    
    # Verify
    if os.path.exists(voc_target):
        print(f"\n✓ {version} dataset prepared successfully!")
        print(f"  Location: {voc_target}")
        
        # Check structure
        required_dirs = ['JPEGImages', 'ImageSets', 'labels']
        for dir_name in required_dirs:
            dir_path = os.path.join(voc_target, dir_name)
            if os.path.exists(dir_path):
                if dir_name == 'JPEGImages':
                    num_files = len([f for f in os.listdir(dir_path) if f.endswith(('.jpg', '.png'))])
                elif dir_name == 'labels':
                    num_files = len([f for f in os.listdir(dir_path) if f.endswith('.txt')])
                else:
                    num_files = 'OK'
                print(f"  {dir_name}: {num_files}")
            else:
                print(f"  ⚠ {dir_name}: Not found")
    else:
        print(f"\n❌ VOC dataset preparation failed")


def prepare_coco(data_root, coco_source):
    """Prepare COCO 2017 dataset from local source"""
    print("\n" + "="*60)
    print("Preparing COCO 2017 Dataset")
    print("="*60 + "\n")
    
    if not os.path.exists(coco_source):
        print(f"❌ COCO source directory not found: {coco_source}")
        print("Please check the path and try again.")
        return
    
    coco_dir = os.path.join(data_root, 'coco')
    os.makedirs(coco_dir, exist_ok=True)
    
    print(f"Source: {coco_source}")
    print(f"Target: {coco_dir}")
    
    # Check source structure
    required_dirs = ['annotations', 'train2017', 'val2017']
    missing = []
    
    for dirname in required_dirs:
        src_path = os.path.join(coco_source, dirname)
        if not os.path.exists(src_path):
            missing.append(dirname)
    
    if missing:
        print(f"❌ Missing directories in source: {', '.join(missing)}")
        print("Please ensure COCO dataset has annotations/, train2017/, and val2017/")
        return
    
    # Copy each directory
    for dirname in required_dirs:
        src_path = os.path.join(coco_source, dirname)
        dst_path = os.path.join(coco_dir, dirname)
        
        if not os.path.exists(dst_path):
            copy_directory(src_path, dst_path)
        else:
            print(f"{dirname} already exists at {dst_path}")
    
    # Verify
    print("\nChecking COCO directory structure...")
    
    required_files = [
        'annotations/instances_train2017.json',
        'annotations/instances_val2017.json'
    ]
    required_image_dirs = ['train2017', 'val2017']
    
    all_exist = True
    for file_path in required_files:
        full_path = os.path.join(coco_dir, file_path)
        if os.path.exists(full_path):
            print(f"  ✓ {file_path}")
        else:
            print(f"  ❌ {file_path}")
            all_exist = False
    
    for dir_name in required_image_dirs:
        full_path = os.path.join(coco_dir, dir_name)
        if os.path.exists(full_path):
            num_files = len([f for f in os.listdir(full_path) if f.endswith('.jpg')])
            print(f"  ✓ {dir_name}: {num_files} images")
        else:
            print(f"  ❌ {dir_name}")
            all_exist = False
    
    if all_exist:
        print("\n✓ COCO dataset is properly organized!")
        print(f"  Location: {coco_dir}")
    else:
        print("\n⚠ COCO dataset is incomplete")


def verify_datasets(data_root):
    """Verify dataset structure"""
    print("\n" + "="*60)
    print("Verifying Datasets")
    print("="*60 + "\n")
    
    # Check VOC
    voc_path = os.path.join(data_root, 'VOCdevkit')
    if os.path.exists(voc_path):
        print("✓ VOCdevkit directory found")
        
        for year in ['VOC2007', 'VOC2012']:
            year_path = os.path.join(voc_path, year)
            if os.path.exists(year_path):
                print(f"  ✓ {year} found")
            else:
                print(f"  ❌ {year} not found")
    else:
        print("❌ VOCdevkit directory not found")
    
    # Check COCO
    coco_path = os.path.join(data_root, 'coco')
    if os.path.exists(coco_path):
        print("✓ COCO directory found")
        
        ann_path = os.path.join(coco_path, 'annotations')
        if os.path.exists(ann_path):
            print(f"  ✓ Annotations found")
        else:
            print(f"  ❌ Annotations not found")
        
        for split in ['train2017', 'val2017']:
            split_path = os.path.join(coco_path, split)
            if os.path.exists(split_path):
                print(f"  ✓ {split} found")
            else:
                print(f"  ❌ {split} not found")
    else:
        print("❌ COCO directory not found")


def main():
    parser = argparse.ArgumentParser(description='Prepare datasets for incremental learning')
    parser.add_argument('--dataset', type=str, choices=['voc', 'coco', 'all'],
                        default='all', help='Which dataset to prepare')
    parser.add_argument('--data_root', type=str, default='/data1/fzc/datasets/VOCtrainval_06-Nov-2007/',
                        help='Root directory for datasets')
    parser.add_argument('--coco_source', type=str, default='/data3/code/fzc/data/coco/coco/',
                        help='Source path for COCO dataset')
    parser.add_argument('--voc_source', type=str, default='/data1/fzc/datasets/VOCtrainval_06-Nov-2007/',
                        help='Source path for VOC dataset')
    parser.add_argument('--verify', action='store_true',
                        help='Only verify existing datasets')
    
    args = parser.parse_args()
    
    # Create data root
    os.makedirs(args.data_root, exist_ok=True)
    
    if args.verify:
        verify_datasets(args.data_root)
        return
    
    # Prepare datasets
    if args.dataset in ['voc', 'all']:
        prepare_voc(args.data_root, args.voc_source)
    
    if args.dataset in ['coco', 'all']:
        prepare_coco(args.data_root, args.coco_source)
    
    # Final verification
    verify_datasets(args.data_root)
    
    print("\n" + "="*60)
    print("Dataset preparation complete!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Verify the datasets are correctly organized")
    print("  2. Run: python verify_installation.py")
    print("  3. Start training: python train_incremental.py --config configs/voc_incremental.yaml")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
