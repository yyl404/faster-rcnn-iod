"""
Simple demo script for testing the framework
"""
import torch
from models import FasterRCNNIncremental
from PIL import Image
import torchvision.transforms as T


def demo_inference(model_path, image_path, num_classes=21):
    """
    Demo inference on a single image
    
    Args:
        model_path: Path to trained model checkpoint
        image_path: Path to input image
        num_classes: Number of classes (including background)
    """
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = FasterRCNNIncremental(
        num_classes=num_classes,
        backbone='resnet50',
        pretrained=False
    )
    
    model.load_checkpoint(model_path)
    model.to(device)
    model.eval()
    
    print(f"Model loaded from: {model_path}")
    print(f"Using device: {device}")
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    print(f"Loaded image: {image_path}, size: {image.size}")
    
    # Convert to tensor
    image_tensor = T.ToTensor()(image)
    image_tensor = image_tensor.to(device)
    
    # Run inference
    with torch.no_grad():
        predictions = model([image_tensor])
    
    # Process predictions
    pred = predictions[0]
    
    print(f"\nDetections:")
    print(f"  Number of detections: {len(pred['boxes'])}")
    
    # Filter by confidence threshold
    confidence_threshold = 0.5
    keep = pred['scores'] > confidence_threshold
    
    boxes = pred['boxes'][keep].cpu().numpy()
    labels = pred['labels'][keep].cpu().numpy()
    scores = pred['scores'][keep].cpu().numpy()
    
    print(f"  High confidence detections (>{confidence_threshold}): {len(boxes)}")
    
    # Print detections
    for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        print(f"\n  Detection {i+1}:")
        print(f"    Class: {label}")
        print(f"    Score: {score:.4f}")
        print(f"    Box: [{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}]")
    
    return pred


def visualize_predictions(image_path, predictions, output_path='output.jpg', confidence_threshold=0.5):
    """
    Visualize predictions on image
    
    Args:
        image_path: Path to input image
        predictions: Model predictions
        output_path: Path to save output image
        confidence_threshold: Minimum confidence to display
    """
    import cv2
    import numpy as np
    
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Filter predictions
    keep = predictions['scores'] > confidence_threshold
    boxes = predictions['boxes'][keep].cpu().numpy()
    labels = predictions['labels'][keep].cpu().numpy()
    scores = predictions['scores'][keep].cpu().numpy()
    
    # Draw boxes
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.astype(int)
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label
        text = f"Class {label}: {score:.2f}"
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (0, 255, 0), 2)
    
    # Save image
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, image)
    print(f"\nVisualization saved to: {output_path}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Demo inference script')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--num_classes', type=int, default=21,
                        help='Number of classes (including background)')
    parser.add_argument('--output', type=str, default='output.jpg',
                        help='Path to save output image')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Run inference
    predictions = demo_inference(args.model, args.image, args.num_classes)
    
    # Visualize
    visualize_predictions(args.image, predictions, args.output, args.threshold)
