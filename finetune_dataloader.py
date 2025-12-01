"""
DataLoader module for STL-10 labeled data for supervised fine-tuning.
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_train_transforms():
    """
    Returns training augmentation pipeline for supervised learning.
    Less aggressive than contrastive learning augmentations.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(96, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4467, 0.4398, 0.4066],
            std=[0.2603, 0.2566, 0.2713]
        )
    ])


def get_test_transforms():
    """
    Returns test/validation transformation pipeline.
    No augmentation, only resize and normalize.
    """
    return transforms.Compose([
        transforms.Resize(96),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4467, 0.4398, 0.4066],
            std=[0.2603, 0.2566, 0.2713]
        )
    ])


def get_finetune_dataloaders(batch_size=64, num_workers=4, root='./data'):
    """
    Creates dataloaders for STL-10 supervised fine-tuning.
    Uses the labeled train and test splits.
    
    Args:
        batch_size: Batch size for training and testing
        num_workers: Number of worker processes for data loading
        root: Root directory for the dataset
    
    Returns:
        train_loader: DataLoader for labeled training data (5,000 images)
        test_loader: DataLoader for test data (8,000 images)
        num_classes: Number of classes (10)
    """
    
    # Training dataset with augmentation
    train_dataset = datasets.STL10(
        root=root,
        split='train',
        download=True,
        transform=get_train_transforms()
    )
    
    # Test dataset without augmentation
    test_dataset = datasets.STL10(
        root=root,
        split='test',
        download=True,
        transform=get_test_transforms()
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    num_classes = 10  # STL-10 has 10 classes
    
    return train_loader, test_loader, num_classes


# STL-10 class names
STL10_CLASSES = [
    'airplane',
    'bird',
    'car',
    'cat',
    'deer',
    'dog',
    'horse',
    'monkey',
    'ship',
    'truck'
]


if __name__ == '__main__':
    # Test the dataloader
    train_loader, test_loader, num_classes = get_finetune_dataloaders(
        batch_size=32, 
        num_workers=2
    )
    
    print(f"Number of classes: {num_classes}")
    print(f"Class names: {STL10_CLASSES}")
    print(f"\nTraining set:")
    print(f"  Number of batches: {len(train_loader)}")
    print(f"  Number of images: {len(train_loader.dataset)}")
    
    print(f"\nTest set:")
    print(f"  Number of batches: {len(test_loader)}")
    print(f"  Number of images: {len(test_loader.dataset)}")
    
    # Get a sample batch
    images, labels = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Sample labels: {labels[:5].tolist()}")
    print(f"  Sample classes: {[STL10_CLASSES[i] for i in labels[:5].tolist()]}")
