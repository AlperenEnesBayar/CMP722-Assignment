"""
DataLoader module for STL-10 dataset with unsupervised learning augmentations.
Uses SimCLR-style data augmentation strategy.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import numpy as np


class STL10UnsupervisedDataset(Dataset):
    """
    Wrapper for STL-10 dataset that returns two augmented views of each image
    for contrastive learning.
    """
    
    def __init__(self, root='./data', split='unlabeled', download=True):
        """
        Args:
            root: Root directory for the dataset
            split: 'unlabeled', 'train', or 'test'
            download: Whether to download the dataset if not present
        """
        self.dataset = datasets.STL10(
            root=root,
            split=split,
            download=download,
            transform=None
        )
        
        # Define augmentation pipeline for contrastive learning
        self.transform = self._get_simclr_augmentation()
    
    def _get_simclr_augmentation(self):
        """
        Returns SimCLR-style augmentation pipeline.
        Each image will be transformed twice to create two views.
        """
        color_jitter = transforms.ColorJitter(
            brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2
        )
        
        augmentation = transforms.Compose([
            transforms.RandomResizedCrop(size=96),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4467, 0.4398, 0.4066],
                std=[0.2603, 0.2566, 0.2713]
            )
        ])
        
        return augmentation
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        """
        Returns two differently augmented views of the same image.
        """
        image, label = self.dataset[idx]
        
        # Create two augmented views
        view1 = self.transform(image)
        view2 = self.transform(image)
        
        return view1, view2, label


def get_stl10_dataloaders(batch_size=256, num_workers=4, root='./data'):
    """
    Creates dataloaders for STL-10 unsupervised training.
    
    Args:
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        root: Root directory for the dataset
    
    Returns:
        train_loader: DataLoader for unlabeled training data
        test_loader: DataLoader for test data (optional, for evaluation)
    """
    
    # Unlabeled dataset for unsupervised training
    train_dataset = STL10UnsupervisedDataset(
        root=root,
        split='unlabeled',
        download=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    # Test dataset (for evaluation - optional)
    test_transform = transforms.Compose([
        transforms.Resize(96),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4467, 0.4398, 0.4066],
            std=[0.2603, 0.2566, 0.2713]
        )
    ])
    
    test_dataset = datasets.STL10(
        root=root,
        split='test',
        download=True,
        transform=test_transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


if __name__ == '__main__':
    # Test the dataloader
    train_loader, test_loader = get_stl10_dataloaders(batch_size=32, num_workers=2)
    
    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of test batches: {len(test_loader)}")
    
    # Get a sample batch
    view1, view2, labels = next(iter(train_loader))
    print(f"\nBatch shapes:")
    print(f"View 1: {view1.shape}")
    print(f"View 2: {view2.shape}")
    print(f"Labels: {labels.shape}")
