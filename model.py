"""
Model module with ResNet34 backbone for unsupervised learning.
Implements SimCLR-style architecture with projection head.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet34, ResNet34_Weights


class SimCLRResNet34(nn.Module):
    """
    ResNet34 model adapted for SimCLR contrastive learning.
    Adds a projection head on top of the base encoder.
    """
    
    def __init__(self, projection_dim=128, hidden_dim=512):
        """
        Args:
            projection_dim: Output dimension of the projection head
            hidden_dim: Hidden dimension in the projection head MLP
        """
        super(SimCLRResNet34, self).__init__()
        
        # Load ResNet34 backbone
        self.encoder = resnet34(weights=None)
        
        # Get the dimension of the encoder output
        # ResNet34 outputs 512-dimensional features
        encoder_dim = self.encoder.fc.in_features
        
        # Remove the final classification layer
        self.encoder.fc = nn.Identity()
        
        # Projection head (MLP with one hidden layer)
        self.projection_head = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim)
        )
        
    def forward(self, x):
        """
        Forward pass through encoder and projection head.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
        
        Returns:
            h: Encoded features (batch_size, 512)
            z: Projected features (batch_size, projection_dim)
        """
        # Get encoded representation
        h = self.encoder(x)
        
        # Project to lower dimensional space
        z = self.projection_head(h)
        
        return h, z
    
    def get_encoder(self):
        """
        Returns just the encoder (without projection head).
        Useful for downstream tasks after pretraining.
        """
        return self.encoder


class SimCLRResNet34WithLinearEval(nn.Module):
    """
    Wrapper model for linear evaluation after unsupervised pretraining.
    Freezes the encoder and only trains a linear classifier.
    """
    
    def __init__(self, pretrained_model, num_classes=10, freeze_encoder=True):
        """
        Args:
            pretrained_model: Pretrained SimCLRResNet34 model
            num_classes: Number of classes for classification
            freeze_encoder: Whether to freeze the encoder weights
        """
        super(SimCLRResNet34WithLinearEval, self).__init__()
        
        self.encoder = pretrained_model.get_encoder()
        
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Linear classifier
        self.classifier = nn.Linear(512, num_classes)
    
    def forward(self, x):
        """
        Forward pass for classification.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
        
        Returns:
            logits: Classification logits (batch_size, num_classes)
        """
        with torch.no_grad() if not self.training else torch.enable_grad():
            features = self.encoder(x)
        
        logits = self.classifier(features)
        return logits


def get_model(projection_dim=128, hidden_dim=512, device='cuda'):
    """
    Factory function to create and initialize the model.
    
    Args:
        projection_dim: Output dimension of the projection head
        hidden_dim: Hidden dimension in the projection head
        device: Device to place the model on
    
    Returns:
        model: SimCLRResNet34 model
    """
    model = SimCLRResNet34(
        projection_dim=projection_dim,
        hidden_dim=hidden_dim
    )
    
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: SimCLR ResNet34")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return model


if __name__ == '__main__':
    # Test the model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = get_model(projection_dim=128, hidden_dim=512, device=device)
    
    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 96, 96).to(device)
    
    h, z = model(dummy_input)
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Encoded features shape (h): {h.shape}")
    print(f"Projected features shape (z): {z.shape}")
