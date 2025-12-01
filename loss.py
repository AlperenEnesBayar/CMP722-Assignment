"""
Loss functions for unsupervised contrastive learning.
Implements NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """
    NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss.
    Used in SimCLR for contrastive learning.
    
    Reference: A Simple Framework for Contrastive Learning of Visual Representations
    (Chen et al., 2020)
    """
    
    def __init__(self, temperature=0.5, device='cuda'):
        """
        Args:
            temperature: Temperature parameter for scaling
            device: Device to perform computations on
        """
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
        self.device = device
        self.criterion = nn.CrossEntropyLoss(reduction='sum')
        
    def forward(self, z_i, z_j):
        """
        Compute NT-Xent loss.
        
        Args:
            z_i: Projected features from view 1, shape (batch_size, projection_dim)
            z_j: Projected features from view 2, shape (batch_size, projection_dim)
        
        Returns:
            loss: NT-Xent loss value
        """
        batch_size = z_i.shape[0]
        
        # Normalize the feature vectors
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        # Concatenate all representations
        representations = torch.cat([z_i, z_j], dim=0)  # (2*batch_size, projection_dim)
        
        # Compute similarity matrix
        similarity_matrix = F.cosine_similarity(
            representations.unsqueeze(1), 
            representations.unsqueeze(0), 
            dim=2
        )  # (2*batch_size, 2*batch_size)
        
        # Create mask to remove self-similarity
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=self.device)
        similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)
        
        # Scale by temperature
        similarity_matrix = similarity_matrix / self.temperature
        
        # Create labels: for each sample i, its positive pair is at position i + batch_size
        # For first half: labels are indices shifted by batch_size
        # For second half: labels are indices shifted by -batch_size
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=self.device),
            torch.arange(0, batch_size, device=self.device)
        ])
        
        # Compute cross entropy loss
        loss = self.criterion(similarity_matrix, labels)
        loss = loss / (2 * batch_size)
        
        return loss


class InfoNCELoss(nn.Module):
    """
    Alternative implementation of contrastive loss (InfoNCE).
    Similar to NT-Xent but with slightly different formulation.
    """
    
    def __init__(self, temperature=0.5):
        """
        Args:
            temperature: Temperature parameter for scaling
        """
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        
    def forward(self, z_i, z_j):
        """
        Compute InfoNCE loss.
        
        Args:
            z_i: Projected features from view 1, shape (batch_size, projection_dim)
            z_j: Projected features from view 2, shape (batch_size, projection_dim)
        
        Returns:
            loss: InfoNCE loss value
        """
        batch_size = z_i.shape[0]
        
        # Normalize
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        # Compute positive pair similarity
        pos_sim = torch.sum(z_i * z_j, dim=-1) / self.temperature  # (batch_size,)
        
        # Compute all pairwise similarities for negatives
        z = torch.cat([z_i, z_j], dim=0)  # (2*batch_size, dim)
        sim_matrix = torch.mm(z, z.T) / self.temperature  # (2*batch_size, 2*batch_size)
        
        # Remove diagonal (self-similarity)
        sim_matrix = sim_matrix.fill_diagonal_(-9e15)
        
        # For each sample in the first view
        neg_sim_i = torch.logsumexp(sim_matrix[:batch_size], dim=1)
        # For each sample in the second view
        neg_sim_j = torch.logsumexp(sim_matrix[batch_size:], dim=1)
        
        # Compute loss
        loss_i = -pos_sim + neg_sim_i
        loss_j = -pos_sim + neg_sim_j
        
        loss = (loss_i + loss_j).mean()
        
        return loss


def get_loss_function(loss_type='ntxent', temperature=0.5, device='cuda'):
    """
    Factory function to create loss function.
    
    Args:
        loss_type: Type of loss ('ntxent' or 'infonce')
        temperature: Temperature parameter
        device: Device to perform computations on
    
    Returns:
        loss_fn: Loss function
    """
    if loss_type.lower() == 'ntxent':
        return NTXentLoss(temperature=temperature, device=device)
    elif loss_type.lower() == 'infonce':
        return InfoNCELoss(temperature=temperature)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == '__main__':
    # Test the loss functions
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    batch_size = 256
    projection_dim = 128
    
    # Create dummy projected features
    z_i = torch.randn(batch_size, projection_dim).to(device)
    z_j = torch.randn(batch_size, projection_dim).to(device)
    
    # Test NT-Xent loss
    ntxent_loss = NTXentLoss(temperature=0.5, device=device)
    loss_value = ntxent_loss(z_i, z_j)
    print(f"NT-Xent Loss: {loss_value.item():.4f}")
    
    # Test InfoNCE loss
    infonce_loss = InfoNCELoss(temperature=0.5)
    loss_value = infonce_loss(z_i, z_j)
    print(f"InfoNCE Loss: {loss_value.item():.4f}")
