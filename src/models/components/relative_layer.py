import torch
import torch.nn as nn
import torch.nn.functional as F

class RelativeLayer(nn.Module):
    """
    Relative Layer that projects absolute embeddings into a relative space defined by anchors.
    
    Based on "Relative Representations Enable Zero-Shot Latent Space Communication" (Moschella et al., 2023).
    """
    def __init__(self, anchors: torch.Tensor, normalize_output: bool = True):
        """
        Args:
            anchors: A tensor of shape [num_anchors, embedding_dim] containing the anchor vectors.
            normalize_output: Whether to L2-normalize the resulting relative representation.
        """
        super().__init__()
        # Register anchors as a fixed buffer (persistent state, but not a learnable parameter)
        self.register_buffer("anchors", anchors)
        self.normalize_output = normalize_output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [batch_size, embedding_dim].
            
        Returns:
            Relative representation of shape [batch_size, num_anchors].
        """
        # 1. Normalize input embeddings and anchors to unit length to compute Cosine Similarity
        # x_norm: [batch_size, embedding_dim]
        x_norm = F.normalize(x, p=2, dim=-1)
        
        # anchors_norm: [num_anchors, embedding_dim]
        anchors_norm = F.normalize(self.anchors, p=2, dim=-1)
        
        # 2. Compute Cosine Similarity Matrix
        # Result shape: [batch_size, num_anchors]
        # This represents the similarity of each input vector to every anchor.
        relative_repr = torch.matmul(x_norm, anchors_norm.transpose(0, 1))
        
        # 3. Optional: Normalize the relative representation itself
        # This is often useful to bound the values and stabilize training/transmission.
        if self.normalize_output:
            relative_repr = F.normalize(relative_repr, p=2, dim=-1)
            
        return relative_repr
