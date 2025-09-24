import torch
from torch import nn, Tensor


class MaskMaker(nn.Module):
    def __init__(self, masking_ratio, avg_prefix):
        super().__init__()
        self.masking_ratio = masking_ratio
        self.avg_prefix = avg_prefix
        
    def forward(self, shape, device='cpu'):
        batch_size, seq_len = shape
        mask = torch.zeros(shape, dtype=torch.bool, device=device)
        
        for i in range(batch_size):
            # 50% chance for prefix masking, 50% chance for random masking
            if torch.rand(1).item() < 0.5:
                # Prefix masking: uniformly sample prefix length
                prefix_length = torch.randint(0, seq_len + 1, (1,)).item()
                mask[i, prefix_length:] = True  # Mask everything after prefix
            else:
                # Random masking: uniformly sample number of clean tokens
                num_clean = torch.randint(0, seq_len + 1, (1,)).item()
                num_masked = seq_len - num_clean
                
                if num_masked > 0:
                    # Randomly select positions to mask
                    indices = torch.randperm(seq_len)[:num_masked]
                    mask[i, indices] = True
        
        return mask

class NoMaskMaker(nn.Module):
    """MaskMaker that applies noise to ALL tokens for unconditional pretraining"""
    def __init__(self):
        super().__init__()
    
    def forward(self, shape, device='cpu'):
        # Apply diffusion to all tokens
        return torch.ones(shape, dtype=torch.bool, device=device)