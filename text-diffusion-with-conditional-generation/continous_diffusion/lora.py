"""
LoRA (Low-Rank Adaptation) implementation for text diffusion models.
Adapted for instruction finetuning of DiffusionTransformer models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import math


class LoRALayer(nn.Module):
    """
    LoRA adaptation layer that can be applied to any linear layer.
    """
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # LoRA matrices
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize A with Kaiming uniform, B with zeros
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.dropout(self.lora_A(x))) * self.scaling


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.
    """
    def __init__(
        self, 
        original_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.1,
        trainable_bias: bool = False
    ):
        super().__init__()
        
        # Freeze the original layer
        self.original_layer = original_layer
        for param in self.original_layer.parameters():
            param.requires_grad = False
            
        # Add LoRA adaptation
        self.lora = LoRALayer(
            original_layer.in_features,
            original_layer.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout
        )
        
        # Optionally make bias trainable
        if trainable_bias and original_layer.bias is not None:
            self.original_layer.bias.requires_grad = True
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original_layer(x) + self.lora(x)


def apply_lora_to_model(
    model: nn.Module,
    target_modules: List[str],
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.1,
    trainable_bias: bool = False
) -> nn.Module:
    """
    Apply LoRA to specified modules in a model.
    
    Args:
        model: The model to modify
        target_modules: List of module names to apply LoRA to
        rank: LoRA rank
        alpha: LoRA alpha (scaling factor)
        dropout: LoRA dropout rate
        trainable_bias: Whether to make bias parameters trainable
    
    Returns:
        Modified model with LoRA layers
    """
    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                # Get parent module and attribute name
                parent_name = '.'.join(name.split('.')[:-1])
                attr_name = name.split('.')[-1]
                
                if parent_name:
                    parent = dict(model.named_modules())[parent_name]
                else:
                    parent = model
                
                # Replace with LoRA version
                lora_layer = LoRALinear(
                    module,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                    trainable_bias=trainable_bias
                )
                
                setattr(parent, attr_name, lora_layer)
                print(f"Applied LoRA to: {name}")
    
    return model


def get_lora_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Get only the LoRA parameters from a model.
    """
    lora_params = {}
    for name, param in model.named_parameters():
        if 'lora' in name.lower() and param.requires_grad:
            lora_params[name] = param
    return lora_params


def count_trainable_params(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in the model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_lora_info(model: nn.Module, original_param_count: int):
    """
    Print information about LoRA adaptation.
    """
    lora_params = get_lora_params(model)
    trainable_count = count_trainable_params(model)
    
    print(f"\n{'='*50}")
    print(f"LoRA Adaptation Summary")
    print(f"{'='*50}")
    print(f"Original parameters: {original_param_count:,}")
    print(f"Trainable parameters: {trainable_count:,}")
    print(f"LoRA parameters: {len(lora_params):,}")
    print(f"Reduction: {(1 - trainable_count/original_param_count)*100:.1f}%")
    print(f"{'='*50}\n")


# Simple LoRA configuration for instruction finetuning
INSTRUCTION_LORA_CONFIG = {
    "attention": {
        "target_modules": ["W_qkv", "W_out"],
        "rank": 16,
        "alpha": 16.0,
        "dropout": 0.1
    },
    "feedforward": {
        "target_modules": ["feedforward.0", "feedforward.2"],
        "rank": 16,  # Simplified to same rank
        "alpha": 16.0,
        "dropout": 0.1
    }
}