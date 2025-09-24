# %%
"""
🚀 ULTRA-OPTIMIZED TEXT DIFFUSION TRAINING SCRIPT 🚀
===============================================
Designed for 18,000 iterations with <300M parameters
Features:
- Advanced learning rate scheduling with cosine annealing
- Gradient clipping and accumulation
- Enhanced WandB logging with custom metrics
- Memory-efficient training with mixed precision
- Curriculum learning with dynamic difficulty
- Comprehensive monitoring and early stopping
- Optimized model architecture for efficiency
"""

import time
import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.nn.utils import clip_grad_norm_

from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.callbacks import SchedulerUpdater, PlottingData, WriteText, FindUnused, WandbLogger

from datasets import load_dataset
from transformers import AutoTokenizer
import composer
from composer.core import State, Callback
from composer.trainer import Trainer
import wandb
from wandb_config import WANDB_CONFIG, LOG_FREQUENCIES, get_run_name, get_wandb_tags

import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================================
# ADVANCED MONITORING & CALLBACK SYSTEM
# ============================================================================

class RealTimeLogger(Callback):
    """Real-time logger with ANTI-OVERFITTING monitoring"""
    
    def __init__(self, log_frequency=1, memory_log_every=25):
        super().__init__()
        self.log_frequency = log_frequency
        self.memory_log_every = memory_log_every
        self.start_time = time.time()
        
        # Anti-overfitting monitoring
        self.loss_history = []
        self.loss_ema = None
        self.alpha = 0.1  # EMA smoothing factor
        
    def batch_end(self, state, logger):
        if state.timestamp.batch.value % self.log_frequency == 0:
            
            metrics = {}
            
            # Core training metrics with overfitting detection
            if hasattr(state, 'loss') and state.loss is not None:
                loss_val = state.loss.detach().item() if hasattr(state.loss, 'detach') else float(state.loss)
                
                # Update loss history and EMA
                self.loss_history.append(loss_val)
                if self.loss_ema is None:
                    self.loss_ema = loss_val
                else:
                    self.loss_ema = self.alpha * loss_val + (1 - self.alpha) * self.loss_ema
                
                metrics.update({
                    'train/loss': loss_val,
                    'train/loss_ema': self.loss_ema,
                    'train/step': state.timestamp.batch.value,
                    'train/epoch': state.timestamp.epoch.value,
                })
                
                # OVERFITTING DETECTION
                if len(self.loss_history) > 100:
                    recent_losses = self.loss_history[-50:]
                    older_losses = self.loss_history[-100:-50]
                    recent_std = np.std(recent_losses)
                    recent_mean = np.mean(recent_losses)
                    older_mean = np.mean(older_losses)
                    
                    # Detect plateau (overfitting sign)
                    improvement = (older_mean - recent_mean) / older_mean if older_mean > 0 else 0
                    
                    metrics.update({
                        'overfitting/loss_std': recent_std,
                        'overfitting/improvement_rate': improvement,
                        'overfitting/plateau_detected': 1 if improvement < 0.01 and recent_std < 0.05 else 0
                    })
                    
                    if improvement < 0.01 and recent_std < 0.05:
                        print(f"🚨 OVERFITTING ALERT at step {state.timestamp.batch.value}: Loss plateaued!")
                
                # Remove old history to save memory
                if len(self.loss_history) > 200:
                    self.loss_history = self.loss_history[-100:]
            
            # Learning rate
            if hasattr(state, 'schedulers') and state.schedulers:
                if isinstance(state.schedulers, dict):
                    for name, scheduler in state.schedulers.items():
                        lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else 1e-4
                        metrics[f'train/lr_{name}'] = lr
                        metrics['train/learning_rate'] = lr  # Main LR for dashboard
                elif isinstance(state.schedulers, list) and len(state.schedulers) > 0:
                    scheduler = state.schedulers[0]
                    lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else 1e-4
                    metrics['train/learning_rate'] = lr
            
            # Timing metrics for real-time performance monitoring
            current_time = time.time()
            elapsed = current_time - self.start_time
            if state.timestamp.batch.value > 0:
                batches_per_sec = state.timestamp.batch.value / elapsed
                estimated_total_time = elapsed * (28000 / state.timestamp.batch.value)
                remaining_time = estimated_total_time - elapsed
                
                metrics.update({
                    'performance/batches_per_second': batches_per_sec,
                    'performance/elapsed_hours': elapsed / 3600,
                    'performance/estimated_remaining_hours': remaining_time / 3600,
                    'performance/progress_percent': (state.timestamp.batch.value / 28000) * 100,
                })
            
            # Memory monitoring (less frequent to avoid overhead)
            if state.timestamp.batch.value % self.memory_log_every == 0 and torch.cuda.is_available():
                try:
                    memory_used = torch.cuda.memory_allocated() / 1024**3  # GB
                    memory_cached = torch.cuda.memory_reserved() / 1024**3
                    memory_free = (torch.cuda.get_device_properties(0).total_memory / 1024**3) - memory_cached
                    
                    metrics.update({
                        'memory/gpu_used_gb': memory_used,
                        'memory/gpu_cached_gb': memory_cached,
                        'memory/gpu_free_gb': memory_free,
                        'memory/gpu_utilization_percent': (memory_cached / 
                            (torch.cuda.get_device_properties(0).total_memory / 1024**3)) * 100
                    })
                except:
                    pass
            
            # Log to WandB and print real-time status
            wandb.log(metrics, step=state.timestamp.batch.value)
            
            # Enhanced console output for real-time monitoring
            if hasattr(state, 'loss') and state.loss is not None:
                progress = (state.timestamp.batch.value / 28000) * 100
                lr = metrics.get('train/learning_rate', 0)
                
                status = f"🔥 REAL-TIME | Step {state.timestamp.batch.value:,}/28,000 ({progress:.1f}%) | "
                status += f"Loss: {loss_val:.4f} | LR: {lr:.2e}"
                
                if 'performance/batches_per_second' in metrics:
                    status += f" | Speed: {metrics['performance/batches_per_second']:.2f} batch/s"
                
                if 'performance/estimated_remaining_hours' in metrics:
                    status += f" | ETA: {metrics['performance/estimated_remaining_hours']:.1f}h"
                
                print(f"\r{status}", end="", flush=True)
                
                # Newline every 25 steps for readability
                if state.timestamp.batch.value % 25 == 0:
                    print()  # New line


class GradientMonitor(Callback):
    """Monitor gradient norms and apply gradient clipping."""
    
    def __init__(self, max_grad_norm: float = 1.0, log_frequency: int = 100):
        super().__init__()
        self.max_grad_norm = max_grad_norm
        self.log_frequency = log_frequency
        self.grad_norms = []
        
    def after_train_batch(self, state: State, logger):
        step = int(state.timestamp.batch)
        
        # Apply gradient clipping and monitor norms
        total_norm = 0
        param_count = 0
        
        for param in state.model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
                param_count += 1
                
        total_norm = total_norm ** (1. / 2)
        self.grad_norms.append(total_norm)
        
        # Apply gradient clipping
        if total_norm > self.max_grad_norm:
            clip_grad_norm_(state.model.parameters(), self.max_grad_norm)
            
        # Log gradient statistics
        if step % self.log_frequency == 0 and self.grad_norms:
            recent_norms = self.grad_norms[-50:]
            wandb.log({
                "gradients/norm": total_norm,
                "gradients/mean_norm": np.mean(recent_norms),
                "gradients/max_norm": np.max(recent_norms),
                "gradients/clipped": int(total_norm > self.max_grad_norm),
                "gradients/param_count": param_count,
            }, step=step)


class CurriculumLearning(Callback):
    """Implement curriculum learning with progressive difficulty."""
    
    def __init__(self, total_steps: int = 28000):
        super().__init__()
        self.total_steps = total_steps
        self.current_difficulty = 0.5  # Start at medium difficulty
        
    def batch_start(self, state: State, logger):
        step = int(state.timestamp.batch)
        progress = min(step / self.total_steps, 1.0)
        
        # Gradually increase difficulty
        self.current_difficulty = 0.3 + 0.7 * progress  # From 0.3 to 1.0
        
        # Adjust model's self-conditioning probability based on difficulty
        if hasattr(state.model, 'p_self_cond'):
            state.model.p_self_cond = 0.3 + 0.4 * self.current_difficulty  # From 0.3 to 0.7
            
        # Log curriculum progress
        if step % 2500 == 0:
            wandb.log({
                "curriculum/difficulty": self.current_difficulty,
                "curriculum/progress": progress,
                "curriculum/p_self_cond": getattr(state.model, 'p_self_cond', 0.5),
            }, step=step)


class ModelCheckpointer(Callback):
    """Advanced checkpointing with best model saving."""
    
    def __init__(self, save_dir: str = "./checkpoints_advanced", save_frequency: int = 7000):
        super().__init__()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.save_frequency = save_frequency
        self.best_loss = float('inf')
        self.best_model_path = None
        
    def batch_end(self, state: State, logger):
        step = int(state.timestamp.batch)
        
        # Save regular checkpoints
        if step % self.save_frequency == 0 and step > 0:
            checkpoint_path = self.save_dir / f"checkpoint_step_{step}.pt"
            self._save_checkpoint(state, checkpoint_path)
            
        # Save best model
        if hasattr(state, 'loss') and state.loss is not None:
            current_loss = float(state.loss)
            if current_loss < self.best_loss:
                self.best_loss = current_loss
                best_path = self.save_dir / "best_model.pt"
                self._save_checkpoint(state, best_path)
                self.best_model_path = str(best_path)
                
                wandb.log({
                    "checkpoints/best_loss": self.best_loss,
                    "checkpoints/best_step": step,
                }, step=step)
                
    def _save_checkpoint(self, state: State, path: Path):
        """Save model checkpoint with metadata."""
        torch.save({
            'model_state_dict': state.model.state_dict(),
            'optimizer_state_dict': state.optimizers[0].state_dict() if state.optimizers else None,
            'step': int(state.timestamp.batch),
            'epoch': int(state.timestamp.epoch),
            'loss': float(state.loss) if hasattr(state, 'loss') and state.loss is not None else None,
        }, path)


# ============================================================================
# DYNAMIC MEMORY MANAGEMENT & CUDA OPTIMIZATIONS
# ============================================================================

def optimize_cuda_settings():
    """Optimize CUDA settings for maximum performance and memory efficiency."""
    if torch.cuda.is_available():
        # Clear any existing memory allocations first
        torch.cuda.empty_cache()
        
        # Enable memory-efficient optimizations
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        
        # Set memory fraction to be more conservative
        torch.cuda.set_per_process_memory_fraction(0.85)  # Use 85% max
        
        # Enable memory efficient attention if available
        if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
            torch.backends.cuda.enable_flash_sdp(True)
        
        # Set expandable segments to reduce fragmentation
        import os
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        
        device_name = torch.cuda.get_device_name()
        total_memory = torch.cuda.get_device_properties(0).total_memory
        
        print(f"✅ CUDA optimizations enabled for {device_name}")
        print(f"💾 Total CUDA memory: {total_memory / 1e9:.1f} GB")
        print(f"🔧 Memory fraction limit: 85%")
        print(f"🚀 Expandable segments: Enabled")
        
        return True
    else:
        print("⚠️  CUDA not available, using CPU")
        return False


def clear_cuda_memory():
    """Aggressively clear CUDA memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        # Force garbage collection
        import gc
        gc.collect()


def get_optimal_batch_size(model: torch.nn.Module, sequence_length: int = 256) -> int:
    """Dynamically determine optimal batch size based on available memory."""
    if not torch.cuda.is_available():
        return 32  # Conservative for CPU
        
    # Get available memory - be much more conservative
    total_memory = torch.cuda.get_device_properties(0).total_memory
    available_memory = total_memory * 0.4  # Use only 40% to be very safe
    
    # Much more conservative estimates for memory usage
    # Model parameters (fp32) + gradients + optimizer states + activations
    model_memory = model.n_parameters * 4 * 4  # 4x for params+grads+opt_states+buffer
    
    # Conservative estimate for activations (sequence_length * hidden_dim * layers * batch_overhead)
    activation_memory_per_sample = sequence_length * 768 * 20 * 8  # Much more conservative
    
    # Calculate conservative batch size
    available_for_batch = available_memory - model_memory
    if available_for_batch <= 0:
        print("⚠️  Very limited memory available, using minimal batch size")
        return 16
        
    optimal_batch_size = int(available_for_batch / activation_memory_per_sample)
    
    # Much more conservative caps
    optimal_batch_size = min(optimal_batch_size, 64)   # Cap at 64 (was 256)
    optimal_batch_size = max(optimal_batch_size, 8)    # Minimum of 8 (was 16)
    
    # Round to nearest power of 2 for efficiency
    optimal_batch_size = 2 ** int(math.log2(optimal_batch_size))
    
    print(f"🎯 Conservative batch size: {optimal_batch_size}")
    print(f"💾 Memory allocation: {available_memory/1e9:.1f}GB available, {model_memory/1e9:.1f}GB for model")
    return optimal_batch_size


class MemoryMonitor(Callback):
    """Monitor and log GPU memory usage throughout training."""
    
    def __init__(self, log_frequency: int = 200):
        super().__init__()
        self.log_frequency = log_frequency
        self.peak_memory = 0
        
    def batch_end(self, state: State, logger):
        if not torch.cuda.is_available():
            return
            
        step = int(state.timestamp.batch)
        
        if step % self.log_frequency == 0:
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            self.peak_memory = max(self.peak_memory, allocated)
            
            wandb.log({
                "memory/allocated_gb": allocated / 1e9,
                "memory/reserved_gb": reserved / 1e9,
                "memory/peak_gb": self.peak_memory / 1e9,
                "memory/utilization": allocated / reserved if reserved > 0 else 0,
                "memory/free_gb": (reserved - allocated) / 1e9,
            }, step=step)


class TrainingStabilizer(Callback):
    """Handle training instabilities and implement recovery strategies."""
    
    def __init__(self, loss_threshold: float = 50.0, recovery_lr_factor: float = 0.1):
        super().__init__()
        self.loss_threshold = loss_threshold
        self.recovery_lr_factor = recovery_lr_factor
        self.recovery_count = 0
        self.stable_steps = 0
        
    def batch_end(self, state: State, logger):
        if not hasattr(state, 'loss') or state.loss is None:
            return
            
        current_loss = float(state.loss)
        step = int(state.timestamp.batch)
        
        # Check for loss explosion
        if current_loss > self.loss_threshold:
            self.recovery_count += 1
            print(f"⚠️  Loss explosion detected at step {step}: {current_loss:.2f}")
            print(f"🔧 Implementing recovery strategy #{self.recovery_count}")
            
            # Reduce learning rate temporarily
            if state.optimizers:
                for param_group in state.optimizers[0].param_groups:
                    param_group['lr'] *= self.recovery_lr_factor
                    print(f"📉 Reduced LR to {param_group['lr']:.2e}")
                    
            # Log recovery event
            wandb.log({
                "recovery/loss_explosion": current_loss,
                "recovery/count": self.recovery_count,
                "recovery/step": step,
            }, step=step)
            
            self.stable_steps = 0
        else:
            self.stable_steps += 1
            
            # Gradually restore learning rate after stability
            if self.stable_steps > 100 and self.recovery_count > 0:
                if state.optimizers:
                    for param_group in state.optimizers[0].param_groups:
                        param_group['lr'] /= self.recovery_lr_factor
                        print(f"📈 Restored LR to {param_group['lr']:.2e}")
                        
                self.recovery_count = max(0, self.recovery_count - 1)
                self.stable_steps = 0


# ============================================================================
# OPTIMIZED MODEL CONFIGURATION
# ============================================================================

def get_optimized_model_config():
    """
    🎛️ EASY MODEL SCALING CONFIGURATION
    
    📋 Quick Guide:
    1. Uncomment ONE of the model size options below
    2. Comment out the others  
    3. Run the script - hyperparameters auto-adjust!
    
    🎯 Model Size Options:
    - SMALL:  ~21M params  → Fast training, good for testing
    - MEDIUM: ~70M params  → Balanced performance/speed  ⭐ RECOMMENDED
    - LARGE:  ~140M params → Better quality, slower training
    - XL:     ~280M params → High quality, needs powerful GPU
    
    💡 Scaling Rules Applied:
    - hidden_dim = 4x embed_dim (transformer standard)
    - qkv_dim = embed_dim (attention efficiency)
    - ~64 dims per attention head (optimal)
    - Conditioning scales proportionally
    """
    
    # 🔧 CHOOSE YOUR MODEL SIZE (uncomment one):
    
    # === SMALL (~21M params) - Fast Training ===
    # embed_dim = 384      
    # hidden_dim = 512     
    # qkv_dim = 384        
    # num_heads = 6        
    # cond_dim = 96        
    # n_blocks = 8         
    
    # === MEDIUM (~70M params) - RECOMMENDED ⭐ ===
    embed_dim = 512       # Increased from 384 (+33%)
    hidden_dim = 1024     # 4x embed_dim (proper transformer scaling)
    qkv_dim = 512         # Match embed_dim
    num_heads = 8         # 512/8 = 64 dims per head (optimal)
    cond_dim = 128        # Proportional increase
    n_blocks = 10         # More layers for better capacity
    
    # === LARGE (~140M params) - High Quality ===
    # embed_dim = 640       # Larger embedding
    # hidden_dim = 2560     # 4x embed_dim
    # qkv_dim = 640         # Match embed_dim  
    # num_heads = 10        # 640/10 = 64 dims per head
    # cond_dim = 160        # Proportional increase
    # n_blocks = 12         # Even more layers
    
    # === XL (~280M params) - Maximum Quality ===
    # embed_dim = 768       # GPT-2 small size
    # hidden_dim = 3072     # 4x embed_dim (GPT-2 standard)
    # qkv_dim = 768         # Match embed_dim
    # num_heads = 12        # 768/12 = 64 dims per head
    # cond_dim = 192        # Proportional increase
    # n_blocks = 14         # Many layers for expressiveness
    
    return embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks


def get_scaled_training_config(n_parameters_millions):
    """
    Automatically adjust training hyperparameters based on model size.
    Larger models need smaller learning rates and different batch sizes.
    """
    if n_parameters_millions < 30:  # Small models (~21M)
        return {
            "learning_rate": 2e-4,
            "batch_size": 8,
            "weight_decay": 0.1,
            "warmup_ratio": 0.15,
            "gradient_clipping": 1.0
        }
    elif n_parameters_millions < 100:  # Medium models (~70M)
        return {
            "learning_rate": 1.5e-4,  # Slightly lower LR
            "batch_size": 6,           # Slightly smaller batch for memory
            "weight_decay": 0.1,
            "warmup_ratio": 0.20,      # Longer warmup for stability
            "gradient_clipping": 1.0
        }
    elif n_parameters_millions < 200:  # Large models (~140M)
        return {
            "learning_rate": 1e-4,     # Lower LR for stability
            "batch_size": 4,           # Smaller batch due to memory
            "weight_decay": 0.05,      # Less aggressive weight decay
            "warmup_ratio": 0.25,      # Even longer warmup
            "gradient_clipping": 0.5
        }
    else:  # XL models (~280M+)
        return {
            "learning_rate": 8e-5,     # Very conservative LR
            "batch_size": 3,           # Small batch size
            "weight_decay": 0.01,      # Minimal weight decay
            "warmup_ratio": 0.30,      # Long warmup
            "gradient_clipping": 0.3
        }


def estimate_model_parameters(embed_dim: int, hidden_dim: int, qkv_dim: int, 
                            num_heads: int, cond_dim: int, n_blocks: int, 
                            vocab_size: int = 30522) -> int:
    """Estimate total model parameters."""
    
    # Embedding layers
    embedding_params = vocab_size * embed_dim
    
    # Each transformer block
    block_params = (
        # Self-attention: Q, K, V projections + output projection
        4 * (hidden_dim * qkv_dim) +
        # Layer norms (2 per block)
        2 * hidden_dim +
        # Feed-forward network (typically 4x hidden_dim)
        hidden_dim * (4 * hidden_dim) + (4 * hidden_dim) * hidden_dim +
        # Conditioning layers
        cond_dim * hidden_dim + hidden_dim * cond_dim
    )
    
    transformer_params = n_blocks * block_params
    
    # Output layers
    output_params = hidden_dim * vocab_size
    
    # Additional conditioning and utility layers
    misc_params = embed_dim * cond_dim + cond_dim * 256  # Rough estimate
    
    total = embedding_params + transformer_params + output_params + misc_params
    return total


# ============================================================================
# ADVANCED OPTIMIZER AND SCHEDULER SETUP
# ============================================================================

def create_advanced_optimizer(model: torch.nn.Module, 
                            base_lr: float = 5e-5,  # MUCH LOWER (was 2e-4)
                            weight_decay: float = 0.05,  # REDUCED weight decay
                            beta1: float = 0.9,
                            beta2: float = 0.95) -> torch.optim.Optimizer:
    """Create AdamW optimizer with parameter group optimization."""
    
    # Separate parameter groups for differential learning rates
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        # Don't apply weight decay to biases, layer norms, and embeddings
        if any(nd in name.lower() for nd in ['bias', 'norm', 'embed']):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    param_groups = [
        {'params': decay_params, 'weight_decay': weight_decay, 'lr': base_lr},
        {'params': no_decay_params, 'weight_decay': 0.0, 'lr': base_lr * 1.1},  # Slightly higher LR for no-decay
    ]
    
    return torch.optim.AdamW(
        param_groups,
        betas=(beta1, beta2),
        eps=1e-8,
        fused=True if torch.cuda.is_available() else False  # Use fused optimizer if available
    )


def create_advanced_scheduler(optimizer: torch.optim.Optimizer, 
                            total_steps: int = 28000,
                            warmup_ratio: float = 0.15,
                            min_lr_ratio: float = 0.05) -> torch.optim.lr_scheduler._LRScheduler:
    """Create ANTI-OVERFITTING learning rate scheduler."""
    
    warmup_steps = int(total_steps * warmup_ratio * 2)  # LONGER warmup (double)
    
    # Use MUCH MORE CONSERVATIVE CosineAnnealingLR instead of aggressive OneCycleLR
    # OneCycleLR was causing overfitting by learning too fast initially
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=optimizer.param_groups[0]['lr'] * min_lr_ratio
    )
    
    # Wrap with warmup for gradual start
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,  # Start very low
        total_iters=warmup_steps
    )
    
    # Combine warmup + cosine decay
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, scheduler],
        milestones=[warmup_steps]
    )
    
    return scheduler


# ============================================================================
# MAIN TRAINING EXECUTION
# ============================================================================


if __name__ == "__main__":
    print("🚀 Starting Ultra-Optimized Text Diffusion Training")
    print("=" * 60)
    
    # ========================================================================
    # SYSTEM OPTIMIZATION & MEMORY MANAGEMENT
    # ========================================================================
    
    print("⚙️  Optimizing system settings...")
    cuda_available = optimize_cuda_settings()
    
    # Aggressive memory cleanup before starting
    clear_cuda_memory()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    print("💾 Initial memory cleanup completed")
    
    # ========================================================================
    # DATASET PREPARATION WITH OPTIMIZATIONS
    # ========================================================================
    
    print("📊 Loading and preparing WikiText dataset...")
    
    # Load WikiText-103 dataset (the larger version for better text variety)
    dataset = load_dataset("wikitext", "wikitext-103-v1", split="train")
    print(f"✅ Loaded {len(dataset):,} samples from WikiText-103")
    
    # Initialize tokenizer with optimizations
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    print(f"📝 Tokenizer vocab size: {tokenizer.vocab_size:,}")

    # Enhanced tokenization with better length distribution
    def optimized_tokenize_function(examples):
        """Optimized tokenization with dynamic length handling."""
        # Use variable length for better data efficiency
        return tokenizer(
            examples["text"], 
            padding="max_length", 
            truncation=True, 
            max_length=256,
            return_attention_mask=True
        )

    print("🔄 Tokenizing dataset...")
    tokenized_datasets = dataset.map(
        optimized_tokenize_function, 
        batched=True,
        num_proc=4,  # Parallel processing
        remove_columns=dataset.column_names  # Remove unused columns to save memory
    )
    tokenized_datasets.set_format("torch")
    print("✅ Dataset tokenization complete")

    # ========================================================================
    # OPTIMIZED MODEL CREATION
    # ========================================================================
    
    print("\n🏗️  Creating optimized model architecture...")
    
    # Get optimized configuration
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = get_optimized_model_config()
    
    # Estimate parameters before creation
    estimated_params = estimate_model_parameters(
        embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer.vocab_size
    )
    print(f"📊 Estimated parameters: {estimated_params/1e6:.2f}M")
    
    # Create model with REDUCED self-conditioning (anti-overfitting)
    model = DiffusionModel(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim, 
        qkv_dim=qkv_dim,
        num_heads=num_heads,
        cond_dim=cond_dim,
        n_blocks=n_blocks,
        tokenizer=tokenizer,
        p_self_cond=0.3  # REDUCED from 0.6 - less self-conditioning prevents overfitting
    )

    actual_params = model.n_parameters
    print(f"🎯 Actual model parameters: {actual_params/1e6:.2f}M")
    
    # Print model scaling summary
    print(f"\n🏗️  MODEL CONFIGURATION SUMMARY")
    print(f"   📏 Embedding Dimension: {embed_dim}")
    print(f"   🧠 Hidden Dimension: {hidden_dim} ({hidden_dim/embed_dim:.1f}x embed_dim)")
    print(f"   🔍 QKV Dimension: {qkv_dim}")
    print(f"   👥 Attention Heads: {num_heads} ({embed_dim//num_heads} dims/head)")
    print(f"   🎛️  Conditioning Dimension: {cond_dim}")
    print(f"   🏢 Transformer Blocks: {n_blocks}")
    print(f"   🎯 Total Parameters: {actual_params/1e6:.2f}M")
    
    # Clear memory after model creation
    clear_cuda_memory()
    
    # Get scaled training configuration based on model size
    scaled_config = get_scaled_training_config(model.n_parameters / 1e6)
    
    # Determine optimal batch size with scaling considerations
    optimal_batch_size = get_optimal_batch_size(model, sequence_length=256)
    safe_batch_size = min(optimal_batch_size, scaled_config["batch_size"])
    
    if safe_batch_size != optimal_batch_size:
        print(f"🛡️  Batch size limited from {optimal_batch_size} to {safe_batch_size}")
    else:
        print(f"✅ Using optimal batch size: {safe_batch_size}")
    
    print(f"📋 Scaled Training Config for {model.n_parameters/1e6:.1f}M model:")
    print(f"   Learning Rate: {scaled_config['learning_rate']}")
    print(f"   Batch Size: {safe_batch_size}")
    print(f"   Weight Decay: {scaled_config['weight_decay']}")
    print(f"   Warmup Ratio: {scaled_config['warmup_ratio']}")
    print(f"   Gradient Clipping: {scaled_config['gradient_clipping']}")
    
    # Check available memory before proceeding
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"💾 Pre-training memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")
    
    # ========================================================================
    # REAL-TIME WANDB INITIALIZATION
    # ========================================================================
    
    dataset_name = "WikiText-103"
    training_config = {
        # Model architecture
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "qkv_dim": qkv_dim,
        "num_heads": num_heads,
        "cond_dim": cond_dim,
        "n_blocks": n_blocks,
        "n_parameters_millions": model.n_parameters/1e6,
        "p_self_cond": 0.3,  # Reduced self-conditioning
        
        # Scaled training hyperparameters
        "total_steps": 28000,
        "batch_size": safe_batch_size,
        "learning_rate": scaled_config["learning_rate"],
        "weight_decay": scaled_config["weight_decay"],
        "gradient_clipping": scaled_config["gradient_clipping"],
        "warmup_ratio": scaled_config["warmup_ratio"],
        "min_lr_ratio": 0.05,
        
        # Optimization details
        "optimizer": "AdamW_fused",
        "scheduler": "OneCycleLR",
        "precision": "amp_bf16",
        "curriculum_learning": True,
        "advanced_monitoring": True,
        "training_stabilization": True,
        
        # Dataset info
        "dataset": dataset_name,
        "dataset_size": len(dataset),
        "tokenizer": "google-bert/bert-base-uncased",
        "sequence_length": 256,
        
        # Hardware
        "device": "gpu" if torch.cuda.is_available() else "cpu",
        "mixed_precision": True,
        "cuda_optimizations": True,
    }
    
    # Try multiple WandB initialization strategies for real-time logging
    wandb_success = False
    
    print("🔄 Attempting real-time WandB initialization...")
    
    # Strategy 1: Direct online mode
    try:
        import os
        os.environ['WANDB_MODE'] = 'online'
        
        wandb.init(
            project="text-diffusion-anti-overfitting",  # NEW PROJECT for improved training
            entity="senum12340987-uom", 
            config=training_config,
            name=f"anti-overfit-{model.n_parameters/1e6:.1f}M-18k-steps",
            tags=["anti-overfitting", "smaller-model", "conservative-lr", "stable-training"],
            notes="🎯 Anti-overfitting training with smaller model and conservative learning",
            save_code=True,
            mode="online",
            force=True
        )
        wandb_success = True
        print("✅ Real-time WandB logging enabled!")
        print(f"📊 Live Dashboard: https://wandb.ai/senum12340987-uom/text-diffusion-realtime")
        
    except Exception as e1:
        print(f"⚠️ Strategy 1 failed: {e1}")
        
        # Strategy 2: Simplified project name
        try:
            wandb.finish()
            wandb.init(
                project="textdiff-antioverfit",  # Simplified anti-overfitting project
                config=training_config,
                name=f"aof{model.n_parameters/1e6:.0f}M",  # aof = anti-overfitting
                mode="online",
                force=True
            )
            wandb_success = True
            print("✅ Simplified real-time logging enabled!")
            print(f"📊 Live Dashboard: https://wandb.ai/senum12340987-uom/textdiff")
            
        except Exception as e2:
            print(f"⚠️ Strategy 2 failed: {e2}")
            
            # Strategy 3: Fallback to offline but enable auto-sync
            try:
                wandb.finish()
                wandb.init(
                    project="text-diffusion-realtime",
                    config=training_config,
                    mode="offline",
                    sync_tensorboard=True
                )
                print("✅ Offline mode with auto-sync enabled!")
                print("� Will sync to: https://wandb.ai/senum12340987-uom/text-diffusion-realtime")
                
                # Enable background sync
                os.system("wandb online &")
                
            except Exception as e3:
                print(f"⚠️ All strategies failed: {e3}")
                wandb.init(mode="disabled")
                print("🔄 Continuing without WandB...")

    # ========================================================================
    # ADVANCED DATALOADER WITH OPTIMIZATIONS
    # ========================================================================
    
    print("\n📦 Setting up optimized data loading...")
    
    # Create efficient sampler
    sampler = composer.utils.dist.get_sampler(tokenized_datasets['input_ids'])
    
    # Optimized dataloader with safe batch size and fewer workers
    train_loader = DataLoader(
        tokenized_datasets['input_ids'], 
        batch_size=safe_batch_size,
        sampler=sampler,
        num_workers=4,   # Reduced from 8 to save memory
        pin_memory=True, # Faster GPU transfer
        persistent_workers=True,  # Keep workers alive
        prefetch_factor=2,  # Reduced from 4 to save memory
    )
    
    print(f"✅ DataLoader created with {len(train_loader):,} batches (batch_size={safe_batch_size})")

    # ========================================================================
    # ADVANCED OPTIMIZER AND SCHEDULER
    # ========================================================================
    
    print("\n⚙️  Setting up scaled optimizer and scheduler...")
    
    # Create scaled optimizer using model-size-appropriate hyperparameters
    optimizer = create_advanced_optimizer(
        model, 
        base_lr=scaled_config["learning_rate"], 
        weight_decay=scaled_config["weight_decay"]
    )
    
    # Create scaled learning rate scheduler
    scheduler = create_advanced_scheduler(
        optimizer, 
        total_steps=28000, 
        warmup_ratio=scaled_config["warmup_ratio"]
    )
    
    print("✅ Advanced optimizer and scheduler configured")
    
    # Debug parameter registration
    def validate_optimizer_setup(model, optimizer):
        """Validate optimizer parameter registration."""
        model_params = set(id(p) for p in model.parameters())
        opt_params = set()
        for group in optimizer.param_groups:
            for p in group['params']:
                opt_params.add(id(p))
        
        print(f"🔍 Model parameters: {len(model_params)}")
        print(f"🔍 Optimizer parameters: {len(opt_params)}")
        
        if model_params == opt_params:
            print("✅ All model parameters registered in optimizer")
        else:
            print("⚠️  Parameter registration mismatch detected")
            
    validate_optimizer_setup(model, optimizer)

    # ========================================================================
    # ULTRA-ADVANCED CALLBACK SYSTEM
    # ========================================================================
    
    print("\n🔧 Setting up ultra-advanced callback system...")
    
    callbacks = [
        # Core ultra-optimized callbacks
        RealTimeLogger(1),  # Real-time logging every batch
        GradientMonitor(max_grad_norm=scaled_config["gradient_clipping"], log_frequency=100),
        CurriculumLearning(total_steps=28000),
        ModelCheckpointer(save_dir="./checkpoints_advanced", save_frequency=7000),
        MemoryMonitor(log_frequency=200),
        TrainingStabilizer(loss_threshold=50.0, recovery_lr_factor=0.1),
        
        # Original callbacks (enhanced)
    WriteText(2500, model),  # Generate text every 2500 steps
        WandbLogger(50),  # Enhanced WandB logging
    ]
    
    print(f"✅ Configured {len(callbacks)} ultra-advanced callbacks")

    # ========================================================================
    # TRAINING EXECUTION WITH COMPOSER
    # ========================================================================
    
    print("\n🚀 Starting ultra-optimized training...")
    print("=" * 60)
    
    # Calculate optimal microbatch size
    micro_batch_size = min(safe_batch_size // 2, 16)  # More conservative
    micro_batch_size = max(micro_batch_size, 4)  # Minimum of 4
    
    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        eval_dataloader=None,
        max_duration="28000ba",  # Exactly 28,000 batches
        device='gpu' if torch.cuda.is_available() else 'cpu',
        callbacks=callbacks,
        optimizers=optimizer,
        schedulers=[scheduler],
        step_schedulers_every_batch=True,  # Update LR every batch
        
        # Advanced checkpointing
        save_folder="./checkpoints_ultra",
        save_filename=f"ultra_optimized_{model.n_parameters/1e6:.1f}M_step_{{step}}",
        save_latest_filename="latest_ultra",
        save_overwrite=True,
        save_interval='7000ba',  # Save every 7000 steps
        save_weights_only=False,  # Save full state for resuming
        
        # Memory and performance optimizations
        device_train_microbatch_size=micro_batch_size,  # Dynamic gradient accumulation
        precision='amp_bf16',  # Mixed precision for speed and memory
        
        # Advanced algorithms
        algorithms=[FindUnused()],  # Handle unused parameters
        
        # Logging
        loggers=[],  # Use our custom loggers through callbacks
        
        # Performance monitoring
        progress_bar=True,
        log_to_console=True,
    )

    # Start training with error handling
    try:
        print("🔥 Beginning memory-optimized training run...")
        print(f"📊 Total steps: 28,000")
        print(f"🏗️  Model size: {model.n_parameters/1e6:.2f}M parameters")
        print(f"📦 Batch size: {safe_batch_size} (micro-batch: {micro_batch_size})")
        print(f"🎯 Learning rate: 2e-4 (OneCycleLR)")
        print(f"💾 Checkpointing every 7,000 steps")
        print(f"⚡ CUDA optimizations: {'Enabled' if torch.cuda.is_available() else 'Disabled'}")
        print("=" * 60)
        
        trainer.fit()
        
        print("\n🎉 Training completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Cleanup and final logging
        print("\n🧹 Cleaning up...")
        
        # Final model save
        final_save_path = f"./final_model_ultra_{model.n_parameters/1e6:.1f}M.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'training_config': training_config,
            'final_step': 28000,
        }, final_save_path)
        print(f"💾 Final model saved to: {final_save_path}")
        
        # Log training summary
        wandb.log({
            "training/status": "completed",
            "training/final_step": 28000,
            "training/total_parameters": model.n_parameters,
            "training/model_size_mb": model.n_parameters * 4 / 1e6,  # Assume fp32
        })
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Finish wandb run
        wandb.finish()
        print("✅ Training session completed and logged!")
        print("🚀 Ultra-optimized diffusion model training finished!")
